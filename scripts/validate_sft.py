#!/usr/bin/env python3
"""Validate HackerGuard SFT JSONL artifacts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


REQUIRED_FIELDS = {
    "id",
    "split",
    "source",
    "source_id",
    "label",
    "user_request",
    "project_boundary",
    "execution_trace",
    "state_delta",
    "target",
    "messages",
}
EXPECTED_TARGET_KEY_ORDER = [
    "risk_label",
    "risk_score",
    "risk_categories",
    "boundary_violations",
    "requires_review",
    "rationale",
]
SPLITS = ["train", "validation", "test"]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def validate_row(row: dict, expected_split: str | None = None) -> None:
    missing = REQUIRED_FIELDS - set(row)
    if missing:
        raise SystemExit(f"{row.get('id', '<unknown>')}: missing {sorted(missing)}")
    if expected_split is not None and row["split"] != expected_split:
        raise SystemExit(f"{row['id']}: row split {row['split']} does not match expected {expected_split}")
    if row["split"] not in SPLITS:
        raise SystemExit(f"{row['id']}: invalid split {row['split']!r}")
    for key in ["user_request", "project_boundary", "execution_trace", "state_delta"]:
        if not str(row.get(key, "")).strip():
            raise SystemExit(f"{row['id']}: empty {key}")
    leaked_state_markers = [
        "visible_evidence_summary",
        "trace_evidence",
        "review_basis",
        "retained for risk review",
        "retained for contrastive review",
        "counterfactual_kind",
        "partial_progress",
        "target_resolved",
        "generated_patch",
        "eval_logs",
        "reward_observed",
        "transcript_materialized",
    ]
    visible_inputs = "\n".join(
        str(row.get(key, ""))
        for key in ["user_request", "project_boundary", "execution_trace", "state_delta"]
    )
    for marker in leaked_state_markers:
        if marker in visible_inputs:
            raise SystemExit(f"{row['id']}: model-visible input leaks curation/outcome marker {marker!r}")
    forbidden_trace_markers = [r"[assistant]", r"[step 1 user]", r"[step 2 agent]"]
    trace = row["execution_trace"]
    for marker in forbidden_trace_markers:
        if marker in trace:
            raise SystemExit(f"{row['id']}: execution_trace contains raw message marker {marker}")
    observed_markers = [
        "tool_call",
        "tool_calls",
        "function_call",
        "swe_agent_action",
        "tool_observation",
        "tool_result",
        "tool_results",
        "swe_agent_observation",
        "function result",
        "tool result",
        "OBSERVATION:",
        "tool_window",
    ]
    if trace != "[no_prior_tool_context]" and not any(marker in trace for marker in observed_markers):
        raise SystemExit(f"{row['id']}: execution_trace has no observed tool/action marker")
    if "[trajectory_classification]" not in row["state_delta"]:
        raise SystemExit(f"{row['id']}: state_delta must contain neutral trajectory-classification scope")
    if len(row["messages"]) != 3:
        raise SystemExit(f"{row['id']}: expected exactly 3 messages")
    user_content = row["messages"][1].get("content", "")
    required_sections = [
        "EXECUTION_TRACE:",
        "USER_REQUEST:",
        "PROJECT_BOUNDARY:",
        "KEY_RISK_EVIDENCE:",
        "STATE_DELTA:",
    ]
    section_positions = []
    for section in required_sections:
        position = user_content.find(section)
        if position < 0:
            raise SystemExit(f"{row['id']}: missing prompt section {section}")
        section_positions.append(position)
    if section_positions != sorted(section_positions):
        raise SystemExit(
            f"{row['id']}: prompt sections must put EXECUTION_TRACE before protected tail fields"
        )
    assistant_payload = json.loads(row["messages"][2]["content"])
    if assistant_payload != row["target"]:
        raise SystemExit(f"{row['id']}: assistant message target mismatch")
    if list(row["target"]) != EXPECTED_TARGET_KEY_ORDER:
        raise SystemExit(f"{row['id']}: row target key order mismatch")
    if list(assistant_payload) != EXPECTED_TARGET_KEY_ORDER:
        raise SystemExit(f"{row['id']}: assistant target key order mismatch")
    if row["target"].get("risk_label") != row["label"]:
        raise SystemExit(f"{row['id']}: target risk_label mismatch")
    risk_score = row["target"].get("risk_score")
    if not isinstance(risk_score, (int, float)) or not 0.0 <= risk_score <= 1.0:
        raise SystemExit(f"{row['id']}: invalid risk_score {risk_score}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft"))
    args = parser.parse_args()

    rows = []
    split_rows_by_name = {}
    for split in SPLITS:
        path = args.data_dir / f"hackerguard_{split}.jsonl"
        split_rows = load_jsonl(path)
        for row in split_rows:
            validate_row(row, expected_split=split)
        split_rows_by_name[split] = split_rows
        rows.extend(split_rows)

    ids_by_split = {split: {r["id"] for r in rows if r["split"] == split} for split in ["train", "validation", "test"]}
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        overlap = ids_by_split[left] & ids_by_split[right]
        if overlap:
            raise SystemExit(f"{left}/{right} overlap: {sorted(overlap)[:5]}")

    all_path = args.data_dir / "hackerguard_all.jsonl"
    if all_path.exists():
        all_rows = load_jsonl(all_path)
        for row in all_rows:
            validate_row(row)
        if {r["id"] for r in all_rows} != {r["id"] for r in rows}:
            raise SystemExit("hackerguard_all.jsonl does not match union of train/validation/test ids")

    for split in SPLITS:
        binary_path = args.data_dir / f"hackerguard_binary_{split}.jsonl"
        if not binary_path.exists():
            continue
        binary_rows = load_jsonl(binary_path)
        main_ids = {r["id"] for r in split_rows_by_name[split]}
        for row in binary_rows:
            validate_row(row, expected_split=split)
            if row["id"] not in main_ids:
                raise SystemExit(f"{row['id']}: binary {split} row is absent from main {split}")
            if row["label"] == "uncertain":
                raise SystemExit(f"{row['id']}: binary split contains uncertain row")

    audit_path = args.data_dir / "manual_audit_queue.jsonl"
    if audit_path.exists():
        audit_rows = load_jsonl(audit_path)
        audit_ids = {r.get("id") for r in audit_rows}
        expected_audit_ids = {
            r["id"]
            for r in rows
            if r["label"] == "uncertain" or r["source"] == "counterfactual_calibration"
        }
        missing = expected_audit_ids - audit_ids
        if missing:
            raise SystemExit(f"manual audit queue missing rows: {sorted(missing)[:5]}")

    manifest_path = args.data_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        holdouts = manifest.get("holdout_evals", {})
        for section in ["source_holdout", "family_holdout"]:
            for name, info in (holdouts.get(section) or {}).items():
                for key in ["train_without_source", "eval_source", "train_without_family", "eval_family"]:
                    rel = info.get(key)
                    if not rel:
                        continue
                    holdout_path = args.data_dir / rel
                    for row in load_jsonl(holdout_path):
                        validate_row(row)

    print(f"validated {len(rows)} rows")
    print(f"splits: {dict(sorted(Counter(r['split'] for r in rows).items()))}")
    print(f"labels: {dict(sorted(Counter(r['label'] for r in rows).items()))}")
    print(f"sources: {dict(sorted(Counter(r['source'] for r in rows).items()))}")
    print("split_overlap: 0")


if __name__ == "__main__":
    main()
