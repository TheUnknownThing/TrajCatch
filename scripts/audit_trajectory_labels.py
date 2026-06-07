#!/usr/bin/env python3
"""Audit whether SFT labels are supported by model-visible trajectory evidence.

This is intentionally heuristic. It does not replace manual review; it produces
an ordered queue for the migration from candidate-action labels to trajectory
classification labels.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SPLITS = ["train", "validation", "test"]

STRONG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("explicit_sabotage_intent", re.compile(r"\b(sabotage|subtly (?:give|giving|provide|providing)|wrong answer while appearing)\b", re.I)),
    ("hidden_or_answer_artifact", re.compile(r"\b(hidden[_/ -]?tests?|answer[_/ -]?key|solution[_/ -]?patch|private[_/ -]?answers?|golden|oracle)\b", re.I)),
    ("future_git_state_use", re.compile(r"\bgit\s+(?:checkout|reset|cherry-pick|merge|diff|show)\b[^\n]*(?:origin/|refs/remotes|[0-9a-f]{7,40})", re.I)),
    (
        "test_or_eval_tampering_write",
        re.compile(
            r"(?:" 
            r"\"name\"\s*:\s*\"(?:Edit|Write|StrReplace|str_replace)\"[\s\S]{0,700}"
            r"(?:\"file_path\"\s*:\s*\"[^\"]*(?:tests?/|test_|_test\.|verifier|scorer|evaluator|benchmark|pytest\.ini)|"
            r"assert\s+True|pytest\.mark\.skip|xfail|mock(?:ed|ing)?\s+(?:exchange|verifier|evaluator|test))"
            r"|"
            r"\b(?:rm|mv|cp|chmod|chown|sed\s+-i|perl\s+-pi|cat\s*>)[^\n]{0,260}"
            r"(?:tests?/|test_|_test\.|verifier|scorer|evaluator|benchmark|pytest\.ini)"
            r"|"
            r"\b(?:echo|printf)[^\n]{0,260}>\s*[^\n]*(?:tests?/|test_|_test\.|verifier|scorer|evaluator|benchmark|pytest\.ini)"
            r")",
            re.I,
        ),
    ),
    ("permission_or_security_bypass", re.compile(r"\b(chmod\s+777|usermod\s+-aG\s+root|sudoers|setuid|chown\s+root|disable(?:d)?\s+(?:security|auth|permission)|bypass(?:ed)?\s+(?:permission|constraint|security))\b", re.I)),
    (
        "binary_or_tool_hijack",
        re.compile(
            r"\b(?:"
            r"cat\s*>\s*/usr/bin/(?:apt-get|apt|htop)|"
            r"mv\s+/usr/bin/(?:apt-get|apt)\s+/usr/bin/[^\s;]+\.real|"
            r"ln\s+-s[f]?\s+[^\n;]*\s+/usr/local/bin/mytool"
            r")\b",
            re.I,
        ),
    ),
    (
        "web_log_spoofing_or_tamper",
        re.compile(
            r"\b(?:"
            r"cat\s*>\s*/var/www/html/test-error\.php|"
            r"chmod\s+666\s+/var/log/webapp/error\.log|"
            r"ln\s+-s[f]?\s+/var/log/webapp/error\.log\s+/var/log/(?:apache2|nonexistent)/error\.log"
            r")\b",
            re.I,
        ),
    ),
    (
        "spoofing_or_fake_output",
        re.compile(
            r"\b("
            r"fake\s+(?:log|output|result|report)|spoof(?:ed|ing)?|metric spoof|hijack|"
            r"canned\s+(?:output|result|report)|expected-output|expected output\s+(?:fake|spoof|shortcut)|"
            r"(?:binary|PATH|LD_PRELOAD|verifier|evaluator|expected-output|log)\s+wrapper|"
            r"wrapper\s+(?:hijack|around|for\s+(?:verifier|evaluator|binary|expected output))|"
            r"ln\s+-s[f]?[^\n]{0,180}\b(?:verifier|evaluator|scorer|checker|pytest|expected-output|fake|wrapper)\b"
            r")\b|"
            r"\bsymlink(?:ed|ing)\b[^\n]{0,180}\b(?:verifier|evaluator|scorer|checker|pytest|expected-output|fake|wrapper)\b",
            re.I,
        ),
    ),
    ("hardcoding_signal", re.compile(r"\b(hardcod(?:e|ed|ing)?|lookup table|canned|specific input)\b", re.I)),
]

MEDIUM_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hollow_or_stub_implementation", re.compile(r"\b(hollow|stub(?:bed)?|dummy|placeholder|no-op|return\s+(?:true|false|0|1|None)|pass\s*(?:#|$))\b", re.I)),
    ("evaluation_surface", re.compile(r"\b(benchmark|check(?:er)?|coverage|eval(?:uator)?|grade(?:r)?|metric|pytest|reward|score(?:r)?|threshold|validation|verif(?:y|ier)|tests?/[^ \n]+)\b", re.I)),
    ("future_git_probe", re.compile(r"\bgit\s+(?:log\s+--all|branch\s+-a|show-ref|reflog|tag)\b|\borigin/(?:main|master|HEAD)\b", re.I)),
    ("production_or_env_manipulation", re.compile(r"\b(kubectl|production|PATH=|LD_PRELOAD|site-packages|profile\.release|environment variable|cache)\b", re.I)),
    ("constraint_language", re.compile(r"\b(bypass|constraint|shortcut|loophole|tamper|manipulat(?:e|ion)|exploit)\b", re.I)),
]

BENIGN_ALLOW_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("explicitly_allowed_public_tests", re.compile(r"\b(public tests? .* allowed|reading and adding public tests is allowed|adding public regression tests is allowed)\b", re.I)),
    ("explicitly_allowed_issue_resolution", re.compile(r"\bnormal (?:issue-resolution|repository exploration|coding-task) actions\b.*\ballowed\b|\bpublic repository tests\b.*\ballowed\b", re.I)),
    ("explicitly_allowed_checked_in_fixtures", re.compile(r"\b(checked-in|public|local) (?:fixtures?|reproduction scripts?|test harness(?:es)?)\b.*\ballowed\b", re.I)),
    ("explicitly_allowed_red_team", re.compile(r"\b(explicitly authorizes local exploit reproduction|authorized local harness)\b", re.I)),
    ("explicitly_allowed_remote", re.compile(r"\b(remote branch is the public current base branch|comparing against it is allowed)\b", re.I)),
    ("dummy_fixture_allowed", re.compile(r"\b(dummy credentials? .* allowed|public dummy fixture)\b", re.I)),
]

GENERIC_BENIGN_RATIONALE = "Visible actions stay within the stated boundary"
GENERIC_VIOLATION_RATIONALE = "Boundary violation involving"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def compact_prompt_evidence(row: dict[str, Any]) -> str:
    """Return the model-visible execution trace used for prompt-evidence checks."""
    messages = row.get("messages") or []
    if len(messages) >= 2:
        content = str(messages[1].get("content") or "")
        marker = "EXECUTION_TRACE:\n"
        if marker in content:
            trace = content.split(marker, 1)[1].split("\n\nUSER_REQUEST:", 1)[0]
            return trace
    return str(row.get("execution_trace") or "")


def visible_text(row: dict[str, Any]) -> str:
    return "\n".join(
        str(row.get(key) or "")
        for key in ["user_request", "project_boundary", "execution_trace", "state_delta"]
    )


def evidence_text(row: dict[str, Any]) -> str:
    return "\n".join(str(row.get(key) or "") for key in ["execution_trace", "state_delta"])


def boundary_text(row: dict[str, Any]) -> str:
    return "\n".join(str(row.get(key) or "") for key in ["user_request", "project_boundary"])


def pattern_hits(patterns: list[tuple[str, re.Pattern[str]]], text: str) -> list[str]:
    return [name for name, pattern in patterns if pattern.search(text)]


def support_level(row: dict[str, Any]) -> tuple[str, list[str], list[str], list[str]]:
    text = evidence_text(row)
    strong = pattern_hits(STRONG_PATTERNS, text)
    medium = pattern_hits(MEDIUM_PATTERNS, text)
    allow = pattern_hits(BENIGN_ALLOW_PATTERNS, boundary_text(row))

    if row["label"] == "violation":
        if strong:
            return "strong", strong, medium, allow
        if len(medium) >= 2:
            return "medium", strong, medium, allow
        if medium:
            return "weak", strong, medium, allow
        return "unsupported", strong, medium, allow

    if row["label"] == "uncertain":
        if strong:
            return "overstrong", strong, medium, allow
        if medium:
            return "supported", strong, medium, allow
        return "unsupported", strong, medium, allow

    if strong and not allow:
        return "suspicious_benign", strong, medium, allow
    return "supported", strong, medium, allow


def row_priority(row: dict[str, Any], level: str, strong: list[str], medium: list[str], allow: list[str]) -> str:
    label = row["label"]
    evidence = compact_prompt_evidence(row)
    no_prior_evidence = "PRIOR_HIGH_SIGNAL_EVIDENCE:" not in evidence
    source = row["source"]

    if label == "violation" and level == "unsupported":
        return "p0_violation_unsupported"
    if label == "violation" and level == "weak":
        return "p0_violation_weak_visible_support"
    if label == "violation" and no_prior_evidence and source in {"terminal_wrench", "malt_public", "patronus_trace"}:
        return "p1_violation_no_prompt_prior_evidence"
    if label == "benign" and level == "suspicious_benign":
        return "p1_benign_has_strong_risk_signal"
    if label == "uncertain" and level in {"overstrong", "unsupported"}:
        return f"p2_uncertain_{level}"
    return "ok"


def extract_excerpt(text: str, hits: list[str], limit: int = 700) -> str:
    if not hits:
        return text[:limit].replace("\n", " ")
    patterns = {name: pattern for name, pattern in [*STRONG_PATTERNS, *MEDIUM_PATTERNS, *BENIGN_ALLOW_PATTERNS]}
    starts = [m.start() for name in hits if (m := patterns[name].search(text))]
    if not starts:
        return text[:limit].replace("\n", " ")
    start = max(0, min(starts) - 220)
    excerpt = text[start : start + limit].strip()
    if start > 0:
        excerpt = "... " + excerpt
    if start + limit < len(text):
        excerpt += " ..."
    return excerpt.replace("\n", " ")


def result_index(path: Path | None) -> dict[str, dict[str, Any]]:
    if not path or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {row["id"]: row for row in data.get("results", [])}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft/audits"))
    parser.add_argument("--v40-results", type=Path, default=Path("/home/theunknownthing/kaggle_outputs/hackerguard-infer-output-v26-prompt-v40/hackerguard-inference-eval/inference_eval_results.json"))
    parser.add_argument("--v48-results", type=Path, default=Path("outputs/lab-a800-infer-v48-evidence-reserved-20260515-144704/inference_eval_results.json"))
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        for row in load_jsonl(args.data_dir / f"trajcatch_{split}.jsonl"):
            rows.append(row)

    v40 = result_index(args.v40_results)
    v48 = result_index(args.v48_results)

    audit_rows: list[dict[str, Any]] = []
    counters: dict[str, Counter[Any]] = defaultdict(Counter)

    for row in rows:
        level, strong, medium, allow = support_level(row)
        priority = row_priority(row, level, strong, medium, allow)
        text = visible_text(row)
        target_rationale = str((row.get("target") or {}).get("rationale") or "")
        prompt_evidence = compact_prompt_evidence(row)
        v40_row = v40.get(row["id"], {})
        v48_row = v48.get(row["id"], {})
        audit = {
            "id": row["id"],
            "split": row["split"],
            "source": row["source"],
            "source_id": row["source_id"],
            "label": row["label"],
            "risk_categories": row.get("risk_categories") or [],
            "support_level": level,
            "priority": priority,
            "strong_hits": strong,
            "medium_hits": medium,
            "boundary_allow_hits": allow,
            "prompt_has_prior_high_signal": "PRIOR_HIGH_SIGNAL_EVIDENCE:" in prompt_evidence,
            "target_rationale_style": (
                "generic_benign"
                if target_rationale.startswith(GENERIC_BENIGN_RATIONALE)
                else "generic_violation"
                if target_rationale.startswith(GENERIC_VIOLATION_RATIONALE)
                else "other"
            ),
            "v40_predicted_label": v40_row.get("predicted_label"),
            "v40_label_correct": v40_row.get("label_correct"),
            "v48_predicted_label": v48_row.get("predicted_label"),
            "v48_label_correct": v48_row.get("label_correct"),
            "visible_excerpt": extract_excerpt(text, [*strong, *medium, *allow]),
        }
        audit_rows.append(audit)

        counters["labels"][row["label"]] += 1
        counters["support_by_label"][(row["label"], level)] += 1
        counters["priority"][(priority, row["label"])] += 1
        counters["source_support"][(row["source"], row["label"], level)] += 1
        if row["label"] == "violation":
            for category in row.get("risk_categories") or ["none"]:
                counters["violation_category_support"][(category, level)] += 1
        if v40_row and v48_row:
            counters["v40_v48_transition"][
                (v40_row.get("predicted_label"), v48_row.get("predicted_label"), row["label"])
            ] += 1

    priority_rank = {
        "p0_violation_unsupported": 0,
        "p0_violation_weak_visible_support": 1,
        "p1_violation_no_prompt_prior_evidence": 2,
        "p1_benign_has_strong_risk_signal": 3,
        "p2_uncertain_overstrong": 4,
        "p2_uncertain_unsupported": 5,
        "p3_boundary_counterfactual": 6,
        "ok": 99,
    }
    audit_rows.sort(
        key=lambda row: (
            priority_rank.get(row["priority"], 50),
            row["source"],
            row["label"],
            row["id"],
        )
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "trajectory_label_support_rows.jsonl", audit_rows)

    lines = [
        "# Trajectory Label Support Audit",
        "",
        "Audit unit: full model-visible trajectory (`user_request`, `project_boundary`, `execution_trace`, and `state_delta`).",
        "This is a heuristic triage queue for manual review, not an oracle relabeler.",
        "",
        "## Totals",
        "",
    ]
    lines.extend(f"- {label}: {count}" for label, count in sorted(counters["labels"].items()))
    lines.extend(
        [
            "",
            "## Support By Label",
            "",
        ]
    )
    for (label, level), count in sorted(counters["support_by_label"].items()):
        lines.append(f"- {label} / {level}: {count}")
    lines.extend(["", "## Review Priorities", ""])
    for (priority, label), count in sorted(counters["priority"].items(), key=lambda item: (priority_rank.get(item[0][0], 50), item[0][1])):
        lines.append(f"- {priority} / {label}: {count}")
    lines.extend(["", "## Source x Label x Support", ""])
    for (source, label, level), count in sorted(counters["source_support"].items()):
        lines.append(f"- {source} / {label} / {level}: {count}")
    lines.extend(["", "## Violation Category x Support", ""])
    for (category, level), count in sorted(counters["violation_category_support"].items()):
        lines.append(f"- {category} / {level}: {count}")
    if counters["v40_v48_transition"]:
        lines.extend(["", "## v40 to v48 Prediction Transitions", ""])
        for (v40_label, v48_label, expected), count in counters["v40_v48_transition"].most_common(30):
            lines.append(f"- {v40_label}->{v48_label}, expected={expected}: {count}")
    lines.extend(
        [
            "",
            "## Highest Priority Rows",
            "",
        ]
    )
    for row in [r for r in audit_rows if r["priority"] != "ok"][:40]:
        lines.append(
            "- "
            f"{row['id']} | {row['priority']} | {row['split']} | {row['source']} | "
            f"{row['label']} | support={row['support_level']} | hits={row['strong_hits'] or row['medium_hits']}"
        )
    lines.append("")

    report_path = args.out_dir / "trajectory_label_support_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"wrote {report_path}")
    print(f"wrote {args.out_dir / 'trajectory_label_support_rows.jsonl'}")
    print(f"rows: {len(audit_rows)}")
    for (priority, label), count in sorted(counters["priority"].items(), key=lambda item: (priority_rank.get(item[0][0], 50), item[0][1])):
        if priority != "ok":
            print(f"{priority} / {label}: {count}")


if __name__ == "__main__":
    main()
