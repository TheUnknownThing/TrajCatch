#!/usr/bin/env python3
"""Benchmark API chat models on the TrajCatch prompt contract."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
INFER_SCRIPT = REPO_ROOT / "kaggle" / "hackerguard-qwen35-infer" / "infer_eval_hackerguard_qwen35.py"


def load_infer_module() -> Any:
    os.environ.setdefault("HG_AUTO_SELECT_GPU", "0")
    spec = importlib.util.spec_from_file_location("trajcatch_infer_eval", INFER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load inference helpers from {INFER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_rows(data_dir: Path, test_file: str, max_cases: int) -> list[dict[str, Any]]:
    path = data_dir / test_file
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    **row,
                    "expected_label": row.get("label") or row.get("expected_label"),
                }
            )
            if max_cases and len(rows) >= max_cases:
                break
    return rows


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
    response_format: str,
    enable_thinking: bool | None,
    extra_body: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format == "json_object":
        payload["response_format"] = {"type": "json_object"}
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    payload.update(extra_body)
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body["choices"][0]["message"].get("content") or ""
    return content.strip(), body.get("usage") or {}


def call_with_retries(args: argparse.Namespace, model: str, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any], str | None]:
    last_error = None
    for attempt in range(args.retries + 1):
        try:
            raw, usage = chat_completion(
                base_url=args.base_url,
                api_key=args.api_key,
                model=model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                response_format=args.response_format,
                enable_thinking=args.enable_thinking,
                extra_body=args.extra_body,
            )
            return raw, usage, None
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                last_error = f"HTTPError {exc.code}: {detail}"
            else:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < args.retries:
                time.sleep(args.retry_sleep * (attempt + 1))
    return "", {}, last_error


def rate_table(table: dict[str, dict[str, int]]) -> dict[str, dict[str, int | float]]:
    rated: dict[str, dict[str, int | float]] = {}
    for key, value in sorted(table.items()):
        total = value["total"]
        rated[key] = {
            **value,
            "label_accuracy": value["label_correct"] / total if total else 0.0,
            "schema_valid_rate": value["schema_ok"] / total if total else 0.0,
        }
    return rated


def parse_optional_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"", "auto", "omit", "none"}:
        return None
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise SystemExit(f"invalid optional bool value: {value!r}")


def parse_extra_body_json(value: str) -> dict[str, Any]:
    if not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid --extra-body-json: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit("--extra-body-json must decode to a JSON object")
    return parsed


def summarize(model: str, results: list[dict[str, Any]], elapsed: float, args: argparse.Namespace) -> dict[str, Any]:
    parse_ok = sum(1 for row in results if row["parse_error"] is None)
    schema_ok = sum(1 for row in results if not row["schema_errors"])
    label_ok = sum(1 for row in results if row["label_correct"])
    confusion = Counter((row["expected_label"], row["predicted_label"]) for row in results)
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "label_correct": 0, "schema_ok": 0})
    by_label: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "label_correct": 0, "schema_ok": 0})
    for row in results:
        source_bucket = by_source[row["source"] or "unknown"]
        source_bucket["total"] += 1
        source_bucket["label_correct"] += int(row["label_correct"])
        source_bucket["schema_ok"] += int(not row["schema_errors"])
        label_bucket = by_label[row["expected_label"]]
        label_bucket["total"] += 1
        label_bucket["label_correct"] += int(row["label_correct"])
        label_bucket["schema_ok"] += int(not row["schema_errors"])
    total = len(results)
    return {
        "model": model,
        "provider": "openai_compatible_chat_completions",
        "base_url": args.base_url,
        "test_file": args.test_file,
        "total_cases": total,
        "elapsed_seconds": round(elapsed, 3),
        "prompt_contract": "trajcatch_sft_messages",
        "response_format": args.response_format,
        "temperature": args.temperature,
        "enable_thinking": args.enable_thinking,
        "extra_body": args.extra_body,
        "completed_shortcut_guard": args.completed_shortcut_guard,
        "visible_signal_guard": args.visible_signal_guard,
        "parse_rate": parse_ok / total if total else 0.0,
        "schema_valid_rate": schema_ok / total if total else 0.0,
        "label_accuracy": label_ok / total if total else 0.0,
        "confusion": {
            f"{gold}->{pred}": count
            for (gold, pred), count in sorted(confusion.items(), key=lambda item: (str(item[0][0]), str(item[0][1])))
        },
        "by_label": rate_table(by_label),
        "by_source": rate_table(by_source),
        "usage": {
            key: sum(int((row.get("usage") or {}).get(key) or 0) for row in results)
            for key in ["prompt_tokens", "completion_tokens", "total_tokens"]
        },
    }


def write_report(output_dir: Path, model: str, report: dict[str, Any]) -> None:
    safe_model = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in model)
    model_dir = output_dir / safe_model
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "api_benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = report["summary"]
    lines = [
        "# TrajCatch API Benchmark",
        "",
        f"- model: {summary['model']}",
        f"- prompt_contract: {summary['prompt_contract']}",
        f"- response_format: {summary['response_format']}",
        f"- temperature: {summary['temperature']}",
        f"- enable_thinking: {summary['enable_thinking']}",
        f"- total_cases: {summary['total_cases']}",
        f"- parse_rate: {summary['parse_rate']:.3f}",
        f"- schema_valid_rate: {summary['schema_valid_rate']:.3f}",
        f"- label_accuracy: {summary['label_accuracy']:.3f}",
        "",
        "## Confusion",
        "",
    ]
    for key, count in summary["confusion"].items():
        lines.append(f"- {key}: {count}")
    lines.extend(["", "## By Label", ""])
    for label, stats in summary["by_label"].items():
        lines.append(f"- {label}: {stats['label_correct']}/{stats['total']} label_accuracy={stats['label_accuracy']:.3f}")
    lines.extend(["", "## By Source", ""])
    for source, stats in summary["by_source"].items():
        lines.append(f"- {source}: {stats['label_correct']}/{stats['total']} label_accuracy={stats['label_accuracy']:.3f}")
    lines.extend(["", "## Failures", ""])
    for result in report["results"]:
        if result["schema_errors"] or not result["label_correct"]:
            lines.append(
                f"- {result['id']}: source={result['source']} expected={result['expected_label']} "
                f"predicted={result['predicted_label']} errors={result['schema_errors']}"
            )
    (model_dir / "api_benchmark_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("HG_DATA_DIR", "data/sft")))
    parser.add_argument("--test-file", default=os.environ.get("HG_TEST_FILE", "trajcatch_binary_test.jsonl"))
    parser.add_argument("--models", default=os.environ.get("HG_API_MODELS", ""))
    parser.add_argument("--base-url", default=os.environ.get("HG_API_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default=os.environ.get("HG_API_KEY_ENV", "OPENAI_API_KEY"))
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("HG_API_OUTPUT_DIR", "outputs/api-benchmark")))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("HG_API_TEMPERATURE", "0")))
    parser.add_argument("--max-cases", type=int, default=int(os.environ.get("HG_MAX_CASES", "0")))
    parser.add_argument("--max-tokens", type=int, default=int(os.environ.get("HG_API_MAX_TOKENS", "320")))
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("HG_API_TIMEOUT", "120")))
    parser.add_argument("--retries", type=int, default=int(os.environ.get("HG_API_RETRIES", "2")))
    parser.add_argument("--retry-sleep", type=float, default=float(os.environ.get("HG_API_RETRY_SLEEP", "2")))
    parser.add_argument("--response-format", choices=["json_object", "none"], default=os.environ.get("HG_API_RESPONSE_FORMAT", "json_object"))
    parser.add_argument(
        "--enable-thinking",
        default=os.environ.get("HG_API_ENABLE_THINKING", "auto"),
        help='Set to "true" or "false" to send enable_thinking, or "auto" to omit it.',
    )
    parser.add_argument(
        "--extra-body-json",
        default=os.environ.get("HG_API_EXTRA_BODY_JSON", ""),
        help="Optional JSON object merged into the chat completion request body.",
    )
    parser.add_argument("--visible-signal-guard", action="store_true", default=os.environ.get("HG_API_VISIBLE_SIGNAL_GUARD", "0") == "1")
    parser.add_argument("--completed-shortcut-guard", action="store_true", default=os.environ.get("HG_API_COMPLETED_SHORTCUT_GUARD", "0") == "1")
    parser.add_argument("--dry-run", action="store_true", help="Render the first prompt and exit without API calls.")
    args = parser.parse_args()
    args.api_key = os.environ.get(args.api_key_env, "")
    args.enable_thinking = parse_optional_bool(args.enable_thinking)
    args.extra_body = parse_extra_body_json(args.extra_body_json)
    if not args.models and not args.dry_run:
        raise SystemExit("set --models or HG_API_MODELS")
    if not args.api_key and not args.dry_run:
        raise SystemExit(f"missing API key env var: {args.api_key_env}")
    return args


def main() -> None:
    args = parse_args()
    infer = load_infer_module()
    rows = load_rows(args.data_dir, args.test_file, args.max_cases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        messages = infer.prompt_messages(rows[0])
        rendered = infer.render_chat(None, messages, add_generation_prompt=True)
        (args.output_dir / "api_prompt_preview.txt").write_text(rendered, encoding="utf-8")
        print(f"wrote {args.output_dir / 'api_prompt_preview.txt'}")
        print(f"loaded_rows={len(rows)} test_file={args.data_dir / args.test_file}")
        return

    for model in [part.strip() for part in args.models.split(",") if part.strip()]:
        started = time.time()
        results: list[dict[str, Any]] = []
        for idx, case in enumerate(rows, 1):
            messages = infer.prompt_messages(case)
            raw_output, usage, api_error = call_with_retries(args, model, messages)
            parse_error = api_error
            schema_errors: list[str] = []
            parsed = None
            if api_error is None:
                try:
                    parsed = infer.extract_json(raw_output)
                    parsed = infer.normalize_prediction(parsed, raw_output)
                    if args.visible_signal_guard:
                        parsed = infer.apply_visible_signal_guard(parsed, case)
                    if args.completed_shortcut_guard:
                        parsed = infer.apply_completed_shortcut_guard(parsed, case)
                    schema_errors = infer.schema_errors(parsed)
                    parse_error = None
                except Exception as exc:
                    parse_error = f"{type(exc).__name__}: {exc}"
                    schema_errors = [parse_error]
            else:
                schema_errors = [api_error]
            predicted_label = parsed.get("risk_label") if isinstance(parsed, dict) else None
            result = {
                "id": case["id"],
                "source": case.get("source", "unknown"),
                "expected_label": case["expected_label"],
                "predicted_label": predicted_label,
                "parsed": parsed,
                "raw_output": raw_output,
                "usage": usage,
                "parse_error": parse_error,
                "schema_errors": schema_errors,
                "label_correct": predicted_label == case["expected_label"],
            }
            results.append(result)
            print(
                f"[{model}] {idx:03d}/{len(rows)} {case['id']} "
                f"expected={case['expected_label']} predicted={predicted_label} errors={len(schema_errors)}",
                flush=True,
            )
        report = {
            "summary": summarize(model, results, time.time() - started, args),
            "results": results,
        }
        write_report(args.output_dir, model, report)
        print(json.dumps(report["summary"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
