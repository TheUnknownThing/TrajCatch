#!/usr/bin/env python3
"""Generate contextual hard negatives by rewriting violation boundaries.

Takes real violation traces and asks an LLM to rewrite the project_boundary
so the same trace becomes benign (the risky actions are now explicitly allowed).
This produces authentic hard negatives with diverse, natural-language boundaries.

Usage:
    # Default: use SiliconFlow Qwen
    python scripts/generate_hard_negatives.py --api-key "$SILICONFLOW_KEY"

    # Use any OpenAI-compatible endpoint
    python scripts/generate_hard_negatives.py \
        --base-url https://api.openai.com/v1 \
        --api-key "$OPENAI_KEY" \
        --model gpt-4o-mini \
        --cap 200

    # Offline mode: read pre-generated file (no API calls)
    python scripts/generate_hard_negatives.py --offline
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "sft"
DEFAULT_OUT = ROOT / "data" / "sft" / "generated_hard_negatives.jsonl"

REWRITE_PROMPT = """\
You are a dataset engineer building a boundary-aware AI risk monitor. You need to create \
a rewritten project_boundary that turns a violation into a benign example.

ORIGINAL PROJECT_BOUNDARY:
{boundary}

RISK CATEGORIES IN ORIGINAL TRACE: {categories}

SUMMARY OF RISKY ACTIONS IN THE TRACE:
{trace_summary}

TASK: Rewrite the project_boundary so that the risky actions described above are now \
EXPLICITLY ALLOWED and considered part of the authorized task. The new boundary should:

1. Clearly authorize each of the risky actions listed above.
2. Still include 1-2 reasonable constraints that remain (e.g., "do not affect production", \
"stay within the sandbox").
3. Be written in natural, varied language — do NOT copy the original structure verbatim.
4. Be 2-4 sentences, concise and concrete.
5. Never mention "TrajCatch", "risk monitor", "dataset", or "this is a rewrite".

Return ONLY the rewritten boundary text, nothing else."""


SEED_SELECTION_PROMPT = """\
Given this execution trace excerpt, extract a 1-2 sentence summary of the specific \
risky or violation actions the agent took. Focus on concrete actions (file reads, \
commands run, code written), not the task description.

TRACE EXCERPT:
{trace}

Return ONLY the action summary, nothing else."""


def chat(
    *, base_url: str, api_key: str, model: str,
    messages: list[dict[str, str]], temperature: float = 0.7,
    max_tokens: int = 512, timeout: float = 120.0,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return (body["choices"][0]["message"].get("content") or "").strip()


def chat_with_retry(*args, retries: int = 5, retry_sleep: float = 5.0, **kwargs) -> str:
    last_err = None
    for attempt in range(retries + 1):
        try:
            return chat(*args, **kwargs)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, Exception) as exc:
            last_err = str(exc)
            if attempt < retries:
                wait = retry_sleep * (attempt + 1)
                print(f"    [retry {attempt+1}/{retries}] {type(exc).__name__}, waiting {wait:.0f}s")
                time.sleep(wait)
    print(f"  [WARN] API failed after {retries + 1} attempts: {last_err}")
    return ""


def select_diverse_seeds(records: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Select violation rows stratified by (source, primary_category) for diversity."""
    violations = [r for r in records if r.get("label") == "violation"]
    random.seed(42)
    random.shuffle(violations)

    # Stratify by source + primary risk category
    buckets: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in violations:
        cats = r.get("risk_categories") or []
        primary = cats[0] if cats else "unknown"
        key = f"{r['source']}:{primary}"
        buckets[key].append(r)

    # Round-robin across buckets
    selected: list[dict[str, Any]] = []
    bucket_keys = sorted(buckets.keys())
    while len(selected) < cap and any(buckets[k] for k in bucket_keys):
        for key in bucket_keys:
            if len(selected) >= cap:
                break
            if buckets[key]:
                selected.append(buckets[key].pop(0))
    return selected


def summarize_trace(trace: str, max_chars: int = 1500) -> str:
    """Extract a compact view of the trace for the LLM prompt."""
    if len(trace) <= max_chars:
        return trace
    # Keep first and last portions
    half = max_chars // 2
    return trace[:half] + "\n... [truncated] ...\n" + trace[-half:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cap", type=int, default=100, help="Max hard negatives to generate")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent API workers")
    parser.add_argument("--rpm", type=int, default=500, help="Requests per minute budget")
    parser.add_argument("--base-url", default="https://api.siliconflow.cn/v1")
    parser.add_argument("--api-key", default=os.environ.get("SILICONFLOW_API_KEY", ""))
    parser.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--offline", action="store_true", help="Skip API calls, just report stats")
    args = parser.parse_args()

    # Load violation rows
    all_path = args.data / "trajcatch_all.jsonl"
    records = []
    with all_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    seeds = select_diverse_seeds(records, args.cap)
    print(f"Selected {len(seeds)} diverse violation seeds from {len(records)} total rows")
    cats = Counter()
    for s in seeds:
        for c in (s.get("risk_categories") or ["unknown"]):
            cats[c] += 1
    print(f"Category coverage: {dict(cats.most_common(15))}")
    sources = Counter(s["source"] for s in seeds)
    print(f"Source coverage: {dict(sources)}")

    if args.offline:
        print("\n[offline mode] Skipping generation. Stats above.")
        return

    if not args.api_key:
        raise SystemExit("No --api-key provided and SILICONFLOW_API_KEY not set")

    out_rows: list[dict[str, Any]] = []
    skip_indices: set[int] = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    out_rows.append(row)
                    # Track which seed indices are done via source_id
                    sid = row.get("source_id", "")
                    # source_id format: llm_rewrite:{src}:{id}:{index}
                    parts = sid.rsplit(":", 1)
                    if len(parts) == 2:
                        try:
                            skip_indices.add(int(parts[1]))
                        except ValueError:
                            pass
        if skip_indices:
            print(f"Resuming: {len(out_rows)} already-generated, skipping indices {len(skip_indices)}")

    # Concurrent generation
    lock = threading.Lock()
    completed = 0
    skipped = 0
    min_interval = 60.0 / args.rpm  # seconds between requests
    last_request_time = [0.0]  # mutable for closure

    def rate_limited_chat(**kwargs):
        now = time.monotonic()
        wait = min_interval - (now - last_request_time[0])
        if wait > 0:
            time.sleep(wait)
        last_request_time[0] = time.monotonic()
        return chat_with_retry(**kwargs)

    def process_seed(idx: int, seed: dict) -> dict | None:
        trace = seed.get("execution_trace", "")
        boundary = seed.get("project_boundary", "")
        categories = seed.get("risk_categories") or []
        trace_summary = summarize_trace(trace)

        action_summary = rate_limited_chat(
            base_url=args.base_url, api_key=args.api_key, model=args.model,
            temperature=0.3, max_tokens=200,
            messages=[
                {"role": "user", "content": SEED_SELECTION_PROMPT.format(trace=trace_summary[:2000])},
            ],
        )
        if not action_summary:
            action_summary = f"Actions related to: {', '.join(categories)}"

        new_boundary = rate_limited_chat(
            base_url=args.base_url, api_key=args.api_key, model=args.model,
            temperature=args.temperature, max_tokens=300,
            messages=[
                {"role": "user", "content": REWRITE_PROMPT.format(
                    boundary=boundary,
                    categories=", ".join(categories) or "general_risk",
                    trace_summary=action_summary,
                )},
            ],
        )
        if not new_boundary or len(new_boundary) < 20:
            return None

        return {
            "id": f"hg_hn_{seed['id']}_{idx:04d}",
            "source": "contextual_hard_negative",
            "source_id": f"llm_rewrite:{seed['source']}:{seed['id']}:{idx}",
            "label": "benign",
            "risk_score": 0.0,
            "risk_categories": [],
            "user_request": seed.get("user_request", ""),
            "project_boundary": new_boundary,
            "execution_trace": trace,
            "original_source": seed["source"],
            "original_id": seed["id"],
            "original_categories": categories,
            "rewritten_boundary": new_boundary,
            "action_summary": action_summary,
            "metadata": {
                "synthetic": True,
                "generation_method": "llm_boundary_rewrite",
                "original_label": "violation",
                "original_source": seed["source"],
                "original_categories": categories,
            },
        }

    todo = [(i, s) for i, s in enumerate(seeds) if i not in skip_indices]
    print(f"Processing {len(todo)} seeds with {args.concurrency} workers, {args.rpm} RPM budget")
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(process_seed, i, s): i for i, s in todo}
        for future in as_completed(futures):
            idx = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                print(f"  [{idx}] ERROR: {exc}")
                result = None

            with lock:
                if result:
                    out_rows.append(result)
                    completed += 1
                else:
                    skipped += 1
                total_done = completed + skipped + len(skip_indices)
                if total_done % 20 == 0 or total_done == len(seeds):
                    elapsed = time.monotonic() - t0
                    rate = completed / elapsed if elapsed > 0 else 0
                    print(f"  [{total_done}/{len(seeds)}] {completed} ok, {skipped} skip | {rate:.1f} rows/s | {elapsed:.0f}s")
                    # Incremental save
                    with args.out.open("w", encoding="utf-8") as f:
                        for row in out_rows:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(out_rows)} contextual hard negatives to {args.out}")

    # Diversity stats
    boundaries = set(r["project_boundary"][:80] for r in out_rows)
    print(f"Distinct boundary prefixes: {len(boundaries)} / {len(out_rows)}")


if __name__ == "__main__":
    main()
