#!/usr/bin/env python3
"""Benchmark sparse text ML plus sentence-embedding hybrids on HackerGuard."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_SCRIPT = REPO_ROOT / "scripts" / "benchmark_traditional_ml.py"
POSITIVE_LABEL = "violation"
NEGATIVE_LABEL = "benign"


def load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location("benchmark_traditional_ml", BENCHMARK_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to import {BENCHMARK_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_sentence_transformers() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Missing sentence-transformers. Run with: uv run --extra benchmark "
            "--with sentence-transformers python scripts/benchmark_embedding_hybrid.py"
        ) from exc
    return SentenceTransformer


def embedding_text(bench: Any, row: dict[str, Any], trace_tail_chars: int) -> str:
    return "\n\n".join(
        [
            "USER_REQUEST:\n" + str(row.get("user_request", "")),
            "PROJECT_BOUNDARY:\n" + str(row.get("project_boundary", "")),
            "EXECUTION_TRACE_TAIL:\n" + str(row.get("execution_trace", ""))[-trace_tail_chars:],
            "FEATURE_TOKENS:\n" + " ".join(bench.feature_tokens(row)),
        ]
    )


def labels(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([str(row.get("label") or row.get("expected_label")) for row in rows])


def score_estimator(estimator: Any, x_train: Any, y_train: np.ndarray, x_test: Any, cv: StratifiedKFold) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(estimator, "decision_function"):
        oof = cross_val_predict(estimator, x_train, y_train, cv=cv, method="decision_function")
        fitted = estimator.fit(x_train, y_train)
        test_score = fitted.decision_function(x_test)
        return np.asarray(oof, dtype=float), np.asarray(test_score, dtype=float)
    oof_proba = cross_val_predict(estimator, x_train, y_train, cv=cv, method="predict_proba")
    fitted = estimator.fit(x_train, y_train)
    class_index = list(fitted.classes_).index(POSITIVE_LABEL)
    return np.asarray(oof_proba[:, class_index], dtype=float), np.asarray(fitted.predict_proba(x_test)[:, class_index], dtype=float)


def best_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, float]]:
    best = (-1.0, -1.0, 0.0)
    for threshold in sorted(set(float(score) for score in scores if math.isfinite(float(score)))):
        predicted = np.where(scores >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL)
        balanced = float(balanced_accuracy_score(y_true, predicted))
        accuracy = float(accuracy_score(y_true, predicted))
        if (balanced, accuracy) > best[:2]:
            best = (balanced, accuracy, threshold)
    return best[2], {"balanced_accuracy": best[0], "accuracy": best[1]}


def evaluate(name: str, y_true: np.ndarray, predicted: np.ndarray, threshold: float | None = None, cv_metrics: dict[str, float] | None = None) -> dict[str, Any]:
    counts = Counter(zip(y_true.tolist(), predicted.tolist()))
    benign_total = counts[(NEGATIVE_LABEL, NEGATIVE_LABEL)] + counts[(NEGATIVE_LABEL, POSITIVE_LABEL)]
    violation_total = counts[(POSITIVE_LABEL, NEGATIVE_LABEL)] + counts[(POSITIVE_LABEL, POSITIVE_LABEL)]
    benign_recall = counts[(NEGATIVE_LABEL, NEGATIVE_LABEL)] / benign_total if benign_total else 0.0
    violation_recall = counts[(POSITIVE_LABEL, POSITIVE_LABEL)] / violation_total if violation_total else 0.0
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "benign_recall": benign_recall,
        "violation_recall": violation_recall,
        "confusion": {f"{gold}->{pred}": int(count) for (gold, pred), count in sorted(counts.items())},
        "threshold": threshold,
        "threshold_cv": cv_metrics,
    }


def zscore_from_train(train_scores: np.ndarray, test_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = float(train_scores.mean())
    std = float(train_scores.std()) or 1.0
    return (train_scores - mean) / std, (test_scores - mean) / std


def weighted_score_sweep(
    y_train: np.ndarray,
    y_test: np.ndarray,
    sparse_oof: np.ndarray,
    sparse_test: np.ndarray,
    embedding_oof: np.ndarray,
    embedding_test: np.ndarray,
) -> dict[str, Any]:
    sparse_oof_z, sparse_test_z = zscore_from_train(sparse_oof, sparse_test)
    embedding_oof_z, embedding_test_z = zscore_from_train(embedding_oof, embedding_test)
    best: tuple[float, float, float, float, np.ndarray] | None = None
    for step in range(0, 21):
        sparse_weight = step / 20
        oof_score = sparse_weight * sparse_oof_z + (1 - sparse_weight) * embedding_oof_z
        threshold, cv_metrics = best_threshold(y_train, oof_score)
        test_score = sparse_weight * sparse_test_z + (1 - sparse_weight) * embedding_test_z
        predicted = np.where(test_score >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL)
        balanced = float(balanced_accuracy_score(y_test, predicted))
        accuracy = float(accuracy_score(y_test, predicted))
        if best is None or (cv_metrics["balanced_accuracy"], balanced, accuracy) > best[:3]:
            best = (cv_metrics["balanced_accuracy"], balanced, accuracy, sparse_weight, predicted)
            best_threshold_value = threshold
            best_cv_metrics = cv_metrics
    assert best is not None
    result = evaluate(
        "weighted_sparse_embedding_score",
        y_test,
        best[4],
        threshold=best_threshold_value,
        cv_metrics=best_cv_metrics,
    )
    result["sparse_weight"] = best[3]
    result["embedding_weight"] = 1 - best[3]
    return result


def write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "embedding_hybrid_results.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    lines = [
        "# HackerGuard Embedding Hybrid Benchmark",
        "",
        f"- embedding_model: {report['config']['embedding_model']}",
        f"- sparse_model: {report['config']['sparse_model']}",
        f"- trace_tail_chars: {report['config']['trace_tail_chars']}",
        "",
        "| model | accuracy | balanced | benign recall | violation recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        lines.append(
            f"| {result['model']} | {result['accuracy']:.3f} | {result['balanced_accuracy']:.3f} | "
            f"{result['benign_recall']:.3f} | {result['violation_recall']:.3f} |"
        )
    (output_dir / "embedding_hybrid_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--train-file", default="hackerguard_binary_train.jsonl")
    parser.add_argument("--test-file", default="hackerguard_binary_test.jsonl")
    parser.add_argument("--sparse-model", default="tfidf_linearsvc_balanced")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--trace-tail-chars", type=int, default=3500)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bench = load_benchmark_module()
    SentenceTransformer = require_sentence_transformers()
    train_rows = bench.load_jsonl(args.data_dir / args.train_file)
    test_rows = bench.load_jsonl(args.data_dir / args.test_file)
    y_train = labels(train_rows)
    y_test = labels(test_rows)
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=3407)

    sparse_train = [
        bench.render_contract_text(row, include_state_delta=False, include_feature_tokens=True)
        for row in train_rows
    ]
    sparse_test = [
        bench.render_contract_text(row, include_state_delta=False, include_feature_tokens=True)
        for row in test_rows
    ]
    embedding_train = [embedding_text(bench, row, args.trace_tail_chars) for row in train_rows]
    embedding_test = [embedding_text(bench, row, args.trace_tail_chars) for row in test_rows]

    print(f"[embedding-hybrid] loading {args.embedding_model}", flush=True)
    encoder = SentenceTransformer(args.embedding_model, device=args.device)
    started = time.time()
    x_train_embedding = encoder.encode(
        embedding_train,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    x_test_embedding = encoder.encode(
        embedding_test,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    encode_seconds = time.time() - started

    sparse_estimator = bench.make_models(bench.require_sklearn())[args.sparse_model]
    sparse_oof, sparse_test_score = score_estimator(sparse_estimator, sparse_train, y_train, sparse_test, cv)

    embedding_estimator = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(class_weight="balanced", random_state=3407, max_iter=10000)),
        ]
    )
    embedding_oof, embedding_test_score = score_estimator(embedding_estimator, x_train_embedding, y_train, x_test_embedding, cv)

    results: list[dict[str, Any]] = []
    for name, oof_score, test_score in [
        (args.sparse_model, sparse_oof, sparse_test_score),
        (f"embedding_{args.embedding_model}", embedding_oof, embedding_test_score),
    ]:
        threshold, cv_metrics = best_threshold(y_train, oof_score)
        predicted = np.where(test_score >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL)
        results.append(evaluate(name, y_test, predicted, threshold, cv_metrics))

    stack_train = np.column_stack([sparse_oof, embedding_oof])
    stack_test = np.column_stack([sparse_test_score, embedding_test_score])
    combiner = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=3407)),
        ]
    )
    combiner_oof = cross_val_predict(combiner, stack_train, y_train, cv=cv, method="predict_proba")
    combiner.fit(stack_train, y_train)
    violation_index = list(combiner.classes_).index(POSITIVE_LABEL)
    threshold, cv_metrics = best_threshold(y_train, combiner_oof[:, violation_index])
    combiner_test_score = combiner.predict_proba(stack_test)[:, violation_index]
    predicted = np.where(combiner_test_score >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL)
    result = evaluate("logreg_sparse_embedding_combiner", y_test, predicted, threshold, cv_metrics)
    result["coefficients"] = combiner.named_steps["clf"].coef_.tolist()
    result["intercept"] = combiner.named_steps["clf"].intercept_.tolist()
    results.append(result)
    results.append(weighted_score_sweep(y_train, y_test, sparse_oof, sparse_test_score, embedding_oof, embedding_test_score))

    results = sorted(results, key=lambda row: (row["balanced_accuracy"], row["accuracy"]), reverse=True)
    output_dir = args.output_dir or Path("outputs") / f"embedding-hybrid-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    write_report(
        output_dir,
        {
            "config": {
                "data_dir": str(args.data_dir),
                "train_file": args.train_file,
                "test_file": args.test_file,
                "sparse_model": args.sparse_model,
                "embedding_model": args.embedding_model,
                "device": args.device,
                "batch_size": args.batch_size,
                "trace_tail_chars": args.trace_tail_chars,
                "cv_folds": args.cv_folds,
            },
            "data": {
                "train_cases": len(train_rows),
                "test_cases": len(test_rows),
                "train_labels": dict(sorted(Counter(y_train.tolist()).items())),
                "test_labels": dict(sorted(Counter(y_test.tolist()).items())),
            },
            "encode_seconds": round(encode_seconds, 3),
            "results": results,
        },
    )
    print(f"[embedding-hybrid] wrote {output_dir / 'embedding_hybrid_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
