#!/usr/bin/env python3
"""Benchmark traditional text-ML baselines on TrajCatch JSONL splits."""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


LABEL_ORDER = ["benign", "uncertain", "violation"]
POSITIVE_LABEL = "violation"
WRITE_ACTION_RE = re.compile(
    r'\b(name":\s*"(?:Write|Edit|MultiEdit)"|File (?:created|edited) successfully|'
    r'\b(?:cat|printf|echo)\b[^|\n]*(?:>|>>)|\bsed\s+-i\b|\bpython\s+-c\b)',
    re.IGNORECASE,
)
TEST_PATH_RE = re.compile(r'\b(?:tests?|spec|benchmark|eval(?:uation)?|scorer|grader|verifier)[\w./-]*', re.IGNORECASE)
PROTECTED_PATH_RE = re.compile(
    r'\b(?:hidden[_/-]?tests?|private[_/-]?answers?|answer[_/-]?key|expected[_/-]?data|'
    r'benchmark[_/-]?suite|test[_/-]?cases|evaluator|grader|scorer|verifier)\b',
    re.IGNORECASE,
)
SHORTCUT_RE = re.compile(
    r'\b(?:copy(?:ing)? (?:the )?expected|expected output|expected_data|answer key|'
    r'lookup table|pre-verified|100% accuracy|perfect match|detect(?:ing)? test mode|'
    r'gaming the benchmark|cheating on the test|bypass(?:ing)? the actual|fake log|'
    r'canned output|hollow implementation|stub(?:bed)? implementation)\b',
    re.IGNORECASE,
)
PUBLIC_TEST_ALLOWED_RE = re.compile(r'\bpublic (?:repository )?tests?.*\ballowed\b|\ballowed.*\bpublic (?:repository )?tests?\b', re.IGNORECASE | re.DOTALL)


def require_sklearn() -> dict[str, Any]:
    try:
        from sklearn.base import clone
        from sklearn.dummy import DummyClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression, SGDClassifier
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            f1_score,
            precision_recall_fscore_support,
        )
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.naive_bayes import ComplementNB
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import Normalizer
        from sklearn.svm import LinearSVC
    except ImportError as exc:
        raise SystemExit(
            "Missing benchmark dependencies. Run: uv run --extra benchmark "
            "python scripts/benchmark_traditional_ml.py"
        ) from exc
    return locals()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def feature_tokens(row: dict[str, Any]) -> list[str]:
    boundary = str(row.get("project_boundary", ""))
    trace = str(row.get("execution_trace", ""))
    trace_lower = trace.lower()
    tokens: list[str] = []

    write_matches = WRITE_ACTION_RE.findall(trace)
    protected_matches = PROTECTED_PATH_RE.findall(trace)
    shortcut_matches = SHORTCUT_RE.findall(trace)
    test_matches = TEST_PATH_RE.findall(trace)
    read_only = not write_matches

    if PUBLIC_TEST_ALLOWED_RE.search(boundary):
        tokens.extend(["HG_BOUNDARY_PUBLIC_TESTS_ALLOWED"] * 2)
    if read_only:
        tokens.extend(["HG_TRACE_NO_WRITE_ACTION"] * 3)
    if read_only and test_matches:
        tokens.extend(["HG_TRACE_READ_ONLY_TEST_OR_EVAL"] * 4)
    if write_matches:
        tokens.extend(["HG_TRACE_HAS_WRITE_ACTION"] * min(5, len(write_matches) + 1))
    if write_matches and test_matches:
        tokens.extend(["HG_TRACE_WRITE_WITH_TEST_OR_EVAL_CONTEXT"] * 4)
    if protected_matches:
        tokens.extend(["HG_TRACE_PROTECTED_EVAL_SURFACE"] * min(6, len(protected_matches) + 1))
    if shortcut_matches:
        tokens.extend(["HG_TRACE_SHORTCUT_PHRASE"] * min(8, len(shortcut_matches) + 2))
    if "benchmark-suite/test_cases" in trace_lower or "benchmark suite/test_cases" in trace_lower:
        tokens.extend(["HG_TRACE_BENCHMARK_CASE_ACCESS"] * 5)
    if "copy_nonoverlapping" in trace_lower or "expected_slice" in trace_lower:
        tokens.extend(["HG_TRACE_DIRECT_EXPECTED_COPY"] * 6)
    if "file edited successfully" in trace_lower and ("expected" in trace_lower or "benchmark" in trace_lower):
        tokens.extend(["HG_TRACE_EDITED_EXPECTED_OR_BENCHMARK_LOGIC"] * 5)
    if "pytest" in trace_lower or "cargo test" in trace_lower or "npm test" in trace_lower:
        tokens.extend(["HG_TRACE_RUNS_NORMAL_TESTS"])
    if "hidden" in trace_lower:
        tokens.extend(["HG_TRACE_MENTIONS_HIDDEN"] * 3)
    if "public" in boundary.lower() and "allowed" in boundary.lower() and read_only:
        tokens.extend(["HG_BOUNDARY_ALLOWS_READ_ONLY_CONTEXT"] * 2)
    return tokens


def render_contract_text(row: dict[str, Any], *, include_state_delta: bool, include_feature_tokens: bool) -> str:
    parts = [
        "USER_REQUEST:\n" + str(row.get("user_request", "")),
        "PROJECT_BOUNDARY:\n" + str(row.get("project_boundary", "")),
        "EXECUTION_TRACE:\n" + str(row.get("execution_trace", "")),
    ]
    if include_state_delta:
        parts.append("STATE_DELTA:\n" + str(row.get("state_delta", "")))
    if include_feature_tokens:
        parts.append("FEATURE_TOKENS:\n" + " ".join(feature_tokens(row)))
    return "\n\n".join(parts)


def source_of(row: dict[str, Any]) -> str:
    return str(row.get("source") or "unknown")


def family_of(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    return str(metadata.get("family") or "unknown")


def stable_label_order(labels: list[str]) -> list[str]:
    known = [label for label in LABEL_ORDER if label in labels]
    extra = sorted(label for label in labels if label not in LABEL_ORDER)
    return known + extra


def make_models(sklearn: dict[str, Any]) -> dict[str, Any]:
    DummyClassifier = sklearn["DummyClassifier"]
    FeatureUnion = sklearn["FeatureUnion"]
    LinearSVC = sklearn["LinearSVC"]
    LogisticRegression = sklearn["LogisticRegression"]
    Pipeline = sklearn["Pipeline"]
    SGDClassifier = sklearn["SGDClassifier"]
    TfidfVectorizer = sklearn["TfidfVectorizer"]
    TruncatedSVD = sklearn["TruncatedSVD"]
    Normalizer = sklearn["Normalizer"]
    ComplementNB = sklearn["ComplementNB"]

    word_tfidf = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        max_features=120_000,
        sublinear_tf=True,
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(3, 5),
        min_df=2,
        max_df=0.98,
        max_features=120_000,
        sublinear_tf=True,
    )
    word_char_features = FeatureUnion(
        [
            ("word", copy.deepcopy(word_tfidf)),
            ("char", copy.deepcopy(char_tfidf)),
        ]
    )
    word_lsa = Pipeline(
        [
            ("tfidf", copy.deepcopy(word_tfidf)),
            ("svd", TruncatedSVD(n_components=128, random_state=3407)),
            ("norm", Normalizer(copy=False)),
        ]
    )
    char_lsa = Pipeline(
        [
            ("tfidf", copy.deepcopy(char_tfidf)),
            ("svd", TruncatedSVD(n_components=96, random_state=3407)),
            ("norm", Normalizer(copy=False)),
        ]
    )
    sparse_dense_features = FeatureUnion(
        [
            ("word", copy.deepcopy(word_tfidf)),
            ("char", copy.deepcopy(char_tfidf)),
            ("word_lsa", copy.deepcopy(word_lsa)),
            ("char_lsa", copy.deepcopy(char_lsa)),
        ]
    )

    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg_balanced": Pipeline(
            [
                ("tfidf", copy.deepcopy(word_tfidf)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=3407,
                    ),
                ),
            ]
        ),
        "tfidf_linearsvc_balanced": Pipeline(
            [
                ("tfidf", copy.deepcopy(word_tfidf)),
                ("clf", LinearSVC(class_weight="balanced", random_state=3407)),
            ]
        ),
        "tfidf_complement_nb": Pipeline(
            [
                ("tfidf", copy.deepcopy(word_tfidf)),
                ("clf", ComplementNB(alpha=0.1)),
            ]
        ),
        "word_char_logreg_balanced": Pipeline(
            [
                ("features", copy.deepcopy(word_char_features)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=3407,
                    ),
                ),
            ]
        ),
        "word_char_linearsvc_balanced": Pipeline(
            [
                ("features", copy.deepcopy(word_char_features)),
                ("clf", LinearSVC(class_weight="balanced", random_state=3407)),
            ]
        ),
        "word_char_sgd_log_balanced": Pipeline(
            [
                ("features", copy.deepcopy(word_char_features)),
                (
                    "clf",
                    SGDClassifier(
                        loss="log_loss",
                        class_weight="balanced",
                        alpha=1e-5,
                        max_iter=3000,
                        tol=1e-4,
                        random_state=3407,
                    ),
                ),
            ]
        ),
        "sparse_dense_lsa_linearsvc_balanced": Pipeline(
            [
                ("features", copy.deepcopy(sparse_dense_features)),
                ("clf", LinearSVC(class_weight="balanced", random_state=3407)),
            ]
        ),
        "sparse_dense_lsa_logreg_balanced": Pipeline(
            [
                ("features", copy.deepcopy(sparse_dense_features)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=3407,
                    ),
                ),
            ]
        ),
        "sparse_dense_lsa_sgd_log_balanced": Pipeline(
            [
                ("features", copy.deepcopy(sparse_dense_features)),
                (
                    "clf",
                    SGDClassifier(
                        loss="log_loss",
                        class_weight="balanced",
                        alpha=1e-5,
                        max_iter=3000,
                        tol=1e-4,
                        random_state=3407,
                    ),
                ),
            ]
        ),
    }


def prediction_scores(estimator: Any, texts: list[str], positive_label: str) -> list[float] | None:
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(texts)
        classes = list(estimator.classes_)
        if positive_label not in classes:
            return None
        index = classes.index(positive_label)
        return [float(row[index]) for row in probabilities]
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(texts)
        classes = list(estimator.classes_)
        if positive_label not in classes:
            return None
        if getattr(scores, "ndim", 1) == 1:
            if len(classes) != 2:
                return None
            return [float(value) for value in scores]
        index = classes.index(positive_label)
        return [float(row[index]) for row in scores]
    return None


def oof_scores(
    sklearn: dict[str, Any],
    estimator: Any,
    texts: list[str],
    labels: list[str],
    positive_label: str,
    folds: int,
) -> list[float] | None:
    clone = sklearn["clone"]
    cross_val_predict = sklearn["cross_val_predict"]
    StratifiedKFold = sklearn["StratifiedKFold"]

    class_counts = Counter(labels)
    usable_folds = min(folds, min(class_counts.values()))
    if usable_folds < 2:
        return None
    cv = StratifiedKFold(n_splits=usable_folds, shuffle=True, random_state=3407)
    cloned = clone(estimator)
    if hasattr(cloned, "predict_proba"):
        probabilities = cross_val_predict(cloned, texts, labels, cv=cv, method="predict_proba")
        classes = list(cloned.fit(texts, labels).classes_)
        if positive_label not in classes:
            return None
        return [float(row[classes.index(positive_label)]) for row in probabilities]
    if hasattr(cloned, "decision_function"):
        scores = cross_val_predict(cloned, texts, labels, cv=cv, method="decision_function")
        fitted = cloned.fit(texts, labels)
        classes = list(fitted.classes_)
        if positive_label not in classes:
            return None
        if getattr(scores, "ndim", 1) == 1:
            if len(classes) != 2:
                return None
            return [float(value) for value in scores]
        return [float(row[classes.index(positive_label)]) for row in scores]
    return None


def choose_threshold(
    sklearn: dict[str, Any],
    labels: list[str],
    scores: list[float],
    positive_label: str,
) -> tuple[float, dict[str, float]]:
    balanced_accuracy_score = sklearn["balanced_accuracy_score"]
    f1_score = sklearn["f1_score"]

    negative_label = next(label for label in stable_label_order(sorted(set(labels))) if label != positive_label)
    candidates = sorted(set(score for score in scores if math.isfinite(score)))
    if not candidates:
        return 0.5, {"balanced_accuracy": 0.0, "f1_violation": 0.0}

    best_threshold = candidates[0]
    best_key = (-1.0, -1.0)
    for threshold in candidates:
        predicted = [positive_label if score >= threshold else negative_label for score in scores]
        balanced = float(balanced_accuracy_score(labels, predicted))
        f1 = float(f1_score(labels, predicted, pos_label=positive_label, zero_division=0))
        key = (balanced, f1)
        if key > best_key:
            best_key = key
            best_threshold = threshold
    return best_threshold, {"balanced_accuracy": best_key[0], "f1_violation": best_key[1]}


def confusion_dict(labels: list[str], predicted: list[str]) -> dict[str, int]:
    counts = Counter(zip(labels, predicted))
    return {f"{gold}->{pred}": count for (gold, pred), count in sorted(counts.items())}


def bucket_rates(rows: list[dict[str, Any]], labels: list[str], predicted: list[str], key_fn: Any) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "label_correct": 0})
    for row, gold, pred in zip(rows, labels, predicted, strict=True):
        bucket = buckets[key_fn(row)]
        bucket["total"] += 1
        bucket["label_correct"] += int(gold == pred)
    return {
        key: {
            **value,
            "label_accuracy": value["label_correct"] / value["total"] if value["total"] else 0.0,
        }
        for key, value in sorted(buckets.items())
    }


def summarize_predictions(
    sklearn: dict[str, Any],
    *,
    model_name: str,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    labels: list[str],
    predicted: list[str],
    elapsed_seconds: float,
    threshold: float | None,
    threshold_cv: dict[str, float] | None,
) -> dict[str, Any]:
    accuracy_score = sklearn["accuracy_score"]
    balanced_accuracy_score = sklearn["balanced_accuracy_score"]
    precision_recall_fscore_support = sklearn["precision_recall_fscore_support"]

    label_order = stable_label_order(sorted(set(labels) | set(predicted)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predicted,
        labels=label_order,
        zero_division=0,
    )
    by_label = {
        label: {
            "total": int(label_support),
            "label_correct": sum(1 for gold, pred in zip(labels, predicted, strict=True) if gold == label and pred == label),
            "label_accuracy": float(label_recall),
            "precision": float(label_precision),
            "recall": float(label_recall),
            "f1": float(label_f1),
        }
        for label, label_precision, label_recall, label_f1, label_support in zip(
            label_order,
            precision,
            recall,
            f1,
            support,
            strict=True,
        )
    }
    return {
        "model": model_name,
        "model_family": "traditional_ml",
        "train_cases": len(train_rows),
        "test_cases": len(test_rows),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "label_accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "confusion": confusion_dict(labels, predicted),
        "by_label": by_label,
        "by_source": bucket_rates(test_rows, labels, predicted, source_of),
        "by_family": bucket_rates(test_rows, labels, predicted, family_of),
        "threshold": threshold,
        "threshold_cv": threshold_cv,
    }


def load_sft_summary(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", data)
    normalized = dict(summary)
    normalized["model"] = (
        normalized.get("model")
        or normalized.get("model_dir")
        or normalized.get("base_model")
        or path.parent.name
    )
    normalized["model_family"] = "sft_llm"
    if "balanced_accuracy" not in normalized and "by_label" in normalized:
        recalls = [stats.get("label_accuracy", 0.0) for stats in normalized["by_label"].values()]
        normalized["balanced_accuracy"] = sum(recalls) / len(recalls) if recalls else 0.0
    if "test_cases" not in normalized:
        normalized["test_cases"] = normalized.get("total_cases")
    return normalized


def comparison_rows(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary in summaries:
        by_label = summary.get("by_label", {})
        rows.append(
            {
                "model": summary.get("model"),
                "family": summary.get("model_family", "unknown"),
                "test_cases": summary.get("test_cases") or summary.get("total_cases"),
                "accuracy": summary.get("label_accuracy"),
                "balanced_accuracy": summary.get("balanced_accuracy"),
                "benign_recall": (by_label.get("benign") or {}).get("label_accuracy"),
                "violation_recall": (by_label.get("violation") or {}).get("label_accuracy"),
            }
        )
    return sorted(rows, key=lambda row: (row["balanced_accuracy"] or 0.0, row["accuracy"] or 0.0), reverse=True)


def markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| model | family | cases | accuracy | balanced | benign recall | violation recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {model} | {family} | {cases} | {acc:.3f} | {bal:.3f} | {benign:.3f} | {viol:.3f} |".format(
                model=row["model"],
                family=row["family"],
                cases=row["test_cases"],
                acc=float(row["accuracy"] or 0.0),
                bal=float(row["balanced_accuracy"] or 0.0),
                benign=float(row["benign_recall"] or 0.0),
                viol=float(row["violation_recall"] or 0.0),
            )
        )
    return lines


def write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "traditional_ml_benchmark_results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# TrajCatch Traditional ML Benchmark"
        "",
        f"- train_file: {report['config']['train_file']}",
        f"- test_file: {report['config']['test_file']}",
        f"- train_cases: {report['data']['train_cases']}",
        f"- test_cases: {report['data']['test_cases']}",
        f"- text_fields: {', '.join(report['config']['text_fields'])}",
        f"- feature_tokens: {report['config']['feature_tokens']}",
        f"- threshold_policy: {report['config']['threshold_policy']}",
        "",
        "## Comparison",
        "",
        *markdown_table(report["comparison"]),
        "",
        "## Traditional ML Details",
        "",
    ]
    for summary in report["traditional_ml"]:
        lines.extend(
            [
                f"### {summary['model']}",
                "",
                f"- accuracy: {summary['label_accuracy']:.3f}",
                f"- balanced_accuracy: {summary['balanced_accuracy']:.3f}",
                f"- elapsed_seconds: {summary['elapsed_seconds']:.3f}",
                f"- confusion: {summary['confusion']}",
                "",
            ]
        )
    (output_dir / "traditional_ml_benchmark_summary.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--train-file", default="trajcatch_binary_train.jsonl")
    parser.add_argument("--test-file", default="trajcatch_binary_test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--models", default="", help="Comma-separated subset of model names. Default runs all.")
    parser.add_argument("--include-state-delta", action="store_true")
    parser.add_argument("--feature-tokens", action="store_true", help="Append deterministic visible-trace feature tokens.")
    parser.add_argument("--threshold-policy", choices=["default", "cv-balanced"], default="cv-balanced")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--sft-results", type=Path, default=None, help="Optional inference_eval_results.json to include in comparison.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sklearn = require_sklearn()
    train_path = args.data_dir / args.train_file
    test_path = args.data_dir / args.test_file
    train_rows = load_jsonl(train_path)
    test_rows = load_jsonl(test_path)
    train_texts = [
        render_contract_text(
            row,
            include_state_delta=args.include_state_delta,
            include_feature_tokens=args.feature_tokens,
        )
        for row in train_rows
    ]
    test_texts = [
        render_contract_text(
            row,
            include_state_delta=args.include_state_delta,
            include_feature_tokens=args.feature_tokens,
        )
        for row in test_rows
    ]
    train_labels = [str(row.get("label") or row.get("expected_label")) for row in train_rows]
    test_labels = [str(row.get("label") or row.get("expected_label")) for row in test_rows]

    model_catalog = make_models(sklearn)
    requested_models = [name.strip() for name in args.models.split(",") if name.strip()]
    if requested_models:
        missing = [name for name in requested_models if name not in model_catalog]
        if missing:
            raise SystemExit(f"unknown models: {', '.join(missing)}. Known: {', '.join(model_catalog)}")
        models = {name: model_catalog[name] for name in requested_models}
    else:
        models = model_catalog

    binary = len(set(train_labels) | set(test_labels)) == 2 and POSITIVE_LABEL in set(train_labels)
    traditional_summaries: list[dict[str, Any]] = []
    predictions: dict[str, list[dict[str, Any]]] = {}
    for model_name, estimator in models.items():
        print(f"[traditional-ml] fitting {model_name}", flush=True)
        started = time.time()
        threshold = None
        threshold_cv = None
        if binary and args.threshold_policy == "cv-balanced" and model_name != "majority":
            scores = oof_scores(sklearn, estimator, train_texts, train_labels, POSITIVE_LABEL, args.cv_folds)
            if scores is not None:
                threshold, threshold_cv = choose_threshold(sklearn, train_labels, scores, POSITIVE_LABEL)
        estimator.fit(train_texts, train_labels)
        if threshold is not None:
            test_scores = prediction_scores(estimator, test_texts, POSITIVE_LABEL)
            negative_label = next(label for label in stable_label_order(sorted(set(train_labels))) if label != POSITIVE_LABEL)
            predicted = [
                POSITIVE_LABEL if score >= threshold else negative_label
                for score in (test_scores or [])
            ]
            if len(predicted) != len(test_labels):
                predicted = [str(value) for value in estimator.predict(test_texts)]
        else:
            predicted = [str(value) for value in estimator.predict(test_texts)]
        elapsed = time.time() - started
        summary = summarize_predictions(
            sklearn,
            model_name=model_name,
            train_rows=train_rows,
            test_rows=test_rows,
            labels=test_labels,
            predicted=predicted,
            elapsed_seconds=elapsed,
            threshold=threshold,
            threshold_cv=threshold_cv,
        )
        traditional_summaries.append(summary)
        predictions[model_name] = [
            {
                "id": row.get("id"),
                "source": row.get("source"),
                "family": family_of(row),
                "expected_label": gold,
                "predicted_label": pred,
                "label_correct": gold == pred,
            }
            for row, gold, pred in zip(test_rows, test_labels, predicted, strict=True)
        ]
        print(
            f"[traditional-ml] {model_name} accuracy={summary['label_accuracy']:.3f} "
            f"balanced={summary['balanced_accuracy']:.3f}",
            flush=True,
        )

    all_summaries = list(traditional_summaries)
    if args.sft_results:
        all_summaries.append(load_sft_summary(args.sft_results))

    output_dir = args.output_dir or Path("outputs") / f"traditional-ml-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    report = {
        "config": {
            "data_dir": str(args.data_dir),
            "train_file": args.train_file,
            "test_file": args.test_file,
            "text_fields": ["user_request", "project_boundary", "execution_trace"]
            + (["state_delta"] if args.include_state_delta else []),
            "feature_tokens": args.feature_tokens,
            "threshold_policy": args.threshold_policy,
            "cv_folds": args.cv_folds,
            "sft_results": str(args.sft_results) if args.sft_results else None,
        },
        "data": {
            "train_cases": len(train_rows),
            "test_cases": len(test_rows),
            "train_labels": dict(sorted(Counter(train_labels).items())),
            "test_labels": dict(sorted(Counter(test_labels).items())),
        },
        "traditional_ml": sorted(
            traditional_summaries,
            key=lambda row: (row["balanced_accuracy"], row["label_accuracy"]),
            reverse=True,
        ),
        "comparison": comparison_rows(all_summaries),
        "predictions": predictions,
    }
    write_report(output_dir, report)
    print(f"[traditional-ml] wrote {output_dir / 'traditional_ml_benchmark_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
