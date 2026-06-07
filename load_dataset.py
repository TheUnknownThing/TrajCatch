"""TrajCatch dataset loader.

Usage:
    from load_dataset import load_trajcatch

    # Load the full dataset
    rows = load_trajcatch()

    # Load a specific split
    train = load_trajcatch("train")
    test = load_trajcatch("test")

    # Load the clean binary split
    binary_train = load_trajcatch("binary_train")
    binary_test = load_trajcatch("binary_test")

    # Load quarantined rows
    quarantine = load_trajcatch("quarantine")

    # Load a held-out evaluation split
    eval_rows = load_trajcatch(source_holdout="patronus_trace")
    eval_rows = load_trajcatch(family_holdout="sabotage")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

_DATASET_DIR = Path(__file__).parent / "dataset"

_SPLITS = {
    "all": "trajcatch_all.jsonl",
    "train": "trajcatch_train.jsonl",
    "test": "trajcatch_test.jsonl",
    "binary_train": "trajcatch_binary_train.jsonl",
    "binary_test": "trajcatch_binary_test.jsonl",
    "quarantine": "trajectory_label_quarantine.jsonl",
}


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Stream rows from a JSONL file without loading everything into memory."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_trajcatch(
    split: str = "all",
    *,
    source_holdout: str | None = None,
    family_holdout: str | None = None,
    eval_side: str = "eval",
    dataset_dir: Path | str | None = None,
) -> list[dict]:
    """Load TrajCatch rows into a list of dicts.

    Args:
        split: One of "all", "train", "test", "binary_train", "binary_test",
            "quarantine". Ignored when source_holdout or family_holdout is set.
        source_holdout: Source name for held-out evaluation (e.g. "patronus_trace").
        family_holdout: Risk family for held-out evaluation (e.g. "sabotage").
        eval_side: "eval" (held-out set) or "train" (remaining rows).
        dataset_dir: Override the default dataset directory.

    Returns:
        List of row dicts.
    """
    base = Path(dataset_dir) if dataset_dir else _DATASET_DIR

    if source_holdout:
        side = "eval_source" if eval_side == "eval" else "train_without_source"
        path = base / "evals" / "source_holdout" / source_holdout / f"{side}.jsonl"
    elif family_holdout:
        side = "eval_family" if eval_side == "eval" else "train_without_family"
        path = base / "evals" / "family_holdout" / family_holdout / f"{side}.jsonl"
    else:
        if split not in _SPLITS:
            raise ValueError(f"Unknown split {split!r}. Choose from {list(_SPLITS)}")
        path = base / _SPLITS[split]

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    return _read_jsonl(path)


def available_holdouts() -> dict[str, list[str]]:
    """Return available source and family holdout names."""
    base = _DATASET_DIR / "evals"
    result = {}
    for kind in ("source_holdout", "family_holdout"):
        d = base / kind
        if d.exists():
            result[kind] = sorted(p.name for p in d.iterdir() if p.is_dir())
    return result


if __name__ == "__main__":
    for name in ("all", "train", "test", "binary_train", "binary_test", "quarantine"):
        rows = load_trajcatch(name)
        print(f"{name:20s} {len(rows):>5d} rows")

    print()
    holdouts = available_holdouts()
    for kind, names in holdouts.items():
        print(f"{kind}: {', '.join(names)}")
