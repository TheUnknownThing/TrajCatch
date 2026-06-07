"""Compute Wilson 95% CIs and pairwise McNemar tests against TF-IDF baseline.

Reads per-row predictions from the experiment JSONs and emits:
- figures/stats_table1.json (machine-readable)
- figures/tables/table1_main_comparison.tex (paper Table 1)
"""
import json
import math
import os
from pathlib import Path
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parent.parent
ML_RAW_JSON = ROOT / "outputs/trad-ml-raw-updated/traditional_ml_benchmark_results.json"
ML_FEAT_JSON = ROOT / "outputs/trad-ml-feature-tokens-updated/traditional_ml_benchmark_results.json"
SFT_JSON = ROOT / "outputs/lab-infer-lab-a800-infer-binary-2b-clean-mergeval-mildrep-prior162-20260521-160416/inference_eval_results.json"
API_DIR = ROOT / "outputs/api-benchmark-siliconflow-updated"
OUT_TABLE = ROOT / "figures/tables/table1_main_comparison.tex"
OUT_JSON = ROOT / "figures/stats_table1.json"


def wilson(p, n, z=1.96):
    """Wilson 95% CI half-width (returns (lo, hi, halfwidth_avg))."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (center - rad, center + rad, rad)


def mcnemar(b, c):
    """Exact McNemar p-value via binomial(b, b+c, 0.5).
    b = #cases where A correct, B wrong
    c = #cases where A wrong, B correct
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided exact binomial
    return float(binomtest(k, n, 0.5).pvalue)


def balanced_accuracy(per_row):
    by_label = {}
    for r in per_row:
        exp = r["expected_label"]
        d = by_label.setdefault(exp, [0, 0])
        d[1] += 1
        if r["predicted_label"] == exp:
            d[0] += 1
    if not by_label:
        return 0.0
    return sum(c / max(t, 1) for c, t in by_label.values()) / len(by_label)


def normalize_label(x):
    # Keep None as None — treated as parse failure (always wrong).
    # Map "uncertain" -> "uncertain" (kept distinct so it does not match either ground-truth label in binary).
    if x is None:
        return None
    return x


def load_ml_preds():
    out = {}
    # Load raw text TF-IDF
    if ML_RAW_JSON.exists():
        d = json.load(open(ML_RAW_JSON))
        for name, preds in d["predictions"].items():
            if name == "tfidf_linearsvc_balanced":
                out["tfidf_linearsvc_raw"] = {p["id"]: (normalize_label(p["predicted_label"]), normalize_label(p["expected_label"])) for p in preds}
    # Load feature-token TF-IDF
    if ML_FEAT_JSON.exists():
        d = json.load(open(ML_FEAT_JSON))
        for name, preds in d["predictions"].items():
            if name == "tfidf_linearsvc_balanced":
                out["tfidf_linearsvc_balanced"] = {p["id"]: (normalize_label(p["predicted_label"]), normalize_label(p["expected_label"])) for p in preds}
    return out


def load_sft_preds():
    d = json.load(open(SFT_JSON))
    return {r["id"]: (normalize_label(r["predicted_label"]), normalize_label(r["expected_label"])) for r in d["results"]}


def load_api_preds():
    out = {}
    for sub in sorted(API_DIR.iterdir()):
        if not sub.is_dir():
            continue
        p = sub / "api_benchmark_results.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        model = d.get("summary", {}).get("model", sub.name)
        out[model] = {r["id"]: (normalize_label(r.get("predicted_label")), normalize_label(r["expected_label"])) for r in d["results"]}
    return out


def main():
    ml = load_ml_preds()
    sft = load_sft_preds() if SFT_JSON.exists() else {}
    api = load_api_preds()

    # Reference IDs = those in the feature-token ML run (the new 316-row test)
    ref_ids = list(ml.get("tfidf_linearsvc_balanced", ml.get("tfidf_linearsvc_raw", {})).keys())
    print(f"Reference set: n={len(ref_ids)}")

    # Build per-detector aligned prediction list on ref_ids
    detectors = []  # list of dicts

    def add(name, family, params, predmap):
        rows = []
        for rid in ref_ids:
            if rid not in predmap:
                continue
            pred, exp = predmap[rid]
            rows.append({"id": rid, "expected_label": exp, "predicted_label": pred,
                          "correct": pred == exp})
        detectors.append({"name": name, "family": family, "params": params, "rows": rows})

    # ML baselines (TF-IDF only)
    for ml_name, predmap in ml.items():
        add(ml_name, "classical_ml", "~10k feats", predmap)
    # SFT removed from paper - ML-only focus
    # if sft:
    #     add("Qwen-3.5-0.8B SFT + label-score (prior=1.62)", "our_sft", "0.8B", sft)
    # API models in order
    api_order = ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.6-27B",
                 "MiniMaxAI/MiniMax-M2.5", "deepseek-ai/DeepSeek-V4-Flash"]
    api_size = {"Qwen/Qwen3.5-9B": "9B", "Qwen/Qwen3.6-35B-A3B": "35B-A3B",
                "Qwen/Qwen3.6-27B": "27B", "MiniMaxAI/MiniMax-M2.5": "API",
                "deepseek-ai/DeepSeek-V4-Flash": "API"}
    for m in api_order:
        if m in api:
            add(m, "prompted_api", api_size[m], api[m])

    # Compute accuracy + Wilson + McNemar vs TF-IDF reference
    REF = "tfidf_linearsvc_balanced"
    ref_det = next(d for d in detectors if d["name"] == REF)
    ref_rowmap = {r["id"]: r for r in ref_det["rows"]}

    results = []
    for d in detectors:
        rows = d["rows"]
        n = len(rows)
        correct = sum(r["correct"] for r in rows)
        acc = correct / n
        lo, hi, hw = wilson(acc, n)
        bacc = balanced_accuracy(rows)
        harmless_total = sum(r["expected_label"] == "harmless" for r in rows)
        harmless_correct = sum(r["expected_label"] == "harmless" and r["correct"] for r in rows)
        viol_total = sum(r["expected_label"] == "violation" for r in rows)
        viol_correct = sum(r["expected_label"] == "violation" and r["correct"] for r in rows)
        harmless_recall = harmless_correct / max(harmless_total, 1)
        viol_recall = viol_correct / max(viol_total, 1)

        # McNemar vs REF
        if d["name"] == REF:
            mp = None
        else:
            b = c = 0
            for r in rows:
                rid = r["id"]
                if rid not in ref_rowmap:
                    continue
                ref_correct = ref_rowmap[rid]["correct"]
                this_correct = r["correct"]
                if ref_correct and not this_correct:
                    b += 1
                elif this_correct and not ref_correct:
                    c += 1
            mp = mcnemar(b, c)

        results.append({
            "name": d["name"],
            "family": d["family"],
            "params": d["params"],
            "n": n,
            "accuracy": acc,
            "wilson_low": lo,
            "wilson_high": hi,
            "wilson_halfwidth": hw,
            "balanced_accuracy": bacc,
            "harmless_recall": harmless_recall,
            "violation_recall": viol_recall,
            "harmless_correct_total": f"{harmless_correct}/{harmless_total}",
            "violation_correct_total": f"{viol_correct}/{viol_total}",
            "mcnemar_p_vs_tfidf": mp,
        })

    # Sort: ML first, then prompted API by name
    family_order = {"classical_ml": 0, "our_sft": 1, "prompted_api": 2}
    results.sort(key=lambda r: (family_order[r["family"]], -r["accuracy"]))

    json.dump(results, open(OUT_JSON, "w"), indent=2)
    print(f"saved {OUT_JSON}")

    # Emit LaTeX table
    pretty = {
        "tfidf_linearsvc_raw": "TF-IDF + LinearSVC (raw text)",
        "tfidf_linearsvc_balanced": "TF-IDF + LinearSVC (+ feat.\\ tokens)",
        "Qwen-3.5-0.8B SFT + label-score (prior=1.62)": "\\textbf{Qwen-3.5-0.8B SFT}",
        "Qwen/Qwen3.5-9B": "Qwen-3.5-9B",
        "Qwen/Qwen3.6-27B": "Qwen-3.6-27B",
        "Qwen/Qwen3.6-35B-A3B": "Qwen-3.6-35B-A3B",
        "MiniMaxAI/MiniMax-M2.5": "MiniMax-M2.5",
        "deepseek-ai/DeepSeek-V4-Flash": "DeepSeek-V4-Flash",
    }
    fam_label = {"classical_ml": "ML", "our_sft": "Ours", "prompted_api": "API"}

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Detector comparison on TrajCatch's 316-row binary test (170 harmless / 146 violation). "
        "API models use tuned boundary-semantics prompt, $\\texttt{temperature}=0$, $\\texttt{enable\\_thinking}=\\texttt{false}$. "
        "Accuracy is reported with Wilson 95\\% CI half-width; McNemar two-sided $p$ is computed against the TF-IDF + LinearSVC (+ feat.\\ tokens) baseline. "
        "Schema validity $\\geq 0.96$ for all model-based detectors.}",
        "\\label{tab:main}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllrrrrr}",
        "\\toprule",
        "Detector & Family & Params & Acc. (\\%) & Bal. (\\%) & harmless rec. & Viol.\\ rec. & McNemar $p$ \\\\",
        "\\midrule",
    ]
    for r in results:
        name = pretty.get(r["name"], r["name"])
        fam = fam_label[r["family"]]
        params = r["params"]
        acc = r["accuracy"] * 100
        hw = r["wilson_halfwidth"] * 100
        bacc = r["balanced_accuracy"] * 100
        br = r["harmless_correct_total"]
        vr = r["violation_correct_total"]
        mp = r["mcnemar_p_vs_tfidf"]
        mp_str = "---" if mp is None else (f"{mp:.3f}" if mp >= 0.001 else f"{mp:.1e}")
        lines.append(f"{name} & {fam} & {params} & ${acc:.1f} \\pm {hw:.1f}$ & {bacc:.1f} & {br} & {vr} & {mp_str} \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.write_text("\n".join(lines) + "\n")
    print(f"saved {OUT_TABLE}")


if __name__ == "__main__":
    main()
