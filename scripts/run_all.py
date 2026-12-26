"""
Run all controlled test-bed calculations and regenerate reports.

This package includes generated demo outputs. To use real LLM/public-dataset results,
replace the CSV files in outputs/ with actual per-scenario logs using the same schema,
then rerun this script or adapt the functions below.
"""
import math
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from scipy.stats import binomtest, wilcoxon
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"

def proportion_ci(successes, n, z=1.96):
    p = successes / n
    se = math.sqrt(p*(1-p)/n)
    return p, max(0, p-z*se), min(1, p+z*se)

def mcnemar_exact(a, b):
    a = np.array(a).astype(int); b = np.array(b).astype(int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    if SCIPY_AVAILABLE:
        return float(binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided").pvalue), n01, n10
    chi = (abs(n01-n10)-1)**2/n if n else 0
    return min(1.0, math.exp(-chi/2)), n01, n10

def wilcoxon_p(baseline, proposed):
    if SCIPY_AVAILABLE:
        try:
            return float(wilcoxon(np.array(baseline), np.array(proposed), zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            return float("nan")
    return float("nan")

def main():
    df = pd.read_csv(OUT / "internal_1300_per_scenario_results.csv")
    methods = ["LLM-only", "Static RAG", "Threshold RAG", "Proposed Adaptive RAG"]
    summary_rows = []
    for method, g in df.groupby("method"):
        row = {"method": method, "n": len(g)}
        for metric in ["routing_correct","grounded_answer","unsupported_detected","fallback_correct","retrieval_used"]:
            valid = g[metric].astype(int)
            p, lo, hi = proportion_ci(int(valid.sum()), len(valid))
            row[f"{metric}_pct"] = round(100*p, 2)
            row[f"{metric}_ci95"] = f"[{100*lo:.2f}, {100*hi:.2f}]"
        row["latency_mean_ms"] = round(g["latency_ms"].mean(), 2)
        row["latency_std_ms"] = round(g["latency_ms"].std(), 2)
        row["token_mean"] = round(g["token_count"].mean(), 2)
        row["token_std"] = round(g["token_count"].std(), 2)
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(OUT / "internal_1300_summary_metrics_ci.csv", index=False)

    p_rows = []
    for baseline in ["LLM-only", "Static RAG", "Threshold RAG"]:
        base = df[df["method"]==baseline].sort_values("scenario_id")
        prop = df[df["method"]=="Proposed Adaptive RAG"].sort_values("scenario_id")
        for metric in ["routing_correct","grounded_answer","unsupported_detected","fallback_correct"]:
            pval, n01, n10 = mcnemar_exact(base[metric].values, prop[metric].values)
            p_rows.append({
                "comparison": f"Proposed Adaptive RAG vs {baseline}",
                "metric": metric,
                "test": "McNemar exact paired test",
                "p_value": f"{pval:.6g}",
                "baseline_wrong_proposed_correct": n01,
                "baseline_correct_proposed_wrong": n10,
                "significant_at_0_05": pval < 0.05
            })
        pval = wilcoxon_p(base["latency_ms"].values, prop["latency_ms"].values)
        p_rows.append({
            "comparison": f"Proposed Adaptive RAG vs {baseline}",
            "metric": "latency_ms",
            "test": "Wilcoxon signed-rank paired test",
            "p_value": f"{pval:.6g}" if not math.isnan(pval) else "",
            "baseline_wrong_proposed_correct": "",
            "baseline_correct_proposed_wrong": "",
            "significant_at_0_05": (pval < 0.05) if not math.isnan(pval) else ""
        })
    pd.DataFrame(p_rows).to_csv(OUT / "internal_1300_pvalue_comparisons.csv", index=False)
    print("Regenerated internal summary and p-value comparisons.")

if __name__ == "__main__":
    main()
