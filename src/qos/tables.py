"""Final accuracy tables (onset task = the proactive problem) from baselines / xgbcal / deep CSVs.

PYTHONPATH=src python -m qos.tables [--subset onset]
Writes results/final_accuracy_<subset>.csv (long) and results/final_accuracy_<subset>.md (one table per dataset/metric).
Calibrated rows are used for xgbcal/tcn/lstm (probs == 'cal'); baselines and plain xgboost have no calibration.
Means over seeds (baselines are single-seed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ORDER = ["persistence", "moving_avg5", "ar_ridge", "xgboost", "xgbcal", "tcn", "lstm"]
METRICS = ["auroc", "auprc", "f1", "precision", "recall", "brier"]


def md_table(t):
    try:
        return t.to_markdown()
    except ImportError:  # tabulate not installed
        return t.to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="onset")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    R = Path(a.results)
    parts = []
    for ds in ["lumos", "irish"]:
        b = R / f"baselines_{ds}.csv"
        if b.exists():
            parts.append(pd.read_csv(b))
        for k in ("xgbcal", "deep"):
            f = R / f"{k}_{ds}.csv"
            if f.exists():
                d = pd.read_csv(f)
                parts.append(d[d["probs"] == "cal"].drop(columns="probs"))
    df = pd.concat(parts, ignore_index=True)
    df = df[df["subset"] == a.subset]
    g = df.groupby(["dataset", "model", "H"])[METRICS].mean().reset_index()
    g["model"] = pd.Categorical(g["model"], ORDER, ordered=True)
    g = g.sort_values(["dataset", "model", "H"])
    g.to_csv(R / f"final_accuracy_{a.subset}.csv", index=False)
    md = []
    for ds in g.dataset.unique():
        for m in ["auroc", "auprc", "f1"]:
            t = g[g.dataset == ds].pivot(index="model", columns="H", values=m).round(3).dropna(how="all")
            md.append(f"### {ds} - {m} ({a.subset})\n\n{md_table(t)}\n")
    (R / f"final_accuracy_{a.subset}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
