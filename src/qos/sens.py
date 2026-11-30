"""Sensitivity figure + table from the sweep outputs (run after sweep.sh).

PYTHONPATH=src python -m qos.sens
Reads results_p10/cv_<ds>.csv, results_p30/cv_<ds>.csv, results_alpha/cv_<ds>.csv (alpha 0.25/0.5/1.0 at P20).
Writes figures/fig_sensitivity.png and results/sensitivity_matched.csv
Quantity: paired gain of cost-matched proactive over reactive (deficit-reduction difference, 95% CI over traces).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COL = ["#257de0", "#f47230", "#6a4ce2"]


def load(root, ds):
    f = Path(root) / f"cv_{ds}.csv"
    return pd.read_csv(f) if f.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", default="figures")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    Path(a.figs).mkdir(exist_ok=True)
    Path(a.results).mkdir(exist_ok=True)
    rows = []
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for j, ds in enumerate(["lumos", "irish"]):
        base = load("results_alpha", ds)
        if base is None:
            continue
        sets = {"P20 (headline)": base[base.alpha == 0.5], "P10": load("results_p10", ds), "P30": load("results_p30", ds)}
        for i, (lab, df) in enumerate(sets.items()):
            if df is None:
                continue
            m = df[(df.policy == "proactive_matched") & (df.alpha == 0.5)].sort_values("d1")
            ax[0, j].errorbar(m.d1 + 0.05 * (i - 1), m.dred_mean, [m.dred_mean - m.dred_lo, m.dred_hi - m.dred_mean],
                              marker="o", capsize=3, color=COL[i], label=f"R = {lab}")
            rows.append(m.assign(sweep="R", setting=lab))
        for i, al in enumerate(sorted(base.alpha.unique())):
            m = base[(base.policy == "proactive_matched") & (base.alpha == al)].sort_values("d1")
            ax[1, j].errorbar(m.d1 + 0.05 * (i - 1), m.dred_mean, [m.dred_mean - m.dred_lo, m.dred_hi - m.dred_mean],
                              marker="o", capsize=3, color=COL[i], label=f"alpha = {al}")
            rows.append(m.assign(sweep="alpha", setting=str(al)))
        ax[0, j].set_title(f"{ds.capitalize()}: breach threshold R")
        ax[1, j].set_title(f"{ds.capitalize()}: action effect alpha")
        for r in (0, 1):
            ax[r, j].axhline(0, color="grey", lw=0.8)
            ax[r, j].legend(frameon=False, fontsize=8)
            ax[r, j].set_ylabel("gain over reactive\n(deficit reduction, equal cost)")
        ax[1, j].set_xlabel("action delay d (s)")
        ax[1, j].set_xticks([1, 2, 3, 5])
    fig.suptitle("Sensitivity of proactive-vs-reactive gain (95% CI over traces)")
    fig.tight_layout()
    fig.savefig(Path(a.figs) / "fig_sensitivity.png", dpi=200)
    if rows:
        pd.concat(rows).to_csv(Path(a.results) / "sensitivity_matched.csv", index=False)
    print("saved", Path(a.figs) / "fig_sensitivity.png")


if __name__ == "__main__":
    main()
