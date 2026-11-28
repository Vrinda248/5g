"""Paper/slide figures from results/*.csv.   PYTHONPATH=src python -m qos.figs [--results results] [--out figures]

fig1_gain_vs_delay.png   paired gain of cost-matched proactive over reactive vs action delay d (95% CI over traces)
fig2_pareto.png          cost vs QoS-deficit reduction (alpha=0.5), one panel per dataset
fig3_onset_auroc.png     onset-breach AUROC vs horizon: persistence vs XGBoost
Missing input files are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = {"lumos": "#257de0", "irish": "#f47230", "a": "#257de0", "b": "#f47230", "c": "#6a4ce2"}
NAMES = {"lumos": "Lumos5G (mmWave)", "irish": "Irish 5G"}


def style(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def fig1(res, out):
    fig, ax = plt.subplots(figsize=(6.4, 4), dpi=200)
    style(ax)
    any_ = False
    for ds in ["lumos", "irish"]:
        f = res / f"cv_{ds}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d = d[(d.policy == "proactive_matched") & (d.alpha == d.alpha.min())].sort_values("d1")
        x, y = d.d1.to_numpy(), 100 * d.dred_mean.to_numpy()
        ax.fill_between(x, 100 * d.dred_lo, 100 * d.dred_hi, color=C[ds], alpha=0.18, lw=0)
        ax.plot(x, y, "-o", color=C[ds], lw=2, ms=6, mec="white", mew=1.5,
                label=f"{NAMES[ds]} (n={int(d.n_traces.iloc[0])} traces)")
        any_ = True
    if not any_:
        return
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("Action delay d (s): decision to effect")
    ax.set_ylabel("QoS-deficit reduction vs reactive\n(percentage points, equal cost)")
    ax.set_title("Proactive vs reactive at equal signalling cost (95% CI over traces)", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "fig1_gain_vs_delay.png", facecolor="white")
    plt.close(fig)


def fig2(res, out, model="xgboost", seed=42):
    files = [(ds, res / f"policy_{ds}_{model}_s{seed}.csv") for ds in ["lumos", "irish"]]
    files = [(d, f) for d, f in files if f.exists()]
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(5.6 * len(files), 4), dpi=200, squeeze=False)
    for ax, (ds, f) in zip(axes[0], files):
        style(ax)
        d = pd.read_csv(f)
        d = d[d.alpha == 0.5]
        pa = d[d.policy == "proactive_a1"].sort_values("cost_per_hour")
        ca = d[d.policy == "cost_aware_a1"].sort_values("cost_per_hour")
        ra = d[d.policy == "reactive"].iloc[0]
        ax.plot(pa.cost_per_hour, 100 * pa.deficit_reduction, "-o", color=C["a"], lw=2, ms=5, mec="white", label="Proactive (threshold sweep)")
        ax.plot(ca.cost_per_hour, 100 * ca.deficit_reduction, "-s", color=C["c"], lw=2, ms=5, mec="white", label="Cost-aware (value sweep)")
        ax.plot([ra.cost_per_hour], [100 * ra.deficit_reduction], "D", color=C["b"], ms=9, mec="white", mew=1.5, label="Reactive")
        ax.set_xlabel("Signalling cost (units / hour)")
        ax.set_ylabel("QoS-deficit reduction (%)")
        ax.set_title(NAMES[ds], loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig2_pareto.png", facecolor="white")
    plt.close(fig)


def fig3(res, out):
    files = [(ds, res / f"baselines_{ds}.csv") for ds in ["lumos", "irish"]]
    files = [(d, f) for d, f in files if f.exists()]
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(5.2 * len(files), 3.8), dpi=200, squeeze=False)
    for ax, (ds, f) in zip(axes[0], files):
        style(ax)
        d = pd.read_csv(f)
        d = d[d.subset == "onset"].groupby(["model", "H"])["auroc"].mean().reset_index()
        for m, col, lab in [("persistence", C["b"], "Persistence"), ("xgboost", C["a"], "XGBoost")]:
            s = d[d.model == m].sort_values("H")
            ax.plot(s.H, s.auroc, "-o", color=col, lw=2, ms=6, mec="white", label=lab)
        ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 30])
        ax.set_xticklabels(["1", "5", "10", "30"])
        ax.set_ylim(0.45, 1.0)
        ax.set_xlabel("Prediction horizon (s)")
        ax.set_ylabel("Onset-breach AUROC")
        ax.set_title(NAMES[ds], loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "fig3_onset_auroc.png", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    res = Path(a.results)
    fig1(res, out)
    fig2(res, out)
    fig3(res, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
