"""Just-in-time (JIT) trigger test: does using a SHORTER prediction horizon for action a1 help?

PYTHONPATH=src python -m qos.jit --dataset lumos --folds 5 --delays 1,2,3,5 --alphas 0.5
PYTHONPATH=src python -m qos.jit --dataset irish --folds 5 --delays 1,2,3,5 --alphas 0.5

The default (qos.cv) picks the smallest trained horizon H >= d+5 (H=10 for d<=5), so the alarm fires up to ~10 s before
a breach and the action window (starts at t+d, lasts T) is mostly spent BEFORE the breach. JIT uses a shorter horizon
H (1, 5 or 10 s): the alarm fires at most H s ahead, so more of the window lands on the breach.
Same protocol as qos.cv: trace-level k-fold, tau per (d, H) chosen on VAL so the signalling cost matches REACTIVE's,
paired bootstrap over traces vs reactive. XGBoost only (never import torch here).
Writes results/jit_<dataset>.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from .baselines import feature_cols
from .cv import make_folds, predict_frame
from .policy import DEFAULT_ACTIONS, benefit_seconds, bootstrap_ci, deciders, per_segment, summarize
from .prep import build_table, compute_R

HS = (1, 5, 10)


def run(dataset, cfg, folds, delays, alphas, seed):
    proc = Path(cfg["out_dir"]) / dataset
    series = pd.read_parquet(proc / "series.parquet")
    traces = sorted(series["trace_id"].unique())
    H_list = cfg["horizons"]
    hs = [h for h in HS if h in H_list]
    base = cfg.get("policy", {}).get("actions", DEFAULT_ACTIONS)
    rng = np.random.RandomState(seed)
    names = ["none", "reactive"] + [f"proactive_H{h}" for h in hs]
    store = {(d, al, n): [] for d in delays for al in alphas for n in names}
    taus = {(d, al, h): [] for d in delays for al in alphas for h in hs}
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)

    for f, test_tr in enumerate(make_folds(traces, folds, seed)):
        rest = [t for t in traces if t not in set(test_tr)]
        val_tr = list(rng.choice(rest, size=max(2, int(round(0.2 * len(rest)))), replace=False))
        train_tr = [t for t in rest if t not in set(val_tr)]
        S = series.copy()
        S["split"] = S["trace_id"].map({**{t: "train" for t in train_tr}, **{t: "val" for t in val_tr},
                                        **{t: "test" for t in test_tr}})
        strain = S[S.split == "train"]
        R = compute_R(strain, cfg["breach"]["percentile"])
        table = build_table(S, R, cfg)
        feats = feature_cols(table, H_list)
        tr = table[table.split == "train"]
        clfs = {H: xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, subsample=0.8,
                                     colsample_bytree=0.8, random_state=seed + f, n_jobs=-1, tree_method="hist")
                .fit(tr[feats], tr[f"breach_{H}"].astype(int)) for H in H_list}
        Pval = predict_frame(table[table.split == "val"], clfs, feats, H_list)
        Ptest = predict_frame(table[table.split == "test"], clfs, feats, H_list)
        for d in delays:
            acts_by_h = {h: {"a1": {**base["a1"], "d": d, "H": h}, "a2": {**base["a2"], "d": d + 3}} for h in hs}
            reactive = deciders(R, acts_by_h[hs[0]], {"a1": 1.0, "a2": 1.0})[0]
            for al in alphas:
                rc = summarize(per_segment(Pval, R, al, reactive, acts_by_h[hs[0]]), acts_by_h[hs[0]])["cost_per_hour"]
                pols = {"none": lambda g: (lambda t: None), "reactive": reactive}
                for h in hs:
                    acts = acts_by_h[h]
                    B = {"a1": benefit_seconds(strain, R, acts["a1"]), "a2": 1.0}
                    pf = deciders(R, acts, B)[1]
                    costs = [summarize(per_segment(Pval, R, al, pf(t), acts), acts)["cost_per_hour"] for t in grid]
                    tau = float(grid[int(np.argmin(np.abs(np.array(costs) - rc)))])
                    taus[(d, al, h)].append(tau)
                    pols[f"proactive_H{h}"] = pf(tau)
                for n, fn in pols.items():
                    D = per_segment(Ptest, R, al, fn, acts_by_h[hs[0]] if n in ("none", "reactive") else acts_by_h[int(n.split("H")[1])])
                    D["deficit"] = D["deficit"] / R
                    store[(d, al, n)].append(D)
        print(f"fold {f + 1}/{folds}: R={R:.2f}, train/val/test = {len(train_tr)}/{len(val_tr)}/{len(test_tr)}", flush=True)

    out = []
    for d in delays:
        for al in alphas:
            per = {n: pd.concat(store[(d, al, n)]) for n in names}
            ci = bootstrap_ci(per)
            ci["d1"], ci["alpha"], ci["dataset"], ci["n_traces"] = d, al, dataset, len(per["none"])
            ci["tau_matched_mean"] = ci["policy"].map(
                lambda p: float(np.mean(taus[(d, al, int(p.split("H")[1]))])) if p.startswith("proactive_H") else np.nan)
            out.append(ci)
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--delays", default="1,2,3,5")
    ap.add_argument("--alphas", default="0.5")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    res = run(a.dataset, cfg, a.folds, [int(x) for x in a.delays.split(",")], [float(x) for x in a.alphas.split(",")], a.seed)
    Path(a.results).mkdir(exist_ok=True)
    res.to_csv(Path(a.results) / f"jit_{a.dataset}.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["d1", "policy", "red_mean", "red_lo", "red_hi", "cost_mean", "dred_mean", "dred_lo", "dred_hi", "p_better", "tau_matched_mean"]
    for al in sorted(res.alpha.unique()):
        print(f"\n{a.dataset}: {res.n_traces.iloc[0]} traces, alpha={al}. Horizon H = how far ahead the alarm looks "
              f"(smaller = later alarm = closer to just-in-time). tau matched to reactive cost on VAL.")
        print(res[res.alpha == al][cols].round(3).to_string(index=False))
    print("saved", Path(a.results) / f"jit_{a.dataset}.csv")


if __name__ == "__main__":
    main()
