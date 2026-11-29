"""Trace-level k-fold cross-validation of the full pipeline (model + policies).

PYTHONPATH=src python -m qos.cv --dataset irish --folds 5 --delays 1,2,3,5
PYTHONPATH=src python -m qos.cv --dataset lumos --folds 5 --delays 2

Per fold: test = held-out traces; val = 20% of the rest (used ONLY to pick the cost-matched tau);
train = remainder. R, labels, B (benefit seconds) and the model use TRAIN traces only.
Pooled per-trace results over all folds -> bootstrap CIs over traces, paired vs reactive.
Deficit is normalised by the fold's R so folds with different R can be pooled.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from .baselines import feature_cols
from .policy import (DEFAULT_ACTIONS, benefit_seconds, bootstrap_ci, deciders, horizon_for_delay, hybrid_factory,
                     per_segment, summarize)
from .prep import build_table, compute_R


def make_folds(traces, k, seed):
    perm = np.random.RandomState(seed).permutation(len(traces))
    return [[traces[i] for i in perm[f::k]] for f in range(k)]


def predict_frame(df, clfs, feats, horizons):
    P = df[["trace_id", "seg", "t", "thr", "ok_now"]].copy()
    for H in horizons:
        P[f"p_breach_{H}"] = clfs[H].predict_proba(df[feats])[:, 1]
    return P


def run_cv(dataset, cfg, folds=5, delays=(2,), alphas=(0.5,), seed=42, verbose=True):
    proc = Path(cfg["out_dir"]) / dataset
    series = pd.read_parquet(proc / "series.parquet")
    traces = sorted(series["trace_id"].unique())
    H_list = cfg["horizons"]
    pc = cfg.get("policy", {})
    base_actions = pc.get("actions", DEFAULT_ACTIONS)
    rng = np.random.RandomState(seed)
    fold_sets = make_folds(traces, folds, seed)
    names = ["none", "reactive", "proactive_matched", "proactive_t0.3", "hybrid_t0.5", "hybrid_t0.3", "cost_aware_a1_l2", "cost_aware_l2"]
    store = {(d, al, n): [] for d in delays for al in alphas for n in names}
    taus_chosen = {d: [] for d in delays}

    for f, test_tr in enumerate(fold_sets):
        rest = [t for t in traces if t not in set(test_tr)]
        n_val = max(2, int(round(0.2 * len(rest))))
        val_tr = list(rng.choice(rest, size=n_val, replace=False))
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
            acts = {"a1": {**base_actions["a1"], "d": d, "H": horizon_for_delay(d, H_list)},
                    "a2": {**base_actions["a2"], "d": d + 3}}
            B = {k: benefit_seconds(strain, R, v) for k, v in acts.items()}
            reactive, pf, cf = deciders(R, acts, B)
            for al in alphas:
                # tau matched on VAL so proactive's cost ~= reactive's cost
                rc = summarize(per_segment(Pval, R, al, reactive, acts), acts)["cost_per_hour"]
                grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
                costs = [summarize(per_segment(Pval, R, al, pf(t), acts), acts)["cost_per_hour"] for t in grid]
                tau_m = float(grid[int(np.argmin(np.abs(np.array(costs) - rc)))])
                if al == alphas[0]:
                    taus_chosen[d].append(tau_m)
                pols = {"none": lambda g: (lambda t: None), "reactive": reactive,
                        "proactive_matched": pf(tau_m), "proactive_t0.3": pf(0.3),
                        "hybrid_t0.5": hybrid_factory(R, acts, 0.5), "hybrid_t0.3": hybrid_factory(R, acts, 0.3),
                        "cost_aware_a1_l2": cf(2, only_a1=True), "cost_aware_l2": cf(2)}
                for n, fn in pols.items():
                    D = per_segment(Ptest, R, al, fn, acts)
                    D["deficit"] = D["deficit"] / R  # normalise by this fold's R
                    store[(d, al, n)].append(D)
        if verbose:
            print(f"fold {f + 1}/{folds}: R={R:.2f}, train/val/test traces = {len(train_tr)}/{len(val_tr)}/{len(test_tr)}",
                  flush=True)

    out = []
    for d in delays:
        for al in alphas:
            per = {n: pd.concat(store[(d, al, n)]) for n in names}
            ci = bootstrap_ci(per)
            ci["d1"], ci["alpha"], ci["dataset"] = d, al, dataset
            ci["n_traces"] = len(per["none"])
            ci["tau_matched_mean"] = float(np.mean(taus_chosen[d])) if al == alphas[0] else np.nan
            out.append(ci)
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--delays", default="2")
    ap.add_argument("--alphas", default="0.5")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    res = run_cv(a.dataset, cfg, a.folds, [int(x) for x in a.delays.split(",")],
                 [float(x) for x in a.alphas.split(",")], a.seed)
    Path(a.results).mkdir(exist_ok=True)
    f = Path(a.results) / f"cv_{a.dataset}.csv"
    res.to_csv(f, index=False)
    pd.set_option("display.width", 220)
    cols = ["d1", "policy", "red_mean", "red_lo", "red_hi", "cost_mean", "dred_mean", "dred_lo", "dred_hi", "p_better"]
    for al in sorted(res.alpha.unique()):
        print(f"\n{a.dataset}: {res.n_traces.iloc[0]} traces pooled over {a.folds} folds (alpha={al})")
        print(res[res.alpha == al][cols].round(3).to_string(index=False))
    print("mean val-matched tau per delay:", res.groupby("d1")["tau_matched_mean"].first().round(2).to_dict())
    print("saved", f)


if __name__ == "__main__":
    main()
