"""When is the pre-established dedicated flow (a2) worth it vs a QoS-flow modification (a1)?

PYTHONPATH=src python -m qos.a2cmp --dataset lumos --folds 5 --delays 2 --alphas 0.5
PYTHONPATH=src python -m qos.a2cmp --dataset irish --folds 5 --delays 2 --alphas 0.5

Same trace-level k-fold protocol as qos.cv (XGBoost only -- do not import torch). Per fold, each proactive family has its
parameter (tau, or lambda for the mixed rule) chosen on VAL so its signalling cost matches REACTIVE-a1's cost, then
evaluated on the held-out traces. Compared (all at ~equal cost, paired bootstrap over traces vs reactive_a1):
  reactive_a1        act (a1) once thr < R                         (the baseline)
  reactive_a2        act (a2) once thr < R                         (a2's delay/lock makes this a poor reactive action)
  proactive_a1       a1 when p(breach within H1) > tau
  proactive_a2       a2 when p(breach within 30 s) > tau
  mixed_cost_aware   chooses none / a1 / a2 by  lam*p*B - c        (lambda matched)
Also writes the full cost-vs-deficit frontier (all tau / lambda values, pooled test) for a figure.
Writes results/a2cmp_<dataset>.csv (matched table) and results/a2cmp_frontier_<dataset>.csv.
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
from .policy import (DEFAULT_ACTIONS, benefit_seconds, bootstrap_ci, deciders, horizon_for_delay, per_segment,
                     summarize)
from .prep import build_table, compute_R

TAUS = np.round(np.arange(0.05, 0.96, 0.05), 2)
LAMS = [0.25, 0.5, 1, 2, 4, 8, 16, 32]
FAM = ["reactive_a1", "reactive_a2", "proactive_a1", "proactive_a2", "mixed_cost_aware"]


def closest(grid, costs, target):
    return grid[int(np.argmin(np.abs(np.array(costs) - target)))]


def run(dataset, cfg, folds, delays, alphas, seed):
    proc = Path(cfg["out_dir"]) / dataset
    series = pd.read_parquet(proc / "series.parquet")
    traces = sorted(series["trace_id"].unique())
    H_list = cfg["horizons"]
    base_actions = cfg.get("policy", {}).get("actions", DEFAULT_ACTIONS)
    rng = np.random.RandomState(seed)
    store = {(d, al, n): [] for d in delays for al in alphas for n in FAM + ["none"]}
    front = {(d, al): {} for d in delays for al in alphas}  # (family, param) -> list of per-segment frames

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
            acts = {"a1": {**base_actions["a1"], "d": d, "H": horizon_for_delay(d, H_list)},
                    "a2": {**base_actions["a2"], "d": d + 3}}
            B = {k: benefit_seconds(strain, R, v) for k, v in acts.items()}
            reactive, pf, cf = deciders(R, acts, B)
            a2H = acts["a2"]["H"]

            def react_a2(g):
                thr = g["thr"].to_numpy()
                return lambda t: "a2" if thr[t] < R else None

            def pro_a2(tau):
                def fct(g):
                    p = g[f"p_breach_{a2H}"].to_numpy()
                    return lambda t: "a2" if p[t] > tau else None
                return fct

            fams = {"proactive_a1": (TAUS, pf), "proactive_a2": (TAUS, pro_a2), "mixed_cost_aware": (LAMS, cf)}
            for al in alphas:
                rc = summarize(per_segment(Pval, R, al, reactive, acts), acts)["cost_per_hour"]
                chosen = {}
                for name, (grid, fac) in fams.items():
                    costs = [summarize(per_segment(Pval, R, al, fac(x), acts), acts)["cost_per_hour"] for x in grid]
                    chosen[name] = closest(grid, costs, rc)
                pols = {"none": lambda g: (lambda t: None), "reactive_a1": reactive, "reactive_a2": react_a2,
                        "proactive_a1": pf(chosen["proactive_a1"]), "proactive_a2": pro_a2(chosen["proactive_a2"]),
                        "mixed_cost_aware": cf(chosen["mixed_cost_aware"])}
                for n, fn in pols.items():
                    D = per_segment(Ptest, R, al, fn, acts)
                    D["deficit"] = D["deficit"] / R
                    store[(d, al, n)].append(D)
                for name, (grid, fac) in fams.items():  # frontier on test (descriptive only)
                    for x in grid:
                        D = per_segment(Ptest, R, al, fac(x), acts)
                        D["deficit"] = D["deficit"] / R
                        front[(d, al)].setdefault((name, x), []).append(D)
                front[(d, al)].setdefault(("none", 0), []).append(store[(d, al, "none")][-1])
        print(f"fold {f + 1}/{folds}: R={R:.2f}, train/val/test = {len(train_tr)}/{len(val_tr)}/{len(test_tr)}", flush=True)

    tabs, fr = [], []
    for d in delays:
        for al in alphas:
            per = {n: pd.concat(store[(d, al, n)]) for n in FAM + ["none"]}
            ci = bootstrap_ci(per, base_name="reactive_a1")
            ci["d1"], ci["alpha"], ci["dataset"], ci["n_traces"] = d, al, dataset, len(per["none"])
            tabs.append(ci)
            none = pd.concat(front[(d, al)][("none", 0)])
            dn, secs = none["deficit"].sum(), none["secs"].sum()
            for (name, x), parts in front[(d, al)].items():
                if name == "none":
                    continue
                D = pd.concat(parts)
                fr.append({"dataset": dataset, "d1": d, "alpha": al, "family": name, "param": x,
                           "red": 1 - D["deficit"].sum() / dn, "cost_per_hour": D["cost"].sum() / secs * 3600,
                           "n_a1": int(D["n_a1"].sum()), "n_a2": int(D["n_a2"].sum())})
    return pd.concat(tabs, ignore_index=True), pd.DataFrame(fr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--delays", default="2")
    ap.add_argument("--alphas", default="0.5")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results", default="results")
    ap.add_argument("--c2", type=float, default=None, help="override a2 signalling cost (default 3; a1 is 1)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.c2 is not None:  # cost ratio is an assumption -> allow a sweep (writes a separate file per value)
        acts = cfg.setdefault("policy", {}).setdefault("actions", {k: dict(v) for k, v in DEFAULT_ACTIONS.items()})
        acts["a2"] = {**acts["a2"], "c": a.c2}
    tab, fr = run(a.dataset, cfg, a.folds, [int(x) for x in a.delays.split(",")],
                  [float(x) for x in a.alphas.split(",")], a.seed)
    Path(a.results).mkdir(exist_ok=True)
    tag = "" if a.c2 is None else f"_c2_{a.c2:g}"
    tab.to_csv(Path(a.results) / f"a2cmp_{a.dataset}{tag}.csv", index=False)
    fr.to_csv(Path(a.results) / f"a2cmp_frontier_{a.dataset}{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["policy", "red_mean", "red_lo", "red_hi", "cost_mean", "dred_mean", "dred_lo", "dred_hi", "p_better"]
    for (d, al), g in tab.groupby(["d1", "alpha"]):
        print(f"\n{a.dataset}: {g.n_traces.iloc[0]} traces, a1 delay d={d}s (a2 delay {d + 3}s), alpha={al}; "
              f"all proactive rows cost-matched to reactive_a1 on VAL; diffs are paired vs reactive_a1")
        print(g[cols].round(3).to_string(index=False))
    print("\nsaved", Path(a.results) / f"a2cmp_{a.dataset}{tag}.csv", "and the frontier csv")


if __name__ == "__main__":
    main()
