"""Zero-shot cross-dataset transfer:  train on SRC traces, test on every TGT trace.

PYTHONPATH=src python -m qos.xdomain --src lumos --tgt irish --delays 1,2,3,5
PYTHONPATH=src python -m qos.xdomain --src irish --tgt lumos --delays 1,2,3,5

Scale-free features: every throughput-derived feature is divided by the dataset's SLA threshold R, so the
model sees "how close am I to the SLA". R_src comes from SRC train traces; R_tgt is the target's SLA
threshold (a given operator parameter, P20 of ALL target traces here -- no model fitting on target data).
tau for the proactive policy is matched to reactive's cost on a SRC validation split, never on the target.
Variants: thr_only (throughput history + handover counts) and thr_sig (adds RSRP/RSRQ/SINR).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from . import metrics as M
from .baselines import META
from .policy import DEFAULT_ACTIONS, benefit_seconds, bootstrap_ci, deciders, horizon_for_delay, per_segment, summarize
from .prep import build_table, compute_R

THR_COLS = lambda df: [c for c in df.columns if c == "thr" or c.startswith(("thr_lag", "thr_mean", "thr_std", "thr_min", "thr_diff"))]
SIG_COLS = ["rsrp", "rsrq", "sinr", "rsrp_lag5", "sinr_lag5"]


def rel_features(df, R, variant):
    X = pd.DataFrame(index=df.index)
    for c in THR_COLS(df):
        X[c + "_rel"] = df[c] / R
    X["ho_now"], X["ho_cnt10"] = df["ho_now"], df["ho_cnt10"]
    if variant == "thr_sig":
        for c in SIG_COLS:
            X[c] = df[c]
    return X


def load_series(ds, cfg):
    return pd.read_parquet(Path(cfg["out_dir"]) / ds / "series.parquet")


def run(src, tgt, cfg, delays, variants=("thr_only", "thr_sig"), alpha=0.5, seed=42, verbose=True):
    H_list = cfg["horizons"]
    base = cfg.get("policy", {}).get("actions", DEFAULT_ACTIONS)
    S, T = load_series(src, cfg), load_series(tgt, cfg)
    rng = np.random.RandomState(seed)
    traces = sorted(S.trace_id.unique())
    val_tr = set(rng.choice(traces, size=max(2, int(0.2 * len(traces))), replace=False))
    S["split"] = np.where(S.trace_id.isin(val_tr), "val", "train")
    T["split"] = "test"
    R_src = compute_R(S[S.split == "train"], cfg["breach"]["percentile"])
    R_tgt = compute_R(T, cfg["breach"]["percentile"])
    tS, tT = build_table(S, R_src, cfg), build_table(T, R_tgt, cfg)
    tr, va = tS[tS.split == "train"], tS[tS.split == "val"]
    strain = S[S.split == "train"]
    out_pol, out_cls = [], []
    for var in variants:
        Xtr, Xva, Xte = rel_features(tr, R_src, var), rel_features(va, R_src, var), rel_features(tT, R_tgt, var)
        clfs = {H: xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, subsample=0.8,
                                     colsample_bytree=0.8, random_state=seed, n_jobs=-1, tree_method="hist")
                .fit(Xtr, tr[f"breach_{H}"].astype(int)) for H in H_list}

        def frame(tab, X):
            P = tab[["trace_id", "seg", "t", "thr", "ok_now"]].copy()
            for H in H_list:
                P[f"p_breach_{H}"] = clfs[H].predict_proba(X)[:, 1]
            return P
        Pva, Pte = frame(va, Xva), frame(tT, Xte)

        # classification quality on the unseen target (onset subset), vs persistence-style score
        for H in H_list:
            m = (tT["ok_now"] == 1).to_numpy()
            y, s = tT.loc[m, f"breach_{H}"].to_numpy(), Pte.loc[m, f"p_breach_{H}"].to_numpy()
            tau = M.best_f1_threshold(va.loc[va.ok_now == 1, f"breach_{H}"].to_numpy(),
                                      Pva.loc[va.ok_now == 1, f"p_breach_{H}"].to_numpy())
            r = M.breach_metrics(y, s, tau)
            r.update(src=src, tgt=tgt, variant=var, H=H)
            out_cls.append(r)

        for d in delays:
            acts = {"a1": {**base["a1"], "d": d, "H": horizon_for_delay(d, H_list)}, "a2": {**base["a2"], "d": d + 3}}
            Bs = {k: benefit_seconds(strain, R_src, v) for k, v in acts.items()}  # SRC train only
            reactive, pf, _ = deciders(R_tgt, acts, Bs)  # B unused by reactive/proactive
            _, pf_s, _ = deciders(R_src, acts, Bs)
            reactive_s = deciders(R_src, acts, Bs)[0]
            rc = summarize(per_segment(Pva, R_src, alpha, reactive_s, acts), acts)["cost_per_hour"]
            grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
            costs = [summarize(per_segment(Pva, R_src, alpha, pf_s(t), acts), acts)["cost_per_hour"] for t in grid]
            tau_m = float(grid[int(np.argmin(np.abs(np.array(costs) - rc)))])
            pols = {"none": lambda g: (lambda t: None), "reactive": reactive,
                    "proactive_src_tau": pf(tau_m), "proactive_t0.3": pf(0.3)}
            per = {k: per_segment(Pte, R_tgt, alpha, f, acts) for k, f in pols.items()}
            for D in per.values():
                D["deficit"] = D["deficit"] / R_tgt
            ci = bootstrap_ci(per)
            ci["variant"], ci["d1"], ci["tau_src"], ci["src"], ci["tgt"], ci["n_traces"] = var, d, tau_m, src, tgt, len(per["none"])
            out_pol.append(ci)
        if verbose:
            print(f"[{src}->{tgt}] variant {var} done (R_src={R_src:.2f}, R_tgt={R_tgt:.2f})", flush=True)
    return pd.concat(out_pol, ignore_index=True), pd.DataFrame(out_cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tgt", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--delays", default="1,2,3,5")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    pol, cls = run(a.src, a.tgt, cfg, [int(x) for x in a.delays.split(",")])
    Path(a.results).mkdir(exist_ok=True)
    pol.to_csv(Path(a.results) / f"xdomain_policy_{a.src}_to_{a.tgt}.csv", index=False)
    cls.to_csv(Path(a.results) / f"xdomain_cls_{a.src}_to_{a.tgt}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\nONSET breach prediction on unseen {a.tgt} ({a.src}-trained)")
    print(cls[["variant", "H", "pos_rate", "auroc", "auprc", "f1"]].round(3).to_string(index=False))
    print(f"\nPOLICY (alpha=0.5), paired vs reactive, {pol.n_traces.iloc[0]} {a.tgt} traces")
    show = pol[pol.policy.isin(["proactive_src_tau", "proactive_t0.3"])]
    print(show[["variant", "d1", "policy", "tau_src", "red_mean", "cost_mean", "dred_mean", "dred_lo", "dred_hi"]].round(3).to_string(index=False))
    print("reactive reference:", pol[pol.policy == "reactive"].groupby("d1")[["red_mean", "cost_mean"]].first().round(3).to_dict("index"))


if __name__ == "__main__":
    main()
