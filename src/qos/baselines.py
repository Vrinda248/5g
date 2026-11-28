"""Baselines: persistence, moving average, AR(30) (Ridge), XGBoost (point, quantile, breach).

PYTHONPATH=src python -m qos.baselines --dataset lumos [--seeds 5]
Writes results/baselines_<dataset>.csv and results/preds_<dataset>_<model>.parquet (test split).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.linear_model import Ridge

from . import metrics as M

META = ["trace_id", "seg", "t", "split"]


def feature_cols(df, horizons):
    drop = set(META) | {"ok_now"}
    for H in horizons:
        drop |= {f"breach_{H}", f"y_thr_{H}"}
    return [c for c in df.columns if c not in drop]


def load(dataset, cfg):
    out = Path(cfg["out_dir"]) / dataset
    df = pd.read_parquet(out / "features.parquet")
    R = json.load(open(out / "meta.json"))["R_mbps"]
    return df, R


def _ar_lags(df):
    return [c for c in df.columns if c == "thr" or c.startswith("thr_lag")]


def score_breach_from_forecast(pred_thr, R):
    """Turn a throughput forecast into a breach score in (0,1]: high when forecast is far below R."""
    return 1.0 / (1.0 + np.exp((pred_thr - R) / max(0.25 * R, 1e-6)))


def run(dataset, cfg, seed=42, out_dir="results"):
    H_list = cfg["horizons"]
    df, R = load(dataset, cfg)
    feats = feature_cols(df, H_list)
    tr, va, te = (df[df.split == s] for s in ["train", "val", "test"])
    rows, preds = [], {}
    Path(out_dir).mkdir(exist_ok=True)

    def record(model, H, subset_name, sub, p_thr, score, tau, q=None):
        y = sub[f"y_thr_{H}"].to_numpy()
        r = {"dataset": dataset, "model": model, "H": H, "subset": subset_name, "seed": seed,
             "mae": M.mae(y, p_thr), "rmse": M.rmse(y, p_thr)}
        if q is not None:
            r.update(pinball_q10=M.pinball(y, q[0.1], 0.1), pinball_q50=M.pinball(y, q[0.5], 0.5),
                     pinball_q90=M.pinball(y, q[0.9], 0.9), cover_10_90=M.coverage(y, q[0.1], q[0.9]))
        r.update(M.breach_metrics(sub[f"breach_{H}"].to_numpy(), score, tau))
        rows.append(r)

    def evaluate(model, H, pt_va, sc_va, pt_te, sc_te, q_te=None):
        tau = M.best_f1_threshold(va[f"breach_{H}"].to_numpy(), sc_va)
        for name, mask in [("all", np.ones(len(te), bool)), ("onset", (te["ok_now"] == 1).to_numpy())]:
            sub = te[mask]
            qq = None if q_te is None else {k: v[mask] for k, v in q_te.items()}
            record(model, H, name, sub, pt_te[mask], sc_te[mask], tau, qq)
        P = preds.setdefault(model, te[META + ["thr", "ok_now"]].copy())
        P[f"pred_thr_{H}"] = pt_te
        P[f"p_breach_{H}"] = sc_te
        if q_te is not None:
            for k, v in q_te.items():
                P[f"q{int(k*100)}_{H}"] = v

    lag_cols = _ar_lags(df)
    for H in H_list:
        # ---- persistence & moving average (no training)
        for name, f in [("persistence", lambda d: d["thr"].to_numpy()),
                        ("moving_avg5", lambda d: d["thr_mean5"].to_numpy())]:
            pv, pt = f(va), f(te)
            evaluate(name, H, pv, score_breach_from_forecast(pv, R), pt, score_breach_from_forecast(pt, R))

        # ---- AR(30) via Ridge on throughput lags
        Xtr = tr[lag_cols].fillna(tr["thr"].median()).to_numpy()
        ar = Ridge(alpha=1.0).fit(Xtr, tr[f"y_thr_{H}"].to_numpy())
        pv = ar.predict(va[lag_cols].fillna(tr["thr"].median()).to_numpy())
        pt = ar.predict(te[lag_cols].fillna(tr["thr"].median()).to_numpy())
        evaluate("ar_ridge", H, pv, score_breach_from_forecast(pv, R), pt, score_breach_from_forecast(pt, R))

        # ---- XGBoost: point forecast, quantiles, breach classifier
        common = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                      colsample_bytree=0.8, random_state=seed, n_jobs=-1, tree_method="hist")
        reg = xgb.XGBRegressor(**common).fit(tr[feats], tr[f"y_thr_{H}"])
        qs = {}
        for tau in (0.1, 0.5, 0.9):
            m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=tau, **common)
            m.fit(tr[feats], tr[f"y_thr_{H}"])
            qs[tau] = m
        clf = xgb.XGBClassifier(**common).fit(tr[feats], tr[f"breach_{H}"].astype(int))
        pv, pt = reg.predict(va[feats]), reg.predict(te[feats])
        q_te = {k: np.sort(np.vstack([qs[t].predict(te[feats]) for t in (0.1, 0.5, 0.9)]), axis=0)[i]
                for i, k in enumerate((0.1, 0.5, 0.9))}  # sorted -> no quantile crossing
        evaluate("xgboost", H, pv, clf.predict_proba(va[feats])[:, 1], pt, clf.predict_proba(te[feats])[:, 1], q_te)

    for name, P in preds.items():
        P.to_parquet(Path(out_dir) / f"preds_{dataset}_{name}_s{seed}.parquet", index=False)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    res = pd.concat([run(a.dataset, cfg, seed=cfg["seed"] + i, out_dir=a.out) for i in range(a.seeds)])
    Path(a.out).mkdir(exist_ok=True)
    res.to_csv(Path(a.out) / f"baselines_{a.dataset}.csv", index=False)
    pd.set_option("display.width", 220)
    show = res[res.subset == "onset"].groupby(["model", "H"])[["mae", "auroc", "auprc", "f1"]].mean().round(3)
    print("\nONSET subset (currently OK, will it breach within H s?)\n", show)
    print("\nALL rows MAE / cover_10_90 (xgboost)\n",
          res[(res.subset == "all")].groupby(["model", "H"])[["mae", "rmse", "cover_10_90"]].mean().round(3))


if __name__ == "__main__":
    main()
