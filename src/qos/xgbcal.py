"""XGBoost heads (breach + q10/50/90 per horizon) with the same calibration/metrics as qos.deep, in ITS OWN process.

PYTHONPATH=src python -m qos.xgbcal --dataset lumos --seeds 3
Never import torch here (OpenMP clash on macOS). Writes results/xgbcal_<dataset>.csv, timing_<dataset>_xgb.csv and
results/preds_<dataset>_xgbcal_s<seed>.parquet (usable with qos.policy --model xgbcal).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from .calib import QS, evaluate, feature_cols, load_data, log, report, tfn


def run(dataset, cfg, seed, out_dir):
    D = load_data(dataset, cfg)
    table, H_list = D["table"], D["H_list"]
    nH = len(H_list)
    Yb, Yr, itr, iva, ite = D["Yb"], D["Yr"], D["itr"], D["iva"], D["ite"]
    feats = feature_cols(table, H_list)
    Xtr, Xva, Xte = (table.iloc[i][feats].to_numpy(np.float32) for i in (itr, iva, ite))
    cm = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
              random_state=seed, n_jobs=-1, tree_method="hist")
    pva, pte = np.zeros((len(iva), nH)), np.zeros((len(ite), nH))
    qva, qte = np.zeros((len(iva), nH, 3)), np.zeros((len(ite), nH, 3))
    allm = []
    for h, H in enumerate(H_list):
        c = xgb.XGBClassifier(**cm).fit(Xtr, Yb[itr, h].astype(int))
        allm.append(c)
        pva[:, h], pte[:, h] = c.predict_proba(Xva)[:, 1], c.predict_proba(Xte)[:, 1]
        for k, tau in enumerate(QS):
            r = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=tau, **cm).fit(Xtr, Yr[itr, h])
            allm.append(r)
            qva[:, h, k], qte[:, h, k] = r.predict(Xva), r.predict(Xte)
        log(f"seed {seed}: horizon {H}s done")
    rows = evaluate({"xgbcal": (pva, np.sort(qva, -1), pte, np.sort(qte, -1))}, D, dataset, seed, out_dir)

    for m in allm:
        m.set_params(n_jobs=1)
    x1, xb = Xte[:1], Xte[:1024]
    run_all = lambda a: [(m.predict_proba(a) if hasattr(m, "predict_proba") else m.predict(a)) for m in allm]
    med, p95 = tfn(lambda: run_all(x1), n=100, warm=5)
    mb, _ = tfn(lambda: run_all(xb), n=10, warm=1)
    tim = pd.DataFrame([{"dataset": dataset, "model": "xgbcal", "heads": "all 4 horizons: breach + q10/50/90",
                         "single_ms_med": med, "single_ms_p95": p95, "batch_us_per_sample": mb * 1e3 / len(xb),
                         "params": len(allm)}])
    tim.to_csv(Path(out_dir) / f"timing_{dataset}_xgb.csv", index=False)
    return rows, tim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    Path(a.results).mkdir(exist_ok=True)
    outs = [run(a.dataset, cfg, cfg["seed"] + i, a.results) for i in range(a.seeds)]
    res = pd.concat([o[0] for o in outs])
    res.to_csv(Path(a.results) / f"xgbcal_{a.dataset}.csv", index=False)
    report(res, outs[0][1])


if __name__ == "__main__":
    main()
