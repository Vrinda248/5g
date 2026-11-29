"""Torch-free helpers shared by qos.deep (PyTorch) and qos.xgbcal (XGBoost): data loading, calibration, metrics rows."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import metrics as M

META = ["trace_id", "seg", "t", "split"]
QS = (0.1, 0.5, 0.9)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def feature_cols(df, horizons):
    drop = set(META) | {"ok_now"}
    for H in horizons:
        drop |= {f"breach_{H}", f"y_thr_{H}"}
    return [c for c in df.columns if c not in drop]


def load_data(dataset, cfg):
    proc = Path(cfg["out_dir"]) / dataset
    H_list = cfg["horizons"]
    table = pd.read_parquet(proc / "features.parquet").reset_index(drop=True)
    series = pd.read_parquet(proc / "series.parquet")
    R = json.load(open(proc / "meta.json"))["R_mbps"]
    sp = table["split"].to_numpy()
    return {
        "table": table, "series": series, "R": R, "H_list": H_list,
        "train_traces": set(series.loc[series.split == "train", "trace_id"]),
        "Yb": table[[f"breach_{H}" for H in H_list]].to_numpy(np.float32),
        "Yr": (table[[f"y_thr_{H}" for H in H_list]].to_numpy(np.float32) / R).clip(0, 10),
        "itr": np.where(sp == "train")[0], "iva": np.where(sp == "val")[0], "ite": np.where(sp == "test")[0],
    }


def calibrate(pva, yva, pte, qva, yrva, qte):
    """Isotonic on val (per horizon) + CQR on val for the 10-90 interval. Returns calibrated p, lo, median, hi."""
    nH = pva.shape[1]
    pc = np.zeros_like(pte)
    lo, hi = qte[:, :, 0].copy(), qte[:, :, 2].copy()
    for h in range(nH):
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pva[:, h], yva[:, h])
        pc[:, h] = ir.predict(pte[:, h])
        s = np.maximum(qva[:, h, 0] - yrva[:, h], yrva[:, h] - qva[:, h, 2])
        n = len(s)
        qhat = np.quantile(s, min(1.0, 0.8 * (1 + 1 / n)))
        lo[:, h] -= qhat
        hi[:, h] += qhat
    return pc, lo, qte[:, :, 1], hi


def ece(y, p, bins=10):
    e, n = 0.0, len(y)
    b = np.minimum((p * bins).astype(int), bins - 1)
    for k in range(bins):
        m = b == k
        if m.any():
            e += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(e)


def evaluate(models, D, dataset, seed, out_dir):
    """models: {name: (pva, qva, pte, qte)} with p[N,nH], q[N,nH,3] in units of R. Writes preds files, returns rows."""
    table, R, H_list = D["table"], D["R"], D["H_list"]
    Yb, Yr, iva, ite = D["Yb"], D["Yr"], D["iva"], D["ite"]
    te = table.iloc[ite]
    onset = (te["ok_now"] == 1).to_numpy()
    rows = []
    for name, (pva, qva, pte, qte) in models.items():
        pc, lo, med, hi = calibrate(pva, Yb[iva], pte, qva, Yr[iva], qte)
        P = te[META + ["thr", "ok_now"]].copy()
        for h, H in enumerate(H_list):
            P[f"p_breach_{H}"] = pc[:, h]
            P[f"p_raw_{H}"] = pte[:, h]
            P[f"q10_{H}"], P[f"q50_{H}"], P[f"q90_{H}"] = lo[:, h] * R, med[:, h] * R, hi[:, h] * R
            yb, yr = Yb[ite, h], Yr[ite, h]
            ir_h = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pva[:, h], Yb[iva, h])
            tau = M.best_f1_threshold(Yb[iva, h], ir_h.predict(pva[:, h]))  # F1 threshold tuned on VAL
            for sub, mk in [("all", np.ones(len(te), bool)), ("onset", onset)]:
                for tag, pp in [("raw", pte[:, h]), ("cal", pc[:, h])]:
                    r = M.breach_metrics(yb[mk], pp[mk], tau if tag == "cal" else 0.5)
                    rows.append({"dataset": dataset, "model": name, "seed": seed, "H": H, "subset": sub, "probs": tag,
                                 "auroc": r["auroc"], "auprc": r["auprc"], "brier": r["brier"], "ece": ece(yb[mk], pp[mk]),
                                 "pos_rate": r["pos_rate"], "f1": r["f1"], "precision": r["precision"], "recall": r["recall"],
                                 "mae_q50": float(np.mean(np.abs(yr[mk] - np.sort(qte, -1)[mk, h, 1])) * R),
                                 "cover_raw": M.coverage(yr[mk], qte[mk, h, 0], qte[mk, h, 2]),
                                 "cover_cqr": M.coverage(yr[mk], lo[mk, h], hi[mk, h])})
        P.to_parquet(Path(out_dir) / f"preds_{dataset}_{name}_s{seed}.parquet", index=False)
    return pd.DataFrame(rows)


def tfn(fn, n=300, warm=30):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def report(res, tim):
    pd.set_option("display.width", 220)
    on = res[(res.subset == "onset") & (res.probs == "cal")].groupby(["model", "H"])[
        ["pos_rate", "auroc", "auprc", "precision", "recall", "f1", "brier", "ece"]].mean()
    on["auprc_lift"] = on["auprc"] / on["pos_rate"]
    print("\nPROACTIVE ACCURACY: onset breach (OK now -> breach within H s), calibrated, F1-tuned threshold from VAL\n", on.round(3))
    print("\nINFERENCE LATENCY (1 CPU thread; single = one sample, all heads; batch = per sample in 1024 batch)\n",
          tim.round(3).to_string(index=False))
    raw = res[(res.subset == "onset") & (res.probs == "raw")].groupby(["model", "H"])[["brier", "ece"]].mean()
    print("\nBefore calibration\n", raw.round(3))
    allr = res[(res.subset == "all") & (res.probs == "cal")].groupby(["model", "H"])[["mae_q50", "cover_raw", "cover_cqr"]].mean()
    print("\nThroughput median MAE (Mbps) and 10-90 coverage before/after conformal (target 0.80)\n", allr.round(3))
