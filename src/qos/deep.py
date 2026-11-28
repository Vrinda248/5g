"""Deep sequence models (TCN, LSTM) with multitask heads + calibration, on the SAME rows/splits as the baselines.

PYTHONPATH=src python -m qos.deep --dataset lumos --seeds 3
PYTHONPATH=src python -m qos.deep --dataset irish --seeds 3 --epochs 25

Per horizon H in config: a breach-probability head (BCE) and 10/50/90% quantile heads for thr_{t+H}/R (pinball).
Calibration is fitted on VAL only: isotonic regression for breach probabilities, split-conformal (CQR) for the
10-90 interval. Also runs XGBoost through the same calibration for an apples-to-apples comparison.
Writes results/deep_<dataset>.csv and results/preds_<dataset>_<model>_s<seed>.parquet (calibrated p_breach_H,
q10/q50/q90, columns compatible with qos.policy --model <model>), models: tcn, lstm, xgbcal.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
import yaml
from sklearn.isotonic import IsotonicRegression

from . import metrics as M
from .baselines import META, feature_cols

L_WIN = 30
QS = (0.1, 0.5, 0.9)


# ------------------------------------------------------------------ data
def build_windows(series, table, R, train_traces):
    """Return X [N, L, C] aligned with table rows, using only causal history inside each segment."""
    s = series.sort_values(["seg", "t"]).reset_index(drop=True)
    tr = s[s.trace_id.isin(train_traces)]
    sig = ["rsrp", "rsrq", "sinr", "nr_rsrp", "speed"]
    mu, sd = tr[sig].mean(), tr[sig].std().replace(0, 1).fillna(1)
    ch = pd.DataFrame(index=s.index)
    ch["thr"] = (s["thr"] / R).clip(0, 10)
    ch["thr_log"] = np.log1p(ch["thr"])
    for c in sig:
        ch[c] = ((s[c] - mu[c]) / sd[c]).clip(-5, 5).fillna(0.0)
    ch["m_sinr"] = s["sinr"].isna().astype(float)
    ch["m_nr"] = s["nr_rsrp"].isna().astype(float)
    ho = ((s["cell"] != s.groupby("seg")["cell"].shift()) | (s["mode"] != s.groupby("seg")["mode"].shift())).astype(float)
    ho[s.groupby("seg").cumcount() == 0] = 0.0
    ch["ho"] = ho
    ch["is_nr"] = s["is_nr"].astype(float)
    arr = ch.to_numpy(dtype=np.float32)
    first = s.groupby("seg")["t"].transform("min").to_numpy()
    start = s.groupby("seg").cumcount().to_numpy()
    base_idx = pd.Series(np.arange(len(s)) - start, index=s["seg"] + "|" + s["t"].astype(str))  # row of segment start
    key = table["seg"] + "|" + table["t"].astype(str)
    gi = base_idx.index.get_indexer(key)
    assert (gi >= 0).all(), "table rows not found in series"
    pos = np.arange(len(s))[gi]  # global row index of the sample
    idx = pos[:, None] + np.arange(-L_WIN + 1, 1)[None, :]
    return arr[idx]


# ---------------------------------------------------------------- models
class TCN(nn.Module):
    def __init__(self, c_in, n_out, ch=32, dil=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(c_in, ch, 1)
        self.blocks = nn.ModuleList([nn.Conv1d(ch, ch, 3, dilation=d, padding=0) for d in dil])
        self.dil = dil
        self.head = nn.Sequential(nn.Linear(ch, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, x):  # x [B, L, C]
        h = self.inp(x.transpose(1, 2))
        for conv, d in zip(self.blocks, self.dil):
            z = nn.functional.pad(h, (2 * d, 0))  # causal left pad
            h = h + torch.relu(conv(z))
        return self.head(h[:, :, -1])


class LSTM(nn.Module):
    def __init__(self, c_in, n_out, hid=64):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


def pinball_t(pred, y, taus):
    d = y.unsqueeze(-1) - pred
    t = torch.tensor(taus, device=pred.device).view(1, 1, -1)
    return torch.maximum(t * d, (t - 1) * d).mean()


def train_deep(kind, Xtr, Ytr, Btr, Xva, Yva, Bva, nH, epochs, seed, bs=512, lr=2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = (TCN if kind == "tcn" else LSTM)(Xtr.shape[2], nH * (1 + len(QS)))
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()
    tX, tY, tB = map(torch.from_numpy, (Xtr, Ytr, Btr))
    vX, vY, vB = map(torch.from_numpy, (Xva, Yva, Bva))

    def loss_fn(out, y, b):
        logit, q = out[:, :nH], out[:, nH:].view(-1, nH, len(QS))
        return bce(logit, b) + 0.5 * pinball_t(q, y, QS)

    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(tX))
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            loss_fn(m(tX[j]), tY[j], tB[j]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = float(loss_fn(m(vX), vY, vB))
        log(f"  {kind} epoch {ep + 1}/{epochs} val loss {v:.4f}")
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    m.load_state_dict(best_state)
    m.eval()
    return m


def predict_deep(m, X, nH):
    with torch.no_grad():
        out = torch.cat([m(torch.from_numpy(X[i:i + 4096])) for i in range(0, len(X), 4096)]).numpy()
    p = 1 / (1 + np.exp(-out[:, :nH]))
    q = np.sort(out[:, nH:].reshape(-1, nH, len(QS)), axis=-1)  # no quantile crossing
    return p, q


# ------------------------------------------------------------ calibration
def calibrate(pva, yva, pte, qva, yrva, qte):
    """Isotonic on val (per horizon) + CQR on val for the 10-90 interval. Returns calibrated p, q10, q50, q90."""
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


# ------------------------------------------------------------------ main
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(dataset, cfg, seed, epochs, out_dir, kinds=("tcn", "lstm"), use_xgb=True):
    proc = Path(cfg["out_dir"]) / dataset
    H_list = cfg["horizons"]
    nH = len(H_list)
    table = pd.read_parquet(proc / "features.parquet").reset_index(drop=True)
    series = pd.read_parquet(proc / "series.parquet")
    R = json.load(open(proc / "meta.json"))["R_mbps"]
    train_traces = set(series.loc[series.split == "train", "trace_id"])
    log(f"seed {seed}: building windows")
    X = build_windows(series, table, R, train_traces)
    log(f"windows {X.shape}")
    Yb = table[[f"breach_{H}" for H in H_list]].to_numpy(np.float32)
    Yr = (table[[f"y_thr_{H}" for H in H_list]].to_numpy(np.float32) / R).clip(0, 10)
    sp = table["split"].to_numpy()
    itr, iva, ite = (np.where(sp == s)[0] for s in ["train", "val", "test"])
    rows, models, nets, timing = [], {}, {}, []

    for kind in kinds:
        log(f"training {kind}")
        m = train_deep(kind, X[itr], Yr[itr], Yb[itr], X[iva], Yr[iva], Yb[iva], nH, epochs, seed)
        pva, qva = predict_deep(m, X[iva], nH)
        pte, qte = predict_deep(m, X[ite], nH)
        models[kind] = (pva, qva, pte, qte)
        nets[kind] = m
        log(f"{kind} done")

    # XGBoost through the same calibration
    log("training xgboost heads (16 models)")
    feats = feature_cols(table, H_list)
    cm = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
              random_state=seed, n_jobs=-1, tree_method="hist")
    xgb_models = []
    pva_x, pte_x = np.zeros((len(iva), nH)), np.zeros((len(ite), nH))
    qva_x, qte_x = np.zeros((len(iva), nH, 3)), np.zeros((len(ite), nH, 3))
    for h, H in enumerate(H_list):
        c = xgb.XGBClassifier(**cm).fit(table.iloc[itr][feats], Yb[itr, h].astype(int))
        xgb_models.append(c)
        pva_x[:, h], pte_x[:, h] = c.predict_proba(table.iloc[iva][feats])[:, 1], c.predict_proba(table.iloc[ite][feats])[:, 1]
        for k, tau in enumerate(QS):
            r = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=tau, **cm)
            r.fit(table.iloc[itr][feats], Yr[itr, h])
            log(f"  xgb H={H} q={tau} done") if k == 2 else None
            xgb_models.append(r)
            qva_x[:, h, k], qte_x[:, h, k] = r.predict(table.iloc[iva][feats]), r.predict(table.iloc[ite][feats])
    models["xgbcal"] = (pva_x, np.sort(qva_x, -1), pte_x, np.sort(qte_x, -1))

    te = table.iloc[ite]
    onset = (te["ok_now"] == 1).to_numpy()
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

    # ---- inference latency (single CPU thread, Python wrappers included) -> results/timing_<dataset>.csv
    def tfn(fn, n=300, warm=30):
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts)), float(np.percentile(ts, 95))

    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    x1, xb = X[ite][:1], X[ite][:1024]
    for kind, m in nets.items():
        with torch.no_grad():
            med, p95 = tfn(lambda: m(torch.from_numpy(x1)))
            mb, _ = tfn(lambda: m(torch.from_numpy(xb)), n=30, warm=3)
        timing.append({"dataset": dataset, "model": kind, "heads": "all 4 horizons: breach + q10/50/90",
                       "single_ms_med": med, "single_ms_p95": p95, "batch_us_per_sample": mb * 1e3 / len(xb),
                       "params": sum(p.numel() for p in m.parameters())})
    for mm in xgb_models:
        mm.set_params(n_jobs=1)
    f1r, fb = table.iloc[ite][feats].to_numpy(np.float32)[:1], table.iloc[ite][feats].to_numpy(np.float32)[:1024]
    def xgb_all(a):
        return [(mm.predict_proba(a) if hasattr(mm, "predict_proba") else mm.predict(a)) for mm in xgb_models]
    med, p95 = tfn(lambda: xgb_all(f1r), n=100, warm=5)
    mb, _ = tfn(lambda: xgb_all(fb), n=10, warm=1)
    timing.append({"dataset": dataset, "model": "xgbcal", "heads": "all 4 horizons: breach + q10/50/90",
                   "single_ms_med": med, "single_ms_p95": p95, "batch_us_per_sample": mb * 1e3 / len(fb),
                   "params": len(xgb_models)})
    torch.set_num_threads(prev)
    pd.DataFrame(timing).to_csv(Path(out_dir) / f"timing_{dataset}.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(timing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--results", default="results")
    ap.add_argument("--threads", type=int, default=4, help="torch threads (keep small; avoids OpenMP clashes with xgboost on macOS)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = yaml.safe_load(open(a.config))
    Path(a.results).mkdir(exist_ok=True)
    outs = [run(a.dataset, cfg, cfg["seed"] + i, a.epochs, a.results) for i in range(a.seeds)]
    res = pd.concat([o[0] for o in outs])
    tim = outs[0][1]
    res.to_csv(Path(a.results) / f"deep_{a.dataset}.csv", index=False)
    pd.set_option("display.width", 220)
    on = res[(res.subset == "onset") & (res.probs == "cal")].groupby(["model", "H"])[
        ["pos_rate", "auroc", "auprc", "precision", "recall", "f1", "brier", "ece"]].mean()
    on["auprc_lift"] = on["auprc"] / on["pos_rate"]
    print("\nPROACTIVE ACCURACY: onset breach (OK now -> breach within H s), calibrated, F1-tuned threshold from VAL\n",
          on.round(3))
    print("\nINFERENCE LATENCY (1 CPU thread; single = one sample, all heads; batch = per sample in 1024 batch)\n",
          tim.round(3).to_string(index=False))
    raw = res[(res.subset == "onset") & (res.probs == "raw")].groupby(["model", "H"])[["brier", "ece"]].mean()
    print("\nBefore calibration\n", raw.round(3))
    allr = res[(res.subset == "all") & (res.probs == "cal")].groupby(["model", "H"])[["mae_q50", "cover_raw", "cover_cqr"]].mean()
    print("\nThroughput median MAE (Mbps) and 10-90 coverage before/after conformal (target 0.80)\n", allr.round(3))


if __name__ == "__main__":
    main()