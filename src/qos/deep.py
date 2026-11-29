"""Deep sequence models (TCN, LSTM) with multitask heads + calibration, on the SAME rows/splits as the baselines.

IMPORTANT: this module must NOT import xgboost (PyTorch and XGBoost clash over OpenMP on macOS -> hang/segfault).
The XGBoost counterpart is qos.xgbcal; run the two as separate commands.

PYTHONPATH=src python -m qos.deep --dataset lumos --seeds 3
PYTHONPATH=src python -m qos.deep --dataset irish --seeds 3 --epochs 25

Per horizon H in config: a breach-probability head (BCE) and 10/50/90% quantile heads for thr_{t+H}/R (pinball).
Calibration is fitted on VAL only: isotonic regression for breach probabilities, split-conformal (CQR) for the
10-90 interval. Writes results/deep_<dataset>.csv and results/preds_<dataset>_<model>_s<seed>.parquet (calibrated p_breach_H,
q10/q50/q90, columns compatible with qos.policy --model <model>), models: tcn, lstm.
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
import yaml

from .calib import QS, evaluate, load_data, log, report, tfn

L_WIN = 30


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


# ------------------------------------------------------------------ main
def run(dataset, cfg, seed, epochs, out_dir, kinds=("tcn", "lstm")):
    D = load_data(dataset, cfg)
    H_list, nH, R = D["H_list"], len(D["H_list"]), D["R"]
    log(f"seed {seed}: building windows")
    X = build_windows(D["series"], D["table"], R, D["train_traces"])
    log(f"windows {X.shape}")
    Yb, Yr, itr, iva, ite = D["Yb"], D["Yr"], D["itr"], D["iva"], D["ite"]
    models, nets, timing = {}, {}, []
    for kind in kinds:
        log(f"training {kind}")
        m = train_deep(kind, X[itr], Yr[itr], Yb[itr], X[iva], Yr[iva], Yb[iva], nH, epochs, seed)
        pva, qva = predict_deep(m, X[iva], nH)
        pte, qte = predict_deep(m, X[ite], nH)
        models[kind] = (pva, qva, pte, qte)
        nets[kind] = m
        log(f"{kind} done")
    rows = evaluate(models, D, dataset, seed, out_dir)

    prev = torch.get_num_threads()
    torch.set_num_threads(1)  # single-thread latency, Python wrappers included
    x1, xb = X[ite][:1], X[ite][:1024]
    for kind, m in nets.items():
        with torch.no_grad():
            med, p95 = tfn(lambda: m(torch.from_numpy(x1)))
            mb, _ = tfn(lambda: m(torch.from_numpy(xb)), n=30, warm=3)
        timing.append({"dataset": dataset, "model": kind, "heads": "all 4 horizons: breach + q10/50/90",
                       "single_ms_med": med, "single_ms_p95": p95, "batch_us_per_sample": mb * 1e3 / len(xb),
                       "params": sum(p.numel() for p in m.parameters())})
    torch.set_num_threads(prev)
    tim = pd.DataFrame(timing)
    tim.to_csv(Path(out_dir) / f"timing_{dataset}_deep.csv", index=False)
    return rows, tim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--results", default="results")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = yaml.safe_load(open(a.config))
    Path(a.results).mkdir(exist_ok=True)
    outs = [run(a.dataset, cfg, cfg["seed"] + i, a.epochs, a.results) for i in range(a.seeds)]
    res = pd.concat([o[0] for o in outs])
    res.to_csv(Path(a.results) / f"deep_{a.dataset}.csv", index=False)
    report(res, outs[0][1])


if __name__ == "__main__":
    main()
