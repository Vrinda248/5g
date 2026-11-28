"""Regularisation, splitting, features and labels. Everything here is causal unless named `label`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .loaders import CAT_COLS, NUM_COLS


# ---------------------------------------------------------------- regularise
def regularize_trace(g: pd.DataFrame, max_gap_s: int) -> pd.DataFrame:
    """1 Hz grid per trace. Gaps <= max_gap_s are interpolated; longer gaps split the trace.

    Values that were genuinely missing in an observed row (e.g. no NR signal) stay NaN;
    only seconds that were absent from the file are filled.
    """
    g = g.sort_values("t")
    t = g["t"].to_numpy(dtype="int64")
    seg_ids = np.cumsum(np.r_[False, (np.diff(t) - 1) > max_gap_s])
    out = []
    for sid in np.unique(seg_ids):
        s = g[seg_ids == sid]
        full = np.arange(s["t"].iloc[0], s["t"].iloc[-1] + 1)
        exists = pd.Series(full).isin(s["t"].to_numpy()).to_numpy()
        s = s.set_index("t").reindex(full)
        s.index.name = "t"
        orig_nan = s[NUM_COLS].isna() & exists[:, None]
        s[NUM_COLS] = s[NUM_COLS].interpolate(method="linear", limit=max_gap_s, limit_area="inside")
        s[NUM_COLS] = s[NUM_COLS].mask(orig_nan)
        s[CAT_COLS] = s[CAT_COLS].ffill()
        s["trace_id"] = g["trace_id"].iloc[0]
        s["seg_id"] = int(sid)
        out.append(s.reset_index())
    return pd.concat(out, ignore_index=True)


def regularize_all(df: pd.DataFrame, max_gap_s: int, min_segment_len: int) -> pd.DataFrame:
    parts = [regularize_trace(g, max_gap_s) for _, g in df.groupby("trace_id", sort=True)]
    s = pd.concat(parts, ignore_index=True)
    s["seg"] = s["trace_id"] + "#" + s["seg_id"].astype(str)
    s["is_nr"] = s["is_nr"].fillna(0).astype(int)
    keep = s.groupby("seg")["t"].transform("size") >= min_segment_len
    return s[keep].reset_index(drop=True)


# --------------------------------------------------------------------- split
def assign_split(trace_ids, fractions: dict, seed: int) -> dict:
    """Split TRACES (not rows) into train/val/test."""
    ids = np.array(sorted(set(trace_ids)))
    n = len(ids)
    if n < 3:
        raise ValueError(f"Need at least 3 traces to split, got {n}")
    perm = np.random.RandomState(seed).permutation(n)
    n_val = max(1, int(round(fractions["val"] * n)))
    n_test = max(1, int(round(fractions["test"] * n)))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError("Split fractions leave no training traces")
    labels = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * n_test)
    return {ids[perm[i]]: labels[i] for i in range(n)}


def compute_R(train_series: pd.DataFrame, percentile: float) -> float:
    """SLA throughput threshold R from TRAIN rows only."""
    return float(np.percentile(train_series["thr"].to_numpy(), percentile))


# ------------------------------------------------------------------ features
def make_features(s: pd.DataFrame, fcfg: dict) -> pd.DataFrame:
    """Causal features for one segment (row t uses only rows <= t)."""
    thr = s["thr"]
    F = pd.DataFrame(index=s.index)
    F["thr"] = thr
    for k in fcfg["thr_lags"]:
        F[f"thr_lag{k}"] = thr.shift(k)
    for w in fcfg["roll_windows"]:
        r = thr.rolling(w, min_periods=w)
        F[f"thr_mean{w}"] = r.mean()
        F[f"thr_std{w}"] = r.std()
        F[f"thr_min{w}"] = r.min()
    F["thr_diff1"] = thr - thr.shift(1)
    for c in ["rsrp", "rsrq", "sinr", "nr_rsrp", "nr_rsrq", "nr_sinr", "speed"]:
        F[c] = s[c]
    F["rsrp_lag5"] = s["rsrp"].shift(5)
    F["sinr_lag5"] = s["sinr"].shift(5)
    F["speed_mean5"] = s["speed"].rolling(5, min_periods=1).mean()
    ho = ((s["cell"] != s["cell"].shift()) | (s["mode"] != s["mode"].shift())).astype(int)
    ho.iloc[0] = 0
    F["ho_now"] = ho
    F["ho_cnt10"] = ho.rolling(10, min_periods=1).sum()
    F["is_nr"] = s["is_nr"].astype(float)
    return F


# -------------------------------------------------------------------- labels
def make_labels(thr: np.ndarray, R: float, horizons, min_dur: int) -> dict:
    """Future-looking targets (NaN where the future is not fully observed).

    low[t]      = thr[t] < R
    breach event starting at t = low for min_dur consecutive seconds from t
    breach_H[t] = a breach event starts somewhere in (t, t+H]
    y_thr_H[t]  = thr[t+H]
    ok_now[t]   = thr[t] >= R   (breach_H on rows with ok_now==1 is the 'onset' task)
    """
    thr = np.asarray(thr, dtype=float)
    n = len(thr)
    low = thr < R
    out = {"ok_now": (~low).astype(int)}
    have_events = n >= min_dur
    if have_events:
        cs = np.r_[0, np.cumsum(low.astype(int))]
        win = cs[min_dur:] - cs[: n - min_dur + 1]  # sum of low[t:t+min_dur]
        bs = (win == min_dur).astype(int)  # event starts at t, t in 0..n-min_dur
        C = np.r_[0, np.cumsum(bs)]  # C[k] = sum(bs[:k])
    for H in horizons:
        lab = np.full(n, np.nan)
        if have_events:
            tmax = n - min_dur - H
            if tmax >= 0:
                t = np.arange(tmax + 1)
                lab[: tmax + 1] = ((C[t + H + 1] - C[t + 1]) > 0).astype(float)
        y = np.full(n, np.nan)
        if n > H:
            y[: n - H] = thr[H:]
        out[f"breach_{H}"] = lab
        out[f"y_thr_{H}"] = y
    return out


def build_table(series: pd.DataFrame, R: float, cfg: dict) -> pd.DataFrame:
    """Model table: one row per usable (segment, t) with features and labels."""
    horizons = cfg["horizons"]
    hmax = max(horizons)
    min_hist = cfg["min_history"]
    min_dur = cfg["breach"]["min_duration_s"]
    parts = []
    for seg, s in series.groupby("seg", sort=False):
        s = s.sort_values("t").reset_index(drop=True)
        F = make_features(s, cfg["features"])
        L = make_labels(s["thr"].to_numpy(), R, horizons, min_dur)
        T = pd.concat([s[["trace_id", "seg", "t", "split"]], F, pd.DataFrame(L)], axis=1)
        valid = (np.arange(len(T)) >= min_hist) & T[f"breach_{hmax}"].notna().to_numpy()
        parts.append(T[valid])
    return pd.concat(parts, ignore_index=True)
