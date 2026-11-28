"""Dataset loaders: map each raw schema onto one common per-second schema.

Common columns: trace_id, t (int seconds), thr (Mbps), rsrp, rsrq, sinr,
nr_rsrp, nr_rsrq, nr_sinr, speed, cell, mode, is_nr.
Loaders return (data, meta, skipped). `meta` is one row per trace.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NUM_COLS = ["thr", "rsrp", "rsrq", "sinr", "nr_rsrp", "nr_rsrq", "nr_sinr", "speed"]
CAT_COLS = ["cell", "mode", "is_nr"]
COMMON = ["trace_id", "t"] + NUM_COLS + CAT_COLS


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _col(raw: pd.DataFrame, name: str) -> pd.Series:
    """Numeric column, or all-NaN if the file lacks it."""
    return _num(raw[name]) if name in raw.columns else pd.Series(np.nan, index=raw.index)


def _aggregate_per_second(df: pd.DataFrame) -> pd.DataFrame:
    """Several rows can share one second: average numerics, keep last categorical."""
    agg = {c: "mean" for c in NUM_COLS}
    agg.update({"cell": "last", "mode": "last", "is_nr": "max"})
    return df.groupby(["trace_id", "t"], as_index=False, sort=True).agg(agg)


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["t", "thr"]).copy()
    df["t"] = df["t"].astype("int64")
    df["cell"] = df["cell"].astype(str).fillna("NA")
    df["mode"] = df["mode"].astype(str).fillna("NA")
    df["is_nr"] = df["is_nr"].fillna(0).astype(int)
    df = _aggregate_per_second(df)
    return df[COMMON]


def _meta(df: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("trace_id")
    m = pd.DataFrame({"n_sec": g.size(), "nr_frac": g["is_nr"].mean()}).reset_index()
    return m.merge(extra, on="trace_id", how="left")


def load_lumos(dcfg: dict):
    raw = pd.read_csv(dcfg["path"])
    sentinel = lambda c: _num(raw[c]).where(_num(raw[c]).abs() < 1e6)  # 2147483647 = invalid
    trace_id = (
        raw["mobility_mode"].astype(str) + "|" + raw["trajectory_direction"].astype(str)
        + "|" + raw["run_num"].astype(str)
    )
    df = pd.DataFrame({
        "trace_id": trace_id,
        "t": np.rint(_num(raw["seq_num"])),
        "thr": _num(raw["Throughput"]) * dcfg.get("thr_scale", 1.0),
        "rsrp": sentinel("lte_rsrp"),
        "rsrq": sentinel("lte_rsrq"),
        "sinr": sentinel("lte_rssnr"),
        "nr_rsrp": sentinel("nr_ssRsrp"),
        "nr_rsrq": sentinel("nr_ssRsrq"),
        "nr_sinr": sentinel("nr_ssSinr"),
        "speed": _num(raw["movingSpeed"]) * dcfg.get("speed_scale", 1.0),
        "cell": raw["tower_id"].astype(str),
        "mode": raw["nrStatus"].astype(str),
        "is_nr": (raw["nrStatus"].astype(str).str.upper() == "CONNECTED").astype(int),
    })
    df = _finish(df)
    extra = (
        pd.DataFrame({"trace_id": trace_id, "mobility": raw["mobility_mode"].astype(str), "app": "lumos"})
        .drop_duplicates("trace_id")
    )
    return df, _meta(df, extra), []


def load_irish(dcfg: dict):
    root = Path(dcfg["root"])
    files = sorted(root.glob(dcfg["glob"]))
    frames, extras, skipped = [], [], []
    for f in files:
        try:
            raw = pd.read_csv(f)
        except Exception:
            skipped.append(str(f))
            continue
        if not {"Timestamp", "DL_bitrate"} <= set(raw.columns):
            skipped.append(str(f))
            continue
        ts = pd.to_datetime(raw["Timestamp"], format="%Y.%m.%d_%H.%M.%S", errors="coerce")
        t = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
        rel = f.relative_to(root).as_posix()
        parts = [p for p in rel.split("/")]
        mobility = next((p for p in parts if p.lower() in {"driving", "static", "walking", "bus", "train", "car", "pedestrian"}), "unknown")
        app = parts[1] if len(parts) > 2 else "unknown"
        mode = raw["NetworkMode"].astype(str) if "NetworkMode" in raw else pd.Series("NA", index=raw.index)
        df = pd.DataFrame({
            "trace_id": rel,
            "t": t,
            "thr": _num(raw["DL_bitrate"]) * dcfg.get("thr_scale", 0.001),
            "rsrp": _col(raw, "RSRP"),
            "rsrq": _col(raw, "RSRQ"),
            "sinr": _col(raw, "SNR"),
            "nr_rsrp": _col(raw, "NRxRSRP"),
            "nr_rsrq": _col(raw, "NRxRSRQ"),
            "nr_sinr": np.nan,
            "speed": _col(raw, "Speed") * dcfg.get("speed_scale", 1.0),
            "cell": raw["CellID"].astype(str) if "CellID" in raw else "NA",
            "mode": mode,
            "is_nr": mode.str.contains(r"NR|5G", case=False, regex=True).astype(int),
        })
        frames.append(df)
        extras.append({"trace_id": rel, "mobility": mobility, "app": app})
    if not frames:
        raise FileNotFoundError(f"No usable Irish CSVs under {root} with glob {dcfg['glob']}")
    df = _finish(pd.concat(frames, ignore_index=True))
    meta = _meta(df, pd.DataFrame(extras))
    # keep only link-saturating traffic: app-limited traces (streaming, idle) make 'low throughput' meaningless
    apps = dcfg.get("apps")
    keep = set(meta["trace_id"])
    if apps:
        keep &= set(meta.loc[meta["app"].str.lower().isin([a.lower() for a in apps]), "trace_id"])
    amin = dcfg.get("min_active_fraction", 0.0)
    if amin > 0:
        act = df.groupby("trace_id")["thr"].apply(lambda x: (x > dcfg.get("active_thr_mbps", 1.0)).mean())
        keep &= set(act[act >= amin].index)
    df = df[df["trace_id"].isin(keep)].reset_index(drop=True)
    meta = meta[meta["trace_id"].isin(keep)].reset_index(drop=True)
    if df.empty:
        raise ValueError("Irish filters (apps/min_active_fraction) removed every trace")
    nr_min = dcfg.get("min_nr_fraction", 0.0)
    if nr_min > 0:
        keep = set(meta.loc[meta["nr_frac"] >= nr_min, "trace_id"])
        df = df[df["trace_id"].isin(keep)].reset_index(drop=True)
        meta = meta[meta["trace_id"].isin(keep)].reset_index(drop=True)
    return df, meta, skipped


LOADERS = {"lumos": load_lumos, "irish": load_irish}
