from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from qos.build import build
from qos.loaders import load_irish, load_lumos
from qos.prep import compute_R, make_features, make_labels, regularize_trace


# ------------------------------------------------------------------ loaders
def test_lumos_sentinel_becomes_nan(cfg):
    df, meta, _ = load_lumos(cfg["datasets"]["lumos"])
    assert df["sinr"].max() < 1e6
    assert df["sinr"].isna().any()
    assert set(["trace_id", "t", "thr", "is_nr"]) <= set(df.columns)
    assert meta["trace_id"].nunique() == 12


def test_irish_units_duplicates_and_skips(cfg):
    df, meta, skipped = load_irish(cfg["datasets"]["irish"])
    assert any("notes.csv" in s for s in skipped)           # non-trace file skipped
    assert df.groupby(["trace_id", "t"]).size().max() == 1  # one row per second
    assert 50 < df["thr"].median() < 300                    # kbps -> Mbps
    assert df["sinr"].isna().any()                          # '-' -> NaN
    assert set(meta["mobility"]) == {"Driving", "Static"}


# ---------------------------------------------------------------- gap logic
def _toy(t_list):
    n = len(t_list)
    return pd.DataFrame({
        "trace_id": "x", "t": t_list, "thr": np.arange(n, dtype=float),
        "rsrp": -90.0, "rsrq": -10.0, "sinr": np.nan, "nr_rsrp": np.nan, "nr_rsrq": np.nan,
        "nr_sinr": np.nan, "speed": 1.0, "cell": "a", "mode": "m", "is_nr": 0,
    })


def test_short_gap_interpolated_long_gap_splits():
    t = list(range(0, 10)) + list(range(12, 20)) + list(range(30, 40))  # gap of 2 s, then gap of 10 s
    out = regularize_trace(_toy(t), max_gap_s=3)
    assert out["seg_id"].nunique() == 2
    first = out[out["seg_id"] == 0]
    assert len(first) == 20 and first["thr"].notna().all()   # 0..19 continuous, gap filled
    assert first["sinr"].isna().all()                        # genuinely-missing stays NaN


# ------------------------------------------------------------------- labels
def _brute(thr, R, H, md):
    n = len(thr)
    low = thr < R
    ev = [all(low[s:s + md]) if s + md <= n else None for s in range(n)]
    lab = np.full(n, np.nan)
    for t in range(n):
        if t + H > n - md:
            continue
        lab[t] = float(any(ev[s] for s in range(t + 1, t + H + 1)))
    return lab


@pytest.mark.parametrize("md", [1, 2, 3])
def test_labels_match_bruteforce(md):
    rng = np.random.RandomState(3)
    thr = rng.rand(120) * 100
    R = 30.0
    L = make_labels(thr, R, [1, 5, 10, 30], md)
    for H in [1, 5, 10, 30]:
        np.testing.assert_array_equal(L[f"breach_{H}"], _brute(thr, R, H, md))
        exp = np.full(120, np.nan)
        exp[: 120 - H] = thr[H:]
        np.testing.assert_array_equal(L[f"y_thr_{H}"], exp)


def test_label_handworked():
    thr = np.array([50, 50, 10, 10, 50, 50, 50, 50.0])  # breach event (md=2) starts at t=2
    L = make_labels(thr, R=30.0, horizons=[1, 2], min_dur=2)
    assert L["breach_2"][0] == 1 and L["breach_2"][1] == 1  # event at 2 lies in (0,2] and (1,3]
    assert L["breach_1"][0] == 0                            # event at 2 not in (0,1]
    assert L["breach_1"][1] == 1


# ----------------------------------------------------------------- causality
def test_features_are_causal():
    rng = np.random.RandomState(0)
    n = 100
    s = _toy(list(range(n)))
    s["thr"] = rng.rand(n) * 100
    s["rsrp"] = rng.randn(n) - 90
    s["speed"] = rng.rand(n)
    s["cell"] = np.where(np.arange(n) < 50, "a", "b")
    fcfg = {"thr_lags": [1, 2, 3, 5, 10, 15, 20, 30], "roll_windows": [5, 10, 30]}
    t0 = 60
    base = make_features(s, fcfg)
    s2 = s.copy()
    for c in ["thr", "rsrp", "speed"]:
        s2.loc[s2.index > t0, c] = 1e6
    s2.loc[s2.index > t0, "cell"] = "zzz"
    pert = make_features(s2, fcfg)
    pd.testing.assert_frame_equal(base.iloc[: t0 + 1], pert.iloc[: t0 + 1])


# --------------------------------------------------------------- end to end
@pytest.mark.parametrize("dataset", ["lumos", "irish"])
def test_build_split_and_alignment(cfg, dataset):
    res = build(dataset, cfg, verbose=False)
    out = res["out"]
    feats = pd.read_parquet(out / "features.parquet")
    series = pd.read_parquet(out / "series.parquet")
    # no trace in two splits
    per_trace = feats.groupby("trace_id")["split"].nunique()
    assert per_trace.max() == 1
    assert set(feats["split"]) == {"train", "val", "test"}
    # R computed from train rows only
    R = json.load(open(out / "meta.json"))["R_mbps"]
    assert R == pytest.approx(compute_R(series[series["split"] == "train"], cfg["breach"]["percentile"]))
    # alignment: y_thr_H equals the series value H seconds later
    H = 5
    chk = feats.sample(200, random_state=0)
    lut = series.set_index(["seg", "t"])["thr"]
    got = [lut[(r.seg, r.t + H)] for r in chk.itertuples()]
    np.testing.assert_allclose(chk[f"y_thr_{H}"].to_numpy(), got)
    # no NaN labels, enough history
    assert feats[[f"breach_{h}" for h in cfg["horizons"]]].notna().all().all()
    assert (feats["thr_lag30"].notna()).all()


def test_R_and_split_unchanged_when_test_data_changes(cfg, tmp_path):
    r1 = build("lumos", cfg, out_dir=tmp_path / "a", verbose=False)
    test_trace = next(k for k, v in sorted(r1["split"].items()) if v == "test")
    mode, direction, run = test_trace.split("|")
    df = pd.read_csv(cfg["datasets"]["lumos"]["path"])
    m = (df["run_num"] == int(run)) & (df["mobility_mode"] == mode)
    df.loc[m, "Throughput"] = df.loc[m, "Throughput"] * 10 + 5000
    df.to_csv(cfg["datasets"]["lumos"]["path"], index=False)
    r2 = build("lumos", cfg, out_dir=tmp_path / "b", verbose=False)
    assert r2["R"] == pytest.approx(r1["R"])   # test data cannot influence the SLA threshold
    assert r2["split"] == r1["split"]


def test_irish_app_and_activity_filter(cfg):
    d = cfg["datasets"]["irish"]
    root = Path(d["root"]) / "5G-production-dataset"
    # turn the Amazon_Prime files into mostly-idle traces
    for f in (root / "Amazon_Prime").rglob("*.csv"):
        x = pd.read_csv(f); x["DL_bitrate"] = 0.0; x.to_csv(f, index=False)
    d["apps"] = ["Amazon_Prime"]; d["min_active_fraction"] = 0.0
    df, meta, _ = load_irish(d)
    assert set(meta["app"]) == {"Amazon_Prime"}
    d["min_active_fraction"] = 0.5   # idle traces are removed by the activity rule
    with pytest.raises(ValueError):
        load_irish(d)
