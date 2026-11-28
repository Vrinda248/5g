"""Build processed data:  PYTHONPATH=src python -m qos.build --dataset lumos|irish"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .loaders import LOADERS
from .prep import assign_split, build_table, compute_R, regularize_all


def build(dataset: str, cfg: dict, out_dir: str | Path | None = None, verbose: bool = True) -> dict:
    out = Path(out_dir or cfg["out_dir"]) / dataset
    out.mkdir(parents=True, exist_ok=True)

    raw, meta, skipped = LOADERS[dataset](cfg["datasets"][dataset])
    series = regularize_all(raw, cfg["max_gap_s"], cfg["min_segment_len"])
    if series.empty:
        raise RuntimeError("No segments left after regularisation; check max_gap_s / min_segment_len")

    split_map = assign_split(series["trace_id"].unique(), cfg["split"], cfg["seed"])
    series["split"] = series["trace_id"].map(split_map)
    R = compute_R(series[series["split"] == "train"], cfg["breach"]["percentile"])

    table = build_table(series, R, cfg)

    # ---- write
    series.to_parquet(out / "series.parquet", index=False)
    table.to_parquet(out / "features.parquet", index=False)
    meta = meta[meta["trace_id"].isin(split_map)].copy()
    meta["split"] = meta["trace_id"].map(split_map)
    meta.to_csv(out / "traces.csv", index=False)
    (out / "split.json").write_text(json.dumps(split_map, indent=1, sort_keys=True))

    rows = []
    for sp in ["train", "val", "test"]:
        tt = table[table["split"] == sp]
        ss = series[series["split"] == sp]
        row = {
            "split": sp,
            "traces": ss["trace_id"].nunique(),
            "segments": ss["seg"].nunique(),
            "series_rows": len(ss),
            "sample_rows": len(tt),
            "thr_p50": ss["thr"].median(),
            "thr_p99": ss["thr"].quantile(0.99),
            "ok_now_frac": tt["ok_now"].mean(),
        }
        for H in cfg["horizons"]:
            row[f"breach_{H}_rate"] = tt[f"breach_{H}"].mean()
            ok = tt[tt["ok_now"] == 1]
            row[f"onset_{H}_rate"] = ok[f"breach_{H}"].mean()
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    info = {
        "dataset": dataset, "R_mbps": R, "n_skipped_files": len(skipped),
        "n_traces": len(split_map), "config": cfg,
    }
    (out / "meta.json").write_text(json.dumps(info, indent=1, default=str))

    if verbose:
        pd.set_option("display.width", 200)
        print(f"\n== {dataset} ==  R = {R:.2f} Mbps (P{cfg['breach']['percentile']} of train throughput)")
        print(summary.round(3).to_string(index=False))
        print(f"thr p99 (train) = {summary.loc[0, 'thr_p99']:.1f} Mbps  <- sanity-check the unit scale")
        if skipped:
            print(f"skipped {len(skipped)} files without the expected columns")
        print(f"written to {out}")
    return {"R": R, "split": split_map, "summary": summary, "out": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(LOADERS))
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    build(a.dataset, cfg, a.out)


if __name__ == "__main__":
    main()
