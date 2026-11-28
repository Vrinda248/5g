"""Summarise the open-source 5G core dataset (out.zip) into the action-model parameters d and c.

PYTHONPATH=src python -m qos.fivegc --out data/raw/out [--results results]

Reads
  out/*/exp_*/s*/metrics/{A*,B*,...}.csv        per-transaction pairs (dt in SECONDS)
  out/metrics/results_needed/*/scenario_metrics.csv   end-to-end delay per scenario (delay_p*_ms in ms)
Writes results/5gc_steps.csv      per (cn, step): n, median/p95 dt in ms, transactions per UE session
       results/5gc_scenarios.csv  per (cn, procedure, offered_rate): median of delay p50/p95/p99, success
and prints the numbers to paste into the policy config (see end of output).
NOTE: per-step dt are control-plane message-pair latencies; scenario delay_* is the end-to-end procedure delay
including retries/queueing. Neither covers QoS-flow *modification*; a1's d stays an assumption.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def read_steps(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(root.glob("*/exp_*/s*/metrics/*.csv")):
        m = re.match(r"([A-Z]\d+)_", f.name)
        if not m:
            continue
        try:
            d = pd.read_csv(f, usecols=lambda c: c in {"ue_key", "dt"})
        except Exception:
            continue
        if "dt" not in d.columns:
            continue
        d["dt"] = pd.to_numeric(d["dt"], errors="coerce")
        d = d.dropna(subset=["dt"])
        d = d[d["dt"] > 0]  # negative dt = clock skew between capture points (seen in oai5g)
        if d.empty:
            continue
        cn = f.relative_to(root).parts[0]
        n_ue = d["ue_key"].nunique() if "ue_key" in d.columns else np.nan
        rows.append({"cn": cn, "exp": f.relative_to(root).parts[1], "scen": f.relative_to(root).parts[2],
                     "step": f.stem, "stage": m.group(1), "n": len(d), "n_ue": n_ue,
                     "dt_ms_med": 1e3 * d["dt"].median(), "dt_ms_p95": 1e3 * d["dt"].quantile(0.95),
                     "tx_per_ue": len(d) / n_ue if n_ue else np.nan})
    return pd.DataFrame(rows)


def read_scenarios(root: Path) -> pd.DataFrame:
    fs = sorted(root.glob("metrics/results_needed/*/scenario_metrics.csv"))
    fs += sorted(root.glob("**/scenario_metrics.csv"))
    seen, parts = set(), []
    for f in fs:
        if f in seen:
            continue
        seen.add(f)
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        d["src"] = f.parent.name
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="path to the unzipped 'out' folder")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    root = Path(a.out)
    Path(a.results).mkdir(exist_ok=True)
    pd.set_option("display.width", 220)

    steps = read_steps(root)
    if steps.empty:
        print("no step CSVs found under", root / "*/exp_*/s*/metrics")
    else:
        agg = (steps.groupby(["cn", "step"])
               .agg(files=("n", "size"), n=("n", "sum"), dt_ms_med=("dt_ms_med", "median"),
                    dt_ms_p95=("dt_ms_p95", "median"), tx_per_ue=("tx_per_ue", "median")).reset_index())
        agg.to_csv(Path(a.results) / "5gc_steps.csv", index=False)
        print("\nPer-step message-pair latency (ms) and transactions per UE session\n", agg.round(3).to_string(index=False))
        bsum = (agg[agg.step.str.match(r"B\d")].groupby("cn")
                .agg(sum_med_ms=("dt_ms_med", "sum"), sum_p95_ms=("dt_ms_p95", "sum"), tx=("tx_per_ue", "sum")))
        print("\nPDU-establishment (B-steps) summed: median ms, p95 ms, transactions per session\n", bsum.round(2))

    sc = read_scenarios(root)
    if sc.empty:
        print("no scenario_metrics.csv found")
        return
    need = ["cn", "procedure", "offered_rate", "delay_p50_ms", "delay_p95_ms", "delay_p99_ms", "success_fraction"]
    miss = [c for c in need if c not in sc.columns]
    if miss:
        print("scenario_metrics.csv lacks columns:", miss, "\nhas:", list(sc.columns))
        return
    g = (sc.groupby(["cn"] + (["variant"] if "variant" in sc.columns else []) + ["procedure", "offered_rate"])
         .agg(n=("delay_p50_ms", "size"), p50_ms=("delay_p50_ms", "median"), p95_ms=("delay_p95_ms", "median"),
              p99_ms=("delay_p99_ms", "median"), success=("success_fraction", "median")).reset_index())
    g.to_csv(Path(a.results) / "5gc_scenarios.csv", index=False)
    print("\nEnd-to-end procedure delay by offered load (medians over scenarios)\n", g.round(3).to_string(index=False))
    base = g[(g.procedure == "pdu") & (g.get("variant", "baseline") == "baseline")] if "variant" in g.columns else g[g.procedure == "pdu"]
    print("\nPer core, PDU establishment (baseline variant): lowest-load p50, and the load where it degrades")
    for cn, h in base.groupby("cn"):
        h = h.sort_values("offered_rate")
        lo = h.iloc[0]
        bad = h[(h.success < 0.95) | (h.p50_ms > 5 * max(lo.p50_ms, 1))]
        knee = f"degrades at {bad.iloc[0].offered_rate:g} req/s (p50 {bad.iloc[0].p50_ms / 1e3:.1f}s, success {bad.iloc[0].success:.2f})" if len(bad) else "no degradation in range"
        print(f"  {cn:10s} low load ({lo.offered_rate:g} req/s): p50 {lo.p50_ms / 1e3:.2f}s, p95 {lo.p95_ms / 1e3:.2f}s | {knee}")


if __name__ == "__main__":
    main()