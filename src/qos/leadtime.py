"""Detection timing: how early does each approach act relative to each breach onset?

PYTHONPATH=src python -m qos.leadtime --dataset lumos --model xgboost --delay 2 --tau 0.5

A breach event = start s of a run of >= min_duration low seconds, with thr[s-1] >= R (an 'onset').
Reactive : sees the breach at s (1 Hz sampling), triggers at s, action effective at s + d.
Proactive: first second t in [s-H, s-1] with p_breach_H > tau triggers; effective at t + d.
Reported per policy (over test traces):
  caught_%        events with an alarm in the window (reactive: 100% by construction)
  lead_s          s - t  (median / p10 / p90), positive = alarm BEFORE the breach (reactive: 0)
  preemptive_%    action effective at or before onset (t + d <= s)
  useful_%        action effective before the breach ends (t + d < s + len), i.e. it can still help
  false_alarm_%   alarms (rising edges, ok_now state) with no breach onset within H seconds
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .policy import horizon_for_delay


def events_in_segment(thr, R, min_dur):
    low = thr < R
    n = len(thr)
    ev = []
    i = 1
    while i < n:
        if low[i] and not low[i - 1]:
            j = i
            while j < n and low[j]:
                j += 1
            if j - i >= min_dur:
                ev.append((i, j - i))
            i = j
        else:
            i += 1
    return ev


def analyse(P, R, H, tau, d, min_dur, T=10):
    lead, caught, pre, useful_p, useful_r, nev = [], 0, 0, 0, 0, 0
    cov_p = cov_r = cov_h = tot_len = 0.0
    fa = n_alarm = 0
    for _, g in P.groupby("seg", sort=False):
        g = g.sort_values("t")
        thr, p = g["thr"].to_numpy(), g[f"p_breach_{H}"].to_numpy()
        ev = events_in_segment(thr, R, min_dur)
        onsets = np.array([s for s, _ in ev], dtype=int)
        for s, ln in ev:
            nev += 1
            tot_len += ln
            r_cov = max(0, min(s + d + T, s + ln) - (s + d))  # reactive: acts at s, effective [s+d, s+d+T)
            cov_r += r_cov
            if ln > d:
                useful_r += 1
            lo = max(0, s - H)
            hit = np.where(p[lo:s] > tau)[0]
            if len(hit):
                t = lo + hit[0]
                caught += 1
                lead.append(s - t)
                pre += (t + d <= s)
                useful_p += (t + d < s + ln)
                p_cov = max(0, min(t + d + T, s + ln) - max(t + d, s))
                cov_p += p_cov
                cov_h += max(p_cov, r_cov)
            else:
                cov_h += r_cov  # hybrid: no alarm -> reactive trigger at s
        # false alarms: rising edges of the alarm while currently OK, with no onset within H seconds
        alarm = (p > tau) & (thr >= R)
        edges = np.where(alarm & ~np.r_[False, alarm[:-1]])[0]
        for t in edges:
            n_alarm += 1
            if not ((onsets > t) & (onsets <= t + H)).any():
                fa += 1
    lead = np.array(lead) if lead else np.array([np.nan])
    r = {"events": nev, "caught_%": 100 * caught / max(nev, 1),
         "lead_med_s": float(np.median(lead)), "lead_p10_s": float(np.percentile(lead, 10)),
         "lead_p90_s": float(np.percentile(lead, 90)),
         "preemptive_%": 100 * pre / max(nev, 1), "useful_%": 100 * useful_p / max(nev, 1),
         "breach_sec_covered_%": 100 * cov_p / max(tot_len, 1), "hybrid_covered_%": 100 * cov_h / max(tot_len, 1),
         "false_alarm_%": 100 * fa / max(n_alarm, 1), "alarms": n_alarm}
    rr = {"events": nev, "caught_%": 100.0, "lead_med_s": 0.0, "lead_p10_s": 0.0, "lead_p90_s": 0.0,
          "preemptive_%": 0.0 if d > 0 else 100.0, "useful_%": 100 * useful_r / max(nev, 1),
          "breach_sec_covered_%": 100 * cov_r / max(tot_len, 1), "hybrid_covered_%": 100 * cov_r / max(tot_len, 1),
          "false_alarm_%": 0.0, "alarms": nev}
    return rr, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delay", type=int, default=2)
    ap.add_argument("--taus", default="0.2,0.3,0.5")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    R = json.load(open(Path(cfg["out_dir"]) / a.dataset / "meta.json"))["R_mbps"]
    P = pd.read_parquet(Path(a.results) / f"preds_{a.dataset}_{a.model}_s{a.seed}.parquet")
    H = horizon_for_delay(a.delay, cfg["horizons"])
    rows = []
    for tau in [float(x) for x in a.taus.split(",")]:
        T = cfg.get('policy', {}).get('actions', {}).get('a1', {}).get('T', 10)
        rr, rp = analyse(P, R, H, tau, a.delay, cfg["breach"]["min_duration_s"], T)
        if not rows:
            rows.append({"policy": "reactive", "tau": np.nan, **rr})
        rows.append({"policy": f"proactive H={H}s", "tau": tau, **rp})
    out = pd.DataFrame(rows)
    out.insert(0, "dataset", a.dataset)
    out.to_csv(Path(a.results) / f"leadtime_{a.dataset}_{a.model}_d{a.delay}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{a.dataset} / {a.model}: d = {a.delay} s, prediction horizon H = {H} s, R = {R:.2f} Mbps, 1 Hz sampling")
    print(out.drop(columns="dataset").round(1).to_string(index=False))


if __name__ == "__main__":
    main()