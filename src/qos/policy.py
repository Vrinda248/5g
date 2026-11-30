"""Trace-driven closed-loop policy simulator.

PYTHONPATH=src python -m qos.policy --dataset lumos --model xgboost --seed 42

Replays TEST segments. At each second a policy may trigger a PDU-session action (QoS-flow modification
'a1' or dedicated-flow pre-establishment 'a2'). An action decided at t takes effect at t+d for T seconds,
during which throughput is lifted:   thr_eff = thr + alpha * max(0, R - thr).
NOTE: for alpha<1 the lifted value stays <R, so 'seconds below R' only falls at alpha=1; the headline metric
is therefore the throughput DEFICIT mean(max(0,R-thr_eff)) and its reduction vs no action.
No new action while one is pending/active (lock). Costs are in abstract signalling units (set in config
`policy.actions`; replace d,c with Open5GS/free5GC measurements when available -- they are ASSUMPTIONS now).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .prep import make_labels

DEFAULT_ACTIONS = {
    "a1": {"d": 2, "T": 10, "c": 1.0, "H": 5},    # QoS flow modification (H = horizon_for_delay(2) = 5)
    "a2": {"d": 5, "T": 30, "c": 3.0, "H": 30},   # dedicated flow pre-establishment
}


def mean_breach_len(series_train: pd.DataFrame, R: float) -> float:
    """Mean length (s) of consecutive thr<R runs in TRAIN segments."""
    lens = []
    for _, s in series_train.groupby("seg"):
        low = (s.sort_values("t")["thr"].to_numpy() < R).astype(int)
        d = np.diff(np.r_[0, low, 0])
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        lens.extend((ends - starts).tolist())
    return float(np.mean(lens)) if lens else 1.0


def simulate_segment(thr, R, alpha, decide, actions):
    """thr: np array. decide(t) -> None | 'a1' | 'a2'. Returns (eff_thr, cost, n_actions, wasted, per_action_counts)."""
    n = len(thr)
    eff = thr.copy()
    lock_until = -1
    cost, n_act, wasted = 0.0, 0, 0
    counts = {k: 0 for k in actions}
    for t in range(n):
        if t <= lock_until:
            continue
        a = decide(t)
        if a is None:
            continue
        d, T, c = actions[a]["d"], actions[a]["T"], actions[a]["c"]
        s, e = t + d, min(t + d + T, n)
        if s >= n:
            continue
        window = thr[s:e]
        eff[s:e] = window + alpha * np.maximum(0.0, R - window)
        if not (window < R).any():
            wasted += 1
        cost += c
        n_act += 1
        counts[a] += 1
        lock_until = t + d + T - 1
    return eff, cost, n_act, wasted, counts


def per_segment(P, R, alpha, make_decider, actions):
    """One row per test segment: seconds, deficit (sum Mbps*s), cost, actions, wasted."""
    rows = []
    for seg, g in P.groupby("seg", sort=False):
        g = g.sort_values("t")
        thr = g["thr"].to_numpy()
        eff, c, na, w, cnt = simulate_segment(thr, R, alpha, make_decider(g), actions)
        rows.append({"seg": seg, "secs": len(thr), "viol": int((eff < R).sum()),
                     "deficit": float(np.maximum(0.0, R - eff).sum()), "cost": c, "n_act": na, "wasted": w,
                     **{f"n_{k}": v for k, v in cnt.items()}})
    return pd.DataFrame(rows).set_index("seg")


def summarize(D, actions):
    tot = D["secs"].sum()
    return {"viol_frac": D["viol"].sum() / tot, "deficit_mbps": D["deficit"].sum() / tot,
            "cost_per_hour": D["cost"].sum() / tot * 3600, "actions_per_hour": D["n_act"].sum() / tot * 3600,
            "wasted_frac": D["wasted"].sum() / D["n_act"].sum() if D["n_act"].sum() else np.nan,
            **{f"n_{k}": int(D[f"n_{k}"].sum()) for k in actions}}


def run_policy(P, R, alpha, make_decider, actions):
    return summarize(per_segment(P, R, alpha, make_decider, actions), actions)


def bootstrap_ci(per_pol, base_name="reactive", n_boot=2000, seed=0):
    """Resample TEST SEGMENTS (whole traces) with replacement. per_pol: {name: per_segment df, incl. 'none'}.
    Returns CI for deficit_reduction and cost/hour per policy, plus PAIRED differences vs base_name."""
    rng = np.random.RandomState(seed)
    segs = per_pol["none"].index.to_numpy()
    n = len(segs)
    idx = rng.randint(0, n, size=(n_boot, n))
    def stat(D):
        d = D.loc[segs, "deficit"].to_numpy()
        c = D.loc[segs, "cost"].to_numpy()
        return d, c
    dn, _ = stat(per_pol["none"])
    secs = per_pol["none"].loc[segs, "secs"].to_numpy()
    red, cph = {}, {}
    for k, D in per_pol.items():
        d, c = stat(D)
        red[k] = 1 - d[idx].sum(1) / np.maximum(dn[idx].sum(1), 1e-9)
        cph[k] = c[idx].sum(1) / secs[idx].sum(1) * 3600
    rows = []
    for k in per_pol:
        if k == "none":
            continue
        r = {"policy": k,
             "red_mean": red[k].mean(), "red_lo": np.percentile(red[k], 2.5), "red_hi": np.percentile(red[k], 97.5),
             "cost_mean": cph[k].mean(), "cost_lo": np.percentile(cph[k], 2.5), "cost_hi": np.percentile(cph[k], 97.5)}
        if base_name in per_pol and k != base_name:
            dr, dc = red[k] - red[base_name], cph[k] - cph[base_name]
            r.update(dred_mean=dr.mean(), dred_lo=np.percentile(dr, 2.5), dred_hi=np.percentile(dr, 97.5),
                     dcost_mean=dc.mean(), dcost_lo=np.percentile(dc, 2.5), dcost_hi=np.percentile(dc, 97.5),
                     p_better=float((dr > 0).mean()))
        rows.append(r)
    return pd.DataFrame(rows)


def horizon_for_delay(d, horizons, margin=2):
    """Just-in-time alarm horizon: smallest trained horizon >= d+margin (default 2 s). The action takes effect d s after
    the alarm, so the horizon must exceed d; a much longer horizon fires too early and wastes the effect window, a horizon
    below d fires too late (see qos.jit for the full H in {1,5,10} comparison; margin chosen after that experiment)."""""
    ok = [h for h in sorted(horizons) if h >= d + margin]
    return ok[0] if ok else max(horizons)


def benefit_seconds(series_train: pd.DataFrame, R: float, act: dict, min_dur: int = 2) -> float:
    """B = mean number of low (thr<R) seconds inside the action's effect window [t+d, t+d+T),
    over TRAIN timesteps where a breach occurs within the action's prediction horizon H.
    Used as the expected avoidable violation seconds when the breach probability is p:  benefit ~ lam * p * B."""
    d, T, H = act["d"], act["T"], act["H"]
    vals = []
    for _, g in series_train.groupby("seg"):
        thr = g.sort_values("t")["thr"].to_numpy()
        n = len(thr)
        low = (thr < R).astype(int)
        lab = make_labels(thr, R, [H], min_dur)[f"breach_{H}"]
        cs = np.r_[0, np.cumsum(low)]
        for t in np.where(lab == 1)[0]:
            s_, e_ = t + d, min(t + d + T, n)
            if s_ < n:
                vals.append(cs[e_] - cs[s_])
    return float(np.mean(vals)) if vals else 1.0


def deciders(R, actions, B):
    """Policy factories. B = {'a1': seconds, 'a2': seconds} expected avoidable low-seconds per action."""
    a1, a2 = actions["a1"], actions["a2"]

    def reactive(g):
        thr = g["thr"].to_numpy()
        return lambda t: "a1" if thr[t] < R else None

    def proactive_factory(tau_):
        def f(g):
            p = g[f"p_breach_{a1['H']}"].to_numpy()
            return lambda t: "a1" if p[t] > tau_ else None
        return f

    def cost_aware_factory(lam_, only_a1=False):
        def f(g):
            p1 = g[f"p_breach_{a1['H']}"].to_numpy()
            p2 = g[f"p_breach_{a2['H']}"].to_numpy()

            def decide(t):
                n1 = lam_ * p1[t] * B["a1"] - a1["c"]
                n2 = -np.inf if only_a1 else lam_ * p2[t] * B["a2"] - a2["c"]
                best = max((n1, "a1"), (n2, "a2"))
                return best[1] if best[0] > 0 else None
            return decide
        return f

    return reactive, proactive_factory, cost_aware_factory


def hybrid_factory(R, actions, tau):
    """Act on a proactive alarm (p_breach_H > tau) OR when throughput is already below R (reactive fallback)."""
    a1 = actions["a1"]

    def f(g):
        thr = g["thr"].to_numpy()
        p = g[f"p_breach_{a1['H']}"].to_numpy()
        return lambda t: "a1" if (p[t] > tau or thr[t] < R) else None
    return f


def add_oracle(P, R, actions, min_dur=2):
    P = P.copy()
    hs = sorted({a["H"] for a in actions.values()})
    for H in hs:
        P[f"p_breach_{H}"] = np.nan
    for seg, g in P.groupby("seg", sort=False):
        g = g.sort_values("t")
        L = make_labels(g["thr"].to_numpy(), R, hs, min_dur)
        for H in hs:
            P.loc[g.index, f"p_breach_{H}"] = np.nan_to_num(L[f"breach_{H}"], nan=0.0)
    return P


def evaluate_all(P, Po, R, series_train, actions, alphas, taus, lams, model, dataset, extra=None):
    B = {k: benefit_seconds(series_train, R, v) for k, v in actions.items()}
    reactive, pf, cf = deciders(R, actions, B)
    rows = []
    for alpha in alphas:
        def add(name, param, frame, factory):
            r = run_policy(frame, R, alpha, factory, actions)
            rows.append({"dataset": dataset, "model": model if frame is P else "oracle", "policy": name,
                         "param": param, "alpha": alpha, **(extra or {}), **r})
        add("none", np.nan, P, lambda g: (lambda t: None))
        add("reactive", np.nan, P, reactive)
        for tau in taus:
            add("proactive_a1", tau, P, pf(tau))
            add("hybrid_a1", tau, P, hybrid_factory(R, actions, tau))
        for lam in lams:
            add("cost_aware_a1", lam, P, cf(lam, only_a1=True))
            add("cost_aware", lam, P, cf(lam))
            add("oracle_cost_aware", lam, Po, cf(lam))
    res = pd.DataFrame(rows)
    res["R"], res["B_a1"], res["B_a2"] = R, B["a1"], B["a2"]
    base = res[res.policy == "none"].set_index("alpha")["deficit_mbps"]
    res["deficit_reduction"] = 1 - res["deficit_mbps"] / res["alpha"].map(base)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--results", default="results")
    ap.add_argument("--bootstrap", action="store_true", help="CIs over test traces + paired diffs vs reactive")
    ap.add_argument("--delay", type=int, default=None, help="override a1 delay (a1 H aligned automatically)")
    ap.add_argument("--sweep-d", default="", help="comma list of a1 delays (s); a2 delay = d+3. e.g. 0,1,2,5,10")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    pc = cfg.get("policy", {})
    actions = pc.get("actions", DEFAULT_ACTIONS)
    alphas = pc.get("alphas", [0.25, 0.5, 0.75, 1.0])
    taus = pc.get("taus", [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    lams = pc.get("lambdas", [0.25, 0.5, 1, 2, 4, 8, 16, 32])

    proc = Path(cfg["out_dir"]) / a.dataset
    R = json.load(open(proc / "meta.json"))["R_mbps"]
    series = pd.read_parquet(proc / "series.parquet")
    strain = series[series.split == "train"]
    P = pd.read_parquet(Path(a.results) / f"preds_{a.dataset}_{a.model}_s{a.seed}.parquet").reset_index(drop=True)
    Path(a.results).mkdir(exist_ok=True)
    pd.set_option("display.width", 220)

    if a.delay is not None:
        actions = {"a1": {**actions["a1"], "d": a.delay, "H": horizon_for_delay(a.delay, cfg["horizons"])},
                   "a2": {**actions["a2"], "d": a.delay + 3}}

    if a.bootstrap:
        B = {k: benefit_seconds(strain, R, v) for k, v in actions.items()}
        reactive, pf, cf = deciders(R, actions, B)
        out = []
        for alpha in alphas:
            pols = {"none": lambda g: (lambda t: None), "reactive": reactive,
                    "proactive_t0.3": pf(0.3), "proactive_t0.5": pf(0.5),
                    "cost_aware_a1_l2": cf(2, only_a1=True), "cost_aware_l2": cf(2)}
            per = {k: per_segment(P, R, alpha, f, actions) for k, f in pols.items()}
            ci = bootstrap_ci(per)
            ci["alpha"], ci["dataset"], ci["n_test_segments"] = alpha, a.dataset, len(per["none"])
            out.append(ci)
        ci = pd.concat(out)
        f = Path(a.results) / f"policy_ci_{a.dataset}_{a.model}_s{a.seed}_d{actions['a1']['d']}.csv"
        ci.to_csv(f, index=False)
        show = ci[ci.alpha == 0.5][["policy", "red_mean", "red_lo", "red_hi", "cost_mean", "dred_mean", "dred_lo", "dred_hi", "p_better"]]
        print(f"n test segments = {ci.n_test_segments.iloc[0]}, a1: {actions['a1']}\nalpha=0.5\n", show.round(3).to_string(index=False))
        print("saved", f)
        return

    if a.sweep_d:
        out = []
        for d in [int(x) for x in a.sweep_d.split(",")]:
            acts = {"a1": {**actions["a1"], "d": d, "H": horizon_for_delay(d, cfg["horizons"])}, "a2": {**actions["a2"], "d": d + 3}}
            Po = add_oracle(P, R, acts)
            out.append(evaluate_all(P, Po, R, strain, acts, [0.5], [0.3, 0.5, 0.7], [1, 4, 16],
                                    a.model, a.dataset, extra={"d1": d}))
        res = pd.concat(out)
        f = Path(a.results) / f"policy_dsweep_{a.dataset}_{a.model}_s{a.seed}.csv"
        res.to_csv(f, index=False)
        sel = res[res.policy.isin(["reactive", "proactive_a1", "cost_aware_a1"]) & (res.param.isna() | res.param.isin([0.5, 4]))]
        print(sel[["d1", "policy", "param", "deficit_reduction", "cost_per_hour", "wasted_frac"]].round(3).to_string(index=False))
        print("saved", f)
        return

    Po = add_oracle(P, R, actions)
    res = evaluate_all(P, Po, R, strain, actions, alphas, taus, lams, a.model, a.dataset)
    f = Path(a.results) / f"policy_{a.dataset}_{a.model}_s{a.seed}.csv"
    res.to_csv(f, index=False)
    print(f"R={R:.2f} Mbps  B_a1={res.B_a1.iloc[0]:.2f}s  B_a2={res.B_a2.iloc[0]:.2f}s  actions={actions}")
    sub = res[res.alpha == 0.5][["policy", "param", "deficit_reduction", "cost_per_hour", "actions_per_hour", "wasted_frac"]]
    print("\nalpha=0.5\n", sub.round(3).to_string(index=False))
    print("saved", f)


if __name__ == "__main__":
    main()