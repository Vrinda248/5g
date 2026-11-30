# AI-Based QoS Prediction and Proactive PDU Session Management

Trace-driven study: predict throughput-breach onsets on real 5G traces (Lumos5G, Irish 5G), then evaluate
reactive vs proactive PDU-session actions in a closed-loop simulator at equal signalling cost.
Action effect (alpha) and the QoS-modification delay are modelling ASSUMPTIONS (swept); signalling delays are
grounded in the open-source 5G-core packet traces (IEEE DataPort).

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Data (not in the repo)
    data/raw/Lumos5G-v1.0/Lumos5G-v1.0.csv
    data/raw/2020-5Gdataset-master/5G-production-dataset/...
    data/raw/out/            (optional: 5G-core traces, only for qos.fivegc)

## Reproduce everything
    bash run_all.sh 2>&1 | tee run_all_log.txt      # FAST=1 skips the slow R-sensitivity sweep

IMPORTANT: PyTorch (qos.deep) and XGBoost (all other modules) must run in separate processes
(OpenMP clash on macOS). Never import both in one module.

## Modules (src/qos)
| module | role |
|---|---|
| loaders, prep, build | raw data -> 1 Hz traces, causal features, labels, trace-level splits |
| metrics, calib | metrics; isotonic calibration, conformal (CQR) intervals |
| baselines | persistence, moving average, AR(30)-Ridge, XGBoost |
| xgbcal / deep | calibrated XGBoost (xgboost only) / TCN and LSTM with breach + quantile heads (torch only) |
| policy | closed-loop simulator: reactive, proactive, hybrid, cost-aware; actions a1 (modify QoS flow), a2 (dedicated flow) |
| cv | 5-fold trace-level CV, cost-matched proactive vs reactive, bootstrap CIs |
| a2cmp | a2 vs a1 vs mixed rule at equal cost |
| leadtime, xdomain | alarm lead time; zero-shot cross-dataset transfer |
| fivegc | action-delay grounding from the open-source 5G-core traces |
| figs, sens, tables | figures, sensitivity figure, final accuracy tables |

## Tests (synthetic data, no real data needed)
    PYTHONPATH=src pytest -q
