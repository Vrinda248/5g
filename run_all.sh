#!/usr/bin/env bash
# Regenerates every table and figure used in the report from the raw datasets. Run from the project root:
#   bash run_all.sh 2>&1 | tee run_all_log.txt
# Torch (deep.py) and XGBoost (everything else) MUST stay in separate processes (OpenMP clash on macOS),
# which is why each is its own python command. Set FAST=1 to skip the slow sensitivity sweep.
set -e
export PYTHONPATH=src
DS="lumos irish"

# DECISIONS_ONLY=1 skips steps 1-2 (data, tests, model training) and reuses the saved predictions.
if [ -z "$DECISIONS_ONLY" ]; then
echo "### 1. data pipeline + tests"
python -m pytest -q tests
for d in $DS; do python -m qos.build --dataset $d; done

echo "### 2. prediction models"
for d in $DS; do
  python -m qos.baselines --dataset $d
  python -m qos.xgbcal --dataset $d --seeds 3
done
for d in $DS; do python -m qos.deep --dataset $d --seeds 3 --threads 4; done   # torch only, separate processes
fi

echo "### 3. decisions (single split with CIs, then 5-fold CV over traces)"
for d in $DS; do
  python -m qos.policy --dataset $d --model xgboost                      # full policy grid (read by qos.figs)
  python -m qos.policy --dataset $d --model xgboost --bootstrap
  for m in xgbcal tcn lstm; do python -m qos.policy --dataset $d --model $m --bootstrap; done
  python -m qos.cv --dataset $d --folds 5 --delays 1,2,3,5                # headline CV (read by qos.figs)
  python -m qos.cv --dataset $d --folds 5 --delays 1,2,3,5 --alphas 0.25,0.5,1.0 --results results_alpha
  python -m qos.a2cmp --dataset $d --folds 5 --delays 2 --alphas 0.5
  python -m qos.jit --dataset $d --folds 5 --delays 1,2,3,5 --alphas 0.5      # horizon / alarm-timing table
  python -m qos.leadtime --dataset $d --model xgboost --delay 2
  python -m qos.xdomain --src $d --tgt $([ $d = lumos ] && echo irish || echo lumos) --delays 2
done

echo "### 4. sensitivity over R (needs the slow re-runs)"
if [ -z "$FAST" ]; then bash sweep.sh; fi

echo "### 5. 5G core grounding of the action delay (needs the unzipped out/ folder)"
if [ -d data/raw/out ]; then python -m qos.fivegc --out data/raw/out; fi

echo "### 6. figures and tables"
python -m qos.figs
python -m qos.sens
python -m qos.tables
echo "done"