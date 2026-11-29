#!/usr/bin/env bash
# Sensitivity sweeps: breach threshold R (10th / 30th percentile) and action effect alpha.
# Run from the project root:  bash sweep.sh 2>&1 | tee sweep_log.txt
# NOTE: uses xgboost only (qos.cv) -> never mix with torch in the same process.
set -e
export PYTHONPATH=src

# 1) R percentile sweep (headline is 20). Separate processed dirs so data/processed is untouched.
for P in 10 30; do
  sed -e "s/percentile: 20/percentile: $P/" \
      -e "s#out_dir: data/processed#out_dir: data/processed_p$P#" \
      configs/config.yaml > configs/config_p$P.yaml
  for DS in lumos irish; do
    echo "=== R percentile $P, $DS ==="
    python -m qos.build --dataset $DS --config configs/config_p$P.yaml
    python -m qos.cv --dataset $DS --folds 5 --delays 1,2,3,5 --config configs/config_p$P.yaml --results results_p$P
  done
done

# 2) alpha sweep at the headline R (percentile 20)
for DS in lumos irish; do
  echo "=== alpha sweep, $DS ==="
  python -m qos.cv --dataset $DS --folds 5 --delays 1,2,3,5 --alphas 0.25,0.5,1.0 --results results_alpha
done
echo "done. Results in results_p10/ results_p30/ results_alpha/"
