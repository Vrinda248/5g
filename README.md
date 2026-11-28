# AI-Based QoS Prediction and Proactive PDU Session Management

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Place data
    data/raw/Lumos5G-v1.0/Lumos5G-v1.0.csv
    data/raw/2020-5Gdataset-master/5G-production-dataset/...

## Test the pipeline (synthetic data, no real data needed)
    PYTHONPATH=src pytest -q

## Build processed data
    PYTHONPATH=src python -m qos.build --dataset lumos
    PYTHONPATH=src python -m qos.build --dataset irish
Outputs go to data/processed/<dataset>/ (series, features, split.json, summary.csv, meta.json).
Check printed "thr p99" for unit sanity (Lumos ~ 1000-2000 Mbps max; Irish should be hundreds of Mbps, not 1e5).
If Irish is not in Mbps, change thr_scale in configs/config.yaml.
