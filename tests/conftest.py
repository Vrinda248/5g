import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def make_lumos_csv(path, n_runs=12, n_sec=300, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for r in range(1, n_runs + 1):
        mode = "driving" if r % 2 else "walking"
        thr = np.clip(300 + 200 * np.sin(np.arange(n_sec) / 20 + r) + rng.randn(n_sec) * 40, 0, None)
        for i in range(n_sec):
            rows.append({
                "run_num": r, "seq_num": float(i + 1), "abstractSignalStr": 2,
                "latitude": 44.9, "longitude": -93.2, "movingSpeed": 1.5, "compassDirection": 90,
                "nrStatus": "CONNECTED" if thr[i] > 100 else "NOT_RESTRICTED",
                "lte_rssi": -61.0, "lte_rsrp": -94, "lte_rsrq": -14.0,
                "lte_rssnr": 2147483647.0 if i % 50 == 0 else 8.0,
                "nr_ssRsrp": np.nan if i % 7 == 0 else -90.0, "nr_ssRsrq": -11.0, "nr_ssSinr": 12.0,
                "Throughput": thr[i], "mobility_mode": mode, "trajectory_direction": "CW",
                "tower_id": 16 if i < n_sec // 2 else 17,
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def make_irish_tree(root, n_files=12, n_sec=300, seed=1):
    rng = np.random.RandomState(seed)
    for k in range(n_files):
        d = Path(root) / "5G-production-dataset" / ("Amazon_Prime" if k % 3 == 0 else "Download") / ("Driving" if k % 2 else "Static") / "S3"
        d.mkdir(parents=True, exist_ok=True)
        base = pd.Timestamp("2019-12-01 12:00:00") + pd.Timedelta(hours=k)
        rows = []
        thr_kbps = np.clip(150000 + 100000 * np.sin(np.arange(n_sec) / 15 + k) + rng.randn(n_sec) * 20000, 0, None)
        for i in range(n_sec):
            ts = (base + pd.Timedelta(seconds=i)).strftime("%Y.%m.%d_%H.%M.%S")
            for dup in range(2 if i % 10 == 0 else 1):  # duplicate-second rows
                rows.append({
                    "Timestamp": ts, "Longitude": -8.4, "Latitude": 51.9, "Speed": 1, "Operatorname": "B",
                    "CellID": 2 if i < 150 else 3, "NetworkMode": "5G NR" if i % 3 else "LTE",
                    "RSRP": -90, "RSRQ": -10, "SNR": "-" if i % 40 == 0 else 8.0, "CQI": 9, "RSSI": -70,
                    "DL_bitrate": thr_kbps[i] + dup * 1000, "UL_bitrate": 10, "State": "D",
                    "NRxRSRP": "-" if i % 2 else -100.0, "NRxRSRQ": "-",
                })
        pd.DataFrame(rows).to_csv(d / f"B_2019.12.01_{k:02d}.csv", index=False)
    # a non-trace file that must be skipped
    pd.DataFrame({"a": [1]}).to_csv(Path(root) / "5G-production-dataset" / "notes.csv", index=False)


@pytest.fixture
def cfg(tmp_path):
    c = yaml.safe_load(open(CFG_PATH))
    c["datasets"]["lumos"]["path"] = str(tmp_path / "lumos.csv")
    c["datasets"]["irish"]["root"] = str(tmp_path / "irish")
    c["out_dir"] = str(tmp_path / "processed")
    make_lumos_csv(tmp_path / "lumos.csv")
    make_irish_tree(tmp_path / "irish")
    return c
