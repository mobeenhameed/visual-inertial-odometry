"""I/O helpers for sequence storage."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_camera_json(path: str | Path, camera_payload: dict) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(camera_payload, f, indent=2)


def write_poses_csv(path: str | Path, ts: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_s", "tx", "ty", "tz", "qx", "qy", "qz", "qw"])
        for t, p, q in zip(ts, pos, quat):
            w.writerow([f"{t:.9f}", *[f"{v:.9f}" for v in p], *[f"{v:.9f}" for v in q]])


def write_imu_csv(path: str | Path, ts: np.ndarray, gyro: np.ndarray, accel: np.ndarray) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_s", "gx", "gy", "gz", "ax", "ay", "az"])
        for t, g, a in zip(ts, gyro, accel):
            w.writerow([f"{t:.9f}", *[f"{v:.9f}" for v in g], *[f"{v:.9f}" for v in a]])
