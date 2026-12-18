"""Quality checks for generated synthetic sequences."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import DatasetConfig, load_config
from .math3d import quat_to_rot_xyzw


def _read_poses(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts, p, q = [], [], []
    with path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            ts.append(float(row["timestamp_s"]))
            p.append([float(row["tx"]), float(row["ty"]), float(row["tz"])])
            q.append([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])])
    return np.asarray(ts), np.asarray(p), np.asarray(q)


def _read_imu(path: Path) -> tuple[np.ndarray, np.ndarray]:
    gyro, accel = [], []
    with path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            gyro.append([float(row["gx"]), float(row["gy"]), float(row["gz"])])
            accel.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
    return np.asarray(gyro), np.asarray(accel)


def run_qc(dataset_root: Path, cfg: DatasetConfig) -> dict:
    seq_dirs = sorted(
        [
            p
            for p in dataset_root.iterdir()
            if p.is_dir() and (p / "poses.csv").exists() and (p / "imu.csv").exists() and (p / "images").is_dir()
        ]
    )
    checks = {"sequences": len(seq_dirs), "violations": []}
    max_roll = np.deg2rad(cfg.motion.max_roll_deg) + 1e-3
    max_pitch = np.deg2rad(cfg.motion.max_pitch_deg) + 1e-3

    for seq in seq_dirs:
        ts, pos, quat = _read_poses(seq / "poses.csv")
        gyro, accel = _read_imu(seq / "imu.csv")
        dt = np.mean(np.diff(ts))
        vel = np.gradient(pos, dt, axis=0)
        acc = np.gradient(vel, dt, axis=0)

        speed = float(np.max(np.linalg.norm(vel, axis=1)))
        accel_norm = float(np.max(np.linalg.norm(acc, axis=1)))
        gyro_norm = float(np.max(np.linalg.norm(gyro, axis=1)))
        grav_mean = float(np.mean(np.linalg.norm(accel, axis=1)))

        for q in quat[:: max(1, len(quat) // 200)]:
            r = quat_to_rot_xyzw(q)
            pitch = np.arcsin(np.clip(-r[2, 0], -1.0, 1.0))
            roll = np.arctan2(r[2, 1], r[2, 2])
            if abs(roll) > max_roll or abs(pitch) > max_pitch:
                checks["violations"].append({"sequence": seq.name, "type": "attitude_limit"})
                break

        if speed > cfg.motion.max_speed_m_s * 1.15:
            checks["violations"].append({"sequence": seq.name, "type": "speed_limit", "value": speed})
        if accel_norm > cfg.motion.max_acc_m_s2 * 1.5:
            checks["violations"].append({"sequence": seq.name, "type": "accel_limit", "value": accel_norm})
        if gyro_norm > np.deg2rad(cfg.motion.max_yaw_rate_deg_s) * 1.5:
            checks["violations"].append({"sequence": seq.name, "type": "gyro_limit", "value": gyro_norm})
        if not (4.5 <= grav_mean <= 20.0):
            checks["violations"].append({"sequence": seq.name, "type": "gravity_plausibility", "value": grav_mean})

        image_count = len(list((seq / "images").glob("*.png"))) + len(list((seq / "images").glob("*.pgm")))
        if image_count == 0:
            checks["violations"].append({"sequence": seq.name, "type": "missing_images"})

    checks["num_violations"] = len(checks["violations"])
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QC checks on generated synthetic VI sequences.")
    parser.add_argument("--dataset_root", required=True, type=str)
    parser.add_argument("--config", default="", type=str)
    parser.add_argument("--output_json", required=True, type=str)
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else DatasetConfig()
    report = run_qc(Path(args.dataset_root), cfg)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
