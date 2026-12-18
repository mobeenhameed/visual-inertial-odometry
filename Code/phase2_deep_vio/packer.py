"""Build learning windows: (img_k, img_k1, imu[k:k1], relative pose)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .math3d import relative_pose


def _read_poses(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts, p, q = [], [], []
    with path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            ts.append(float(row["timestamp_s"]))
            p.append([float(row["tx"]), float(row["ty"]), float(row["tz"])])
            q.append([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])])
    return np.asarray(ts), np.asarray(p), np.asarray(q)


def _read_imu_ts(path: Path) -> np.ndarray:
    ts = []
    with path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            ts.append(float(row["timestamp_s"]))
    return np.asarray(ts)


def pack_sequence(sequence_dir: Path, frame_skip: int) -> list[dict]:
    ts, pos, quat = _read_poses(sequence_dir / "poses.csv")
    imu_ts = _read_imu_ts(sequence_dir / "imu.csv")
    img_dir = sequence_dir / "images"

    entries: list[dict] = []
    cam_idx = list(range(0, len(ts), frame_skip))
    for k in range(len(cam_idx) - 1):
        i0 = cam_idx[k]
        i1 = cam_idx[k + 1]
        t0, t1 = ts[i0], ts[i1]
        imu_start = int(np.searchsorted(imu_ts, t0, side="left"))
        imu_end = int(np.searchsorted(imu_ts, t1, side="right"))
        dt, dq = relative_pose(pos[i0], quat[i0], pos[i1], quat[i1])
        entries.append(
            {
                "sequence": sequence_dir.name,
                "img0": str((img_dir / f"{i0:06d}.png").as_posix()),
                "img1": str((img_dir / f"{i1:06d}.png").as_posix()),
                "img0_fallback_pgm": str((img_dir / f"{i0:06d}.pgm").as_posix()),
                "img1_fallback_pgm": str((img_dir / f"{i1:06d}.pgm").as_posix()),
                "t0": t0,
                "t1": t1,
                "imu_start": imu_start,
                "imu_end": imu_end,
                "delta_t_body": dt.tolist(),
                "delta_q_xyzw": dq.tolist(),
            }
        )
    return entries


def pack_dataset(dataset_root: Path, frame_skip: int, output_jsonl: Path) -> None:
    seq_dirs = sorted(
        [
            p
            for p in dataset_root.iterdir()
            if p.is_dir() and (p / "poses.csv").exists() and (p / "imu.csv").exists() and (p / "images").is_dir()
        ]
    )
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for seq_dir in seq_dirs:
            for row in pack_sequence(seq_dir, frame_skip=frame_skip):
                f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack synthetic sequences into frame-pair windows.")
    parser.add_argument("--dataset_root", required=True, type=str)
    parser.add_argument("--frame_skip", default=10, type=int)
    parser.add_argument("--output_jsonl", required=True, type=str)
    args = parser.parse_args()
    pack_dataset(Path(args.dataset_root), args.frame_skip, Path(args.output_jsonl))


if __name__ == "__main__":
    main()
