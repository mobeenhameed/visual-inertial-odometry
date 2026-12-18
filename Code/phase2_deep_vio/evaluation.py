"""Dead-reckoning and plotting hooks for Phase 2 model outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .math3d import quat_mul_xyzw, quat_to_rot_xyzw, normalize_quat_xyzw


def integrate_relative_poses(rel_pose_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = []
    t_list = [np.zeros(3, dtype=float)]
    q_list = [np.array([0.0, 0.0, 0.0, 1.0], dtype=float)]

    with rel_pose_csv.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            ts.append(float(row["timestamp_s"]))
            dt = np.array([float(row["dtx"]), float(row["dty"]), float(row["dtz"])], dtype=float)
            dq = np.array([float(row["dqx"]), float(row["dqy"]), float(row["dqz"]), float(row["dqw"])], dtype=float)
            q_prev = q_list[-1]
            t_prev = t_list[-1]
            t_next = t_prev + quat_to_rot_xyzw(q_prev) @ dt
            q_next = normalize_quat_xyzw(quat_mul_xyzw(q_prev, dq))
            t_list.append(t_next)
            q_list.append(q_next)
    timestamps = np.array([0.0] + ts, dtype=float)
    return timestamps, np.vstack(t_list), np.vstack(q_list)


def save_trajectory_png(output_png: Path, positions: np.ndarray, gt_positions: np.ndarray | None = None, title: str = "Deep VIO Trajectory") -> None:
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], linewidth=1.4, color="#0d47a1", label="Prediction")
    if gt_positions is not None and len(gt_positions) == len(positions):
        ax.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2], linewidth=1.4, color="#f06292", label="Ground truth")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(str(output_png), dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Integrate relative pose predictions and generate trajectory plot.")
    parser.add_argument("--rel_pose_csv", required=True, type=str)
    parser.add_argument("--output_png", required=True, type=str)
    args = parser.parse_args()
    _, pos, _ = integrate_relative_poses(Path(args.rel_pose_csv))
    save_trajectory_png(Path(args.output_png), pos)


if __name__ == "__main__":
    main()
