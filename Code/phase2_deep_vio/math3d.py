"""Small 3D math helpers for pose and rotation operations."""

from __future__ import annotations

import numpy as np


def normalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).copy()
    n = np.linalg.norm(q)
    if n <= 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return q / n


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = normalize_quat_xyzw(q1)
    x2, y2, z2, w2 = normalize_quat_xyzw(q2)
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=float,
    )


def quat_inv_xyzw(q: np.ndarray) -> np.ndarray:
    q = normalize_quat_xyzw(q)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def quat_to_rot_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = normalize_quat_xyzw(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=float,
    )


def euler_to_quat_xyzw(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    q = np.array(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dtype=float,
    )
    return normalize_quat_xyzw(q)


def relative_pose(p_i: np.ndarray, q_i: np.ndarray, p_j: np.ndarray, q_j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_iw = quat_to_rot_xyzw(q_i)
    dp_w = np.asarray(p_j, dtype=float) - np.asarray(p_i, dtype=float)
    dp_i = r_iw.T @ dp_w
    dq = quat_mul_xyzw(quat_inv_xyzw(q_i), q_j)
    return dp_i, normalize_quat_xyzw(dq)
