"""Quaternion / rotation vector helpers and trajectory alignment (ATE)."""

from __future__ import annotations

import numpy as np


def quat_xyzw_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qx, qy, qz, qw] to rotation vector."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm(q)
    if n <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    q = q / n
    qx, qy, qz, qw = q
    qw = np.clip(qw, -1.0, 1.0)
    angle = 2.0 * np.arccos(qw)
    sin_half = np.sqrt(max(0.0, 1.0 - qw * qw))
    if sin_half < 1e-7:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([qx, qy, qz], dtype=np.float64) / sin_half
    return axis * angle


def rotvec_to_quat_xyzw(rv: np.ndarray) -> np.ndarray:
    """Rotation vector to unit quaternion [qx, qy, qz, qw]."""
    rv = np.asarray(rv, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis = rv / angle
    half = 0.5 * angle
    s = np.sin(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(half)], dtype=np.float64)


def umeyama_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Umeyama: find R, t (and optional scale s) minimizing ||s * R @ src + t - dst||.
    src, dst: (N, 3)
    Returns (R 3x3, t 3, scale). If with_scale=False, scale is fixed to 1.0.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    assert src.shape == dst.shape and src.ndim == 2 and src.shape[1] == 3

    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / n
    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        s_mat[2, 2] = -1.0
    r = u @ s_mat @ vt

    if with_scale:
        var_src = (src_c ** 2).sum() / n
        scale = np.trace(np.diag(d) @ s_mat) / var_src if var_src > 1e-12 else 1.0
    else:
        scale = 1.0

    t = mu_dst - scale * (r @ mu_src)
    return r.astype(np.float64), t.astype(np.float64), float(scale)


def rmse_ate(
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    with_scale: bool = False,
) -> float:
    """Root-mean-square error after Umeyama alignment (ATE metric)."""
    pred_xyz = np.asarray(pred_xyz, dtype=np.float64)
    gt_xyz = np.asarray(gt_xyz, dtype=np.float64)
    r, t, s = umeyama_alignment(pred_xyz, gt_xyz, with_scale=with_scale)
    aligned = (s * (r @ pred_xyz.T).T) + t
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    return float(np.sqrt(np.mean(err**2)))
