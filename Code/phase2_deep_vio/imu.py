"""IMU synthesis from world-frame trajectory ground truth."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import DatasetConfig
from .math3d import quat_inv_xyzw, quat_mul_xyzw, quat_to_rot_xyzw


@dataclass
class IMUData:
    timestamps: np.ndarray
    gyro_rad_s: np.ndarray
    accel_m_s2: np.ndarray


def _quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    qn = q / (np.linalg.norm(q) + 1e-12)
    v = qn[:3]
    w = np.clip(qn[3], -1.0, 1.0)
    a = 2.0 * np.arctan2(np.linalg.norm(v), max(1e-12, w))
    if np.linalg.norm(v) < 1e-9:
        return np.zeros(3, dtype=float)
    axis = v / np.linalg.norm(v)
    return axis * a


def synthesize_imu(
    cfg: DatasetConfig,
    timestamps: np.ndarray,
    positions_w: np.ndarray,
    quats_xyzw: np.ndarray,
    seed: int,
) -> IMUData:
    rng = np.random.default_rng(seed)
    dt = cfg.rates.dt
    n = len(timestamps)
    g_w = np.array([0.0, 0.0, -cfg.imu.gravity_m_s2], dtype=float)

    vel_w = np.gradient(positions_w, dt, axis=0)
    acc_w = np.gradient(vel_w, dt, axis=0)

    gyro = np.zeros((n, 3), dtype=float)
    accel = np.zeros((n, 3), dtype=float)

    gyro_bias = np.zeros(3, dtype=float)
    accel_bias = np.zeros(3, dtype=float)

    for i in range(n):
        if i > 0:
            dq = quat_mul_xyzw(quat_inv_xyzw(quats_xyzw[i - 1]), quats_xyzw[i])
            gyro[i] = _quat_to_axis_angle(dq) / dt
        else:
            gyro[i] = 0.0

        r_wb = quat_to_rot_xyzw(quats_xyzw[i])
        specific_force_w = acc_w[i] - g_w
        accel[i] = r_wb.T @ specific_force_w

        if cfg.imu.use_bias_random_walk:
            gyro_bias += rng.normal(0.0, cfg.imu.gyro_bias_rw_std * np.sqrt(dt), size=3)
            accel_bias += rng.normal(0.0, cfg.imu.accel_bias_rw_std * np.sqrt(dt), size=3)

        gyro[i] += gyro_bias + rng.normal(0.0, cfg.imu.gyro_noise_std, size=3)
        accel[i] += accel_bias + rng.normal(0.0, cfg.imu.accel_noise_std, size=3)

    return IMUData(timestamps=timestamps.copy(), gyro_rad_s=gyro, accel_m_s2=accel)
