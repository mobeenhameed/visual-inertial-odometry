"""Trajectory synthesis for down-facing aerial camera sequences."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import DatasetConfig
from .math3d import euler_to_quat_xyzw


@dataclass
class Trajectory:
    timestamps: np.ndarray
    positions_w: np.ndarray
    quats_xyzw: np.ndarray
    mode: str
    speed_tier_m_s: float


def _bounded_sine(rng: np.random.Generator, n: int, dt: float, amp: float, fmin: float, fmax: float) -> np.ndarray:
    t = np.arange(n, dtype=float) * dt
    freq = rng.uniform(fmin, fmax)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    return amp * np.sin(2.0 * np.pi * freq * t + phase)


def _integrate_and_limit_speed(vel: np.ndarray, dt: float, max_speed: float) -> tuple[np.ndarray, np.ndarray]:
    speed = np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9
    vel = vel * np.minimum(1.0, max_speed / speed)
    pos = np.cumsum(vel * dt, axis=0)
    return pos, vel


def _mode_figure8(rng: np.random.Generator, n: int, dt: float, speed_cap: float) -> np.ndarray:
    t = np.arange(n, dtype=float) * dt
    f = rng.uniform(0.03, 0.09)
    a = rng.uniform(8.0, 20.0)
    # Analytical derivatives of the Lissajous parametric equations.
    vx = 2.0 * np.pi * f * a * np.cos(2.0 * np.pi * f * t)
    vy = 0.7 * 4.0 * np.pi * f * a * np.cos(4.0 * np.pi * f * t)
    # Uniformly scale horizontal velocity so the peak equals speed_cap.
    # Uniform scaling preserves the figure-8 shape; per-sample clipping
    # (done later in _integrate_and_limit_speed) would distort it.
    peak_h = np.max(np.sqrt(vx ** 2 + vy ** 2))
    if peak_h > 1e-9:
        scale = speed_cap / peak_h
        vx *= scale
        vy *= scale
    vz = _bounded_sine(rng, n, dt, amp=0.15 * speed_cap, fmin=0.05, fmax=0.12)
    return np.column_stack([vx, vy, vz])


def _mode_circle_arc(rng: np.random.Generator, n: int, dt: float, speed_cap: float) -> np.ndarray:
    t = np.arange(n, dtype=float) * dt
    f = rng.uniform(0.03, 0.08)
    r = rng.uniform(10.0, 28.0)
    omega = 2.0 * np.pi * f
    vx = -r * omega * np.sin(omega * t)
    vy = r * omega * np.cos(omega * t)
    # Add slow arc distortion.
    vx += 0.22 * _bounded_sine(rng, n, dt, amp=speed_cap, fmin=0.01, fmax=0.04)
    vy += 0.22 * _bounded_sine(rng, n, dt, amp=speed_cap, fmin=0.01, fmax=0.04)
    # Uniformly scale so the peak horizontal speed equals speed_cap,
    # preserving the circular shape regardless of r and f.
    peak_h = np.max(np.sqrt(vx ** 2 + vy ** 2))
    if peak_h > 1e-9:
        scale = speed_cap / peak_h
        vx *= scale
        vy *= scale
    vz = _bounded_sine(rng, n, dt, amp=0.18 * speed_cap, fmin=0.03, fmax=0.08)
    return np.column_stack([vx, vy, vz])


def _mode_line_turn_bursts(rng: np.random.Generator, n: int, dt: float, speed_cap: float) -> np.ndarray:
    vx = np.zeros(n, dtype=float)
    vy = np.zeros(n, dtype=float)
    vz = np.zeros(n, dtype=float)
    segment = max(20, n // 10)
    heading = rng.uniform(-np.pi, np.pi)
    for i in range(0, n, segment):
        i1 = min(n, i + segment)
        speed = rng.uniform(0.2 * speed_cap, speed_cap)
        heading += rng.uniform(-0.7, 0.7)
        vx[i:i1] = speed * np.cos(heading)
        vy[i:i1] = speed * np.sin(heading)
        vz[i:i1] = rng.uniform(-0.15 * speed_cap, 0.15 * speed_cap)
    # Smooth transitions for physically plausible motion.
    kernel = np.ones(21, dtype=float) / 21.0
    vx = np.convolve(vx, kernel, mode="same")
    vy = np.convolve(vy, kernel, mode="same")
    vz = np.convolve(vz, kernel, mode="same")
    return np.column_stack([vx, vy, vz])


def _mode_hover_yaw_translate(rng: np.random.Generator, n: int, dt: float, speed_cap: float) -> np.ndarray:
    # Hover-like motion with small translation drifts and occasional short bursts.
    vx = _bounded_sine(rng, n, dt, amp=0.22 * speed_cap, fmin=0.04, fmax=0.15)
    vy = _bounded_sine(rng, n, dt, amp=0.22 * speed_cap, fmin=0.04, fmax=0.15)
    vz = _bounded_sine(rng, n, dt, amp=0.10 * speed_cap, fmin=0.03, fmax=0.10)
    for _ in range(3):
        c = int(rng.integers(0, n))
        w = int(rng.integers(max(8, n // 50), max(20, n // 18)))
        i0 = max(0, c - w)
        i1 = min(n, c + w)
        vx[i0:i1] += rng.uniform(-0.35 * speed_cap, 0.35 * speed_cap)
        vy[i0:i1] += rng.uniform(-0.35 * speed_cap, 0.35 * speed_cap)
    return np.column_stack([vx, vy, vz])


def _yaw_from_velocity(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    return np.unwrap(np.arctan2(vy, vx + 1e-9))


def generate_trajectory(
    cfg: DatasetConfig,
    seed: int,
    trajectory_mode_override: str | None = None,
) -> Trajectory:
    rng = np.random.default_rng(seed)
    n = int(cfg.rates.duration_s * cfg.rates.imu_hz)
    dt = cfg.rates.dt
    t = np.arange(n, dtype=float) * dt

    max_roll = np.deg2rad(cfg.motion.max_roll_deg)
    max_pitch = np.deg2rad(cfg.motion.max_pitch_deg)
    max_yaw_rate = np.deg2rad(cfg.motion.max_yaw_rate_deg_s)

    # Blackbird-inspired top-speed tiers (mix of mild to aggressive flight).
    speed_tier = rng.choice(np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=float))
    speed_cap = min(cfg.motion.max_speed_m_s, float(speed_tier))

    all_modes = ("figure8", "circle_arc", "line_turn_bursts", "hover_yaw_translate")
    mode = (trajectory_mode_override or cfg.trajectory_family).strip().lower()
    if mode in ("", "mixed"):
        mode = str(rng.choice(np.array(all_modes)))
    elif mode not in all_modes:
        # Fallback keeps pipeline robust for old configs.
        mode = "figure8"

    if mode == "figure8":
        vel = _mode_figure8(rng, n, dt, speed_cap=speed_cap)
    elif mode == "circle_arc":
        vel = _mode_circle_arc(rng, n, dt, speed_cap=speed_cap)
    elif mode == "line_turn_bursts":
        vel = _mode_line_turn_bursts(rng, n, dt, speed_cap=speed_cap)
    else:
        vel = _mode_hover_yaw_translate(rng, n, dt, speed_cap=speed_cap)

    pos, vel = _integrate_and_limit_speed(vel, dt, max_speed=speed_cap)
    pos[:, 2] -= np.mean(pos[:, 2])
    z_center = rng.uniform(cfg.motion.z_min_m, cfg.motion.z_max_m)
    pos[:, 2] += z_center
    pos[:, 2] = np.clip(pos[:, 2], cfg.motion.z_min_m, cfg.motion.z_max_m)

    yaw_track = _yaw_from_velocity(vel[:, 0], vel[:, 1])
    yaw_follow = np.convolve(yaw_track, np.ones(31, dtype=float) / 31.0, mode="same")
    yaw_const = np.full(n, float(rng.uniform(-np.pi, np.pi)))
    if rng.random() < 0.5:
        yaw = yaw_follow
    else:
        yaw = yaw_const + np.cumsum(
            _bounded_sine(rng, n, dt, amp=0.35 * max_yaw_rate, fmin=0.02, fmax=0.08) * dt
        )

    roll = np.clip(_bounded_sine(rng, n, dt, amp=0.6 * max_roll, fmin=0.06, fmax=0.24), -max_roll, max_roll)
    pitch = np.clip(_bounded_sine(rng, n, dt, amp=0.6 * max_pitch, fmin=0.06, fmax=0.24), -max_pitch, max_pitch)

    quats = np.stack([euler_to_quat_xyzw(roll[i], pitch[i], yaw[i]) for i in range(n)], axis=0)
    return Trajectory(
        timestamps=t,
        positions_w=pos,
        quats_xyzw=quats,
        mode=mode,
        speed_tier_m_s=float(speed_tier),
    )
