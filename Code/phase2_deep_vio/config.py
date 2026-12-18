"""Configuration types for synthetic deep VIO data generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fx: float = 420.0
    fy: float = 420.0
    cx: float = 320.0
    cy: float = 240.0
    distortion: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    frame_skip: int = 10


@dataclass
class RateConfig:
    imu_hz: int = 1000
    duration_s: float = 8.0

    @property
    def dt(self) -> float:
        return 1.0 / float(self.imu_hz)


@dataclass
class MotionLimits:
    max_roll_deg: float = 45.0
    max_pitch_deg: float = 45.0
    max_yaw_rate_deg_s: float = 220.0
    max_speed_m_s: float = 6.0
    max_acc_m_s2: float = 12.0
    z_min_m: float = 2.0
    z_max_m: float = 8.0


@dataclass
class IMUNoiseConfig:
    gyro_noise_std: float = 0.005
    accel_noise_std: float = 0.08
    gyro_bias_rw_std: float = 0.0001
    accel_bias_rw_std: float = 0.002
    gravity_m_s2: float = 9.81
    use_bias_random_walk: bool = True


@dataclass
class SceneConfig:
    plane_size_m: float = 300.0
    texture_glob: str = "textures/*.jpg"
    texture_scale_min: float = 0.04
    texture_scale_max: float = 0.20
    avoid_plane_edge_margin_m: float = 60.0
    render_engine: str = "BLENDER_EEVEE"
    render_samples: int = 1


@dataclass
class SplitConfig:
    train: float = 0.7
    val: float = 0.15
    test: float = 0.15


@dataclass
class DatasetConfig:
    output_root: str = "./Code/phase2_data"
    num_sequences: int = 48
    random_seed: int = 7
    trajectory_family: str = "mixed"
    camera: CameraConfig = field(default_factory=CameraConfig)
    rates: RateConfig = field(default_factory=RateConfig)
    motion: MotionLimits = field(default_factory=MotionLimits)
    imu: IMUNoiseConfig = field(default_factory=IMUNoiseConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    split: SplitConfig = field(default_factory=SplitConfig)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "DatasetConfig":
        return DatasetConfig(
            output_root=data.get("output_root", "phase2_data"),
            num_sequences=int(data.get("num_sequences", 48)),
            random_seed=int(data.get("random_seed", 7)),
            trajectory_family=data.get("trajectory_family", "mixed"),
            camera=CameraConfig(**data.get("camera", {})),
            rates=RateConfig(**data.get("rates", {})),
            motion=MotionLimits(**data.get("motion", {})),
            imu=IMUNoiseConfig(**data.get("imu", {})),
            scene=SceneConfig(**data.get("scene", {})),
            split=SplitConfig(**data.get("split", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> DatasetConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return DatasetConfig.from_dict(payload)


def save_config(path: str | Path, cfg: DatasetConfig) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
