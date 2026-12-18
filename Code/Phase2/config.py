"""Hyperparameters and paths for Deep VIO Phase 2."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Paths (default relative to repo Code/ folder)
    data_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "phase2_data_v2")
    processed_dir: Path | None = None  # defaults to data_root / "processed"
    output_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "outputs")
    checkpoint_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "checkpoints")
    imu_stats_path: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "imu_stats.npz")

    # Data
    img_size: int = 224
    use_imagenet_norm: bool = True

    # Model
    vision_pretrained: bool = True
    gru_hidden: int = 128
    gru_layers: int = 2
    fusion_embed_dim: int = 256  # common projection dim for cross-attention fusion
    fusion_num_heads: int = 4    # attention heads (must divide fusion_embed_dim evenly)

    # Training
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 100
    early_stop_patience: int = 15
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    num_workers: int = 0         # Override via --num_workers; keep 0 on Windows
    grad_clip_norm: float = 5.0  # max gradient norm; prevents GRU exploding gradients

    # Evaluation
    device: str = "cuda"
    eval_batch_size: int = 64

    def __post_init__(self) -> None:
        if self.processed_dir is None:
            self.processed_dir = self.data_root / "processed"
