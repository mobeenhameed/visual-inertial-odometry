"""PyTorch dataset for Deep VIO frame pairs + IMU windows."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from Phase2.utils_pose import quat_xyzw_to_rotvec


def _resolve_image_path(sample: dict, data_root: Path, key: str) -> Path:
    p = Path(sample[key])
    if p.is_file():
        return p
    seq = sample["sequence"]
    alt = data_root / seq / "images" / p.name
    if alt.is_file():
        return alt
    fb = sample.get("img0_fallback_pgm" if key == "img0" else "img1_fallback_pgm")
    if fb:
        pgm = Path(fb)
        if pgm.is_file():
            return pgm
        alt_pgm = data_root / seq / "images" / pgm.name
        if alt_pgm.is_file():
            return alt_pgm
    raise FileNotFoundError(f"Image not found for {key}: tried {p}, {alt}")


def load_imu_csv(sequence_dir: Path) -> np.ndarray:
    """Return (N, 6) float64 [gx, gy, gz, ax, ay, az]."""
    path = sequence_dir / "imu.csv"
    rows = []
    with path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(
                [
                    float(row["gx"]),
                    float(row["gy"]),
                    float(row["gz"]),
                    float(row["ax"]),
                    float(row["ay"]),
                    float(row["az"]),
                ]
            )
    return np.asarray(rows, dtype=np.float64)


def compute_imu_stats(train_jsonl: Path, data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std per IMU channel over all windows in train split."""
    samples = _load_jsonl(train_jsonl)
    imu_cache: dict[str, np.ndarray] = {}
    all_slices: list[np.ndarray] = []
    for s in samples:
        seq = s["sequence"]
        if seq not in imu_cache:
            imu_cache[seq] = load_imu_csv(data_root / seq)
        imu = imu_cache[seq]
        sl = imu[s["imu_start"] : s["imu_end"]]
        all_slices.append(sl.reshape(-1, 6))
    stacked = np.vstack(all_slices)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def _load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


class VIODataset(Dataset):
    """
    Each item: img0, img1 (3,H,W), imu (T,6), pose_gt (6,) = [tx,ty,tz, rx,ry,rz].
    """

    def __init__(
        self,
        jsonl_path: Path,
        data_root: Path,
        img_size: int = 224,
        use_imagenet_norm: bool = True,
        imu_mean: np.ndarray | None = None,
        imu_std: np.ndarray | None = None,
        augment: bool = False,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.samples = _load_jsonl(Path(jsonl_path))
        self.img_size = img_size
        self.augment = augment

        seq_dirs = {s["sequence"] for s in self.samples}
        self.imu_cache: dict[str, np.ndarray] = {}
        for seq in seq_dirs:
            self.imu_cache[seq] = load_imu_csv(self.data_root / seq)

        if imu_mean is None or imu_std is None:
            raise ValueError("imu_mean and imu_std required (compute from train split first)")
        self.imu_mean = np.asarray(imu_mean, dtype=np.float32).reshape(1, 6)
        self.imu_std = np.asarray(imu_std, dtype=np.float32).reshape(1, 6)

        tlist: list[transforms.Transform] = [
            transforms.Resize((img_size, img_size)),
        ]
        if augment:
            tlist.append(transforms.ColorJitter(brightness=0.2, contrast=0.1))
        tlist.append(transforms.ToTensor())
        if use_imagenet_norm:
            tlist.append(
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            )
        self.transform = transforms.Compose(tlist)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb(self, path: Path) -> Image.Image:
        img = Image.open(path).convert("RGB")
        return img

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        p0 = _resolve_image_path(s, self.data_root, "img0")
        p1 = _resolve_image_path(s, self.data_root, "img1")

        img0 = self.transform(self._load_rgb(p0))
        img1 = self.transform(self._load_rgb(p1))

        imu_full = self.imu_cache[s["sequence"]]
        imu = imu_full[s["imu_start"] : s["imu_end"]].astype(np.float32)
        imu = (imu - self.imu_mean) / self.imu_std

        dt = np.asarray(s["delta_t_body"], dtype=np.float32)
        dq = np.asarray(s["delta_q_xyzw"], dtype=np.float32)
        rv = quat_xyzw_to_rotvec(dq).astype(np.float32)
        pose = np.concatenate([dt, rv], axis=0)

        return {
            "img0": img0,
            "img1": img1,
            "imu": torch.from_numpy(imu),
            "pose": torch.from_numpy(pose),
            "sequence": s["sequence"],
            "t0": float(s["t0"]),
            "t1": float(s["t1"]),
        }


def ensure_imu_stats(config) -> tuple[np.ndarray, np.ndarray]:
    """Load or compute IMU mean/std from train.jsonl."""
    cfg = config
    stats_path = cfg.imu_stats_path
    train_jsonl = cfg.processed_dir / "train.jsonl"
    if stats_path.is_file():
        z = np.load(stats_path)
        return z["mean"], z["std"]
    mean, std = compute_imu_stats(train_jsonl, cfg.data_root)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(stats_path, mean=mean, std=std)
    return mean, std
