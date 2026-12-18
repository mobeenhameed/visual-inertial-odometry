"""Train vision-only, IMU-only, or fusion relative-pose models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

# Allow `python Phase2/train.py` from `Code/` directory
_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from Phase2.config import Config
from Phase2.dataset import VIODataset, ensure_imu_stats
from Phase2.models import build_model


def _rotvec_to_rotmat(rv: torch.Tensor) -> torch.Tensor:
    """Batch Rodrigues formula. rv: (B, 3) -> (B, 3, 3)."""
    angles = rv.norm(dim=-1, keepdim=True).clamp(min=1e-7)  # (B, 1)
    axes = rv / angles  # (B, 3)
    # Skew-symmetric matrices for each axis vector
    z = torch.zeros(rv.shape[0], device=rv.device, dtype=rv.dtype)
    K = torch.stack(
        [
             z,         -axes[:, 2],  axes[:, 1],
             axes[:, 2],  z,         -axes[:, 0],
            -axes[:, 1],  axes[:, 0],  z,
        ],
        dim=-1,
    ).reshape(-1, 3, 3)
    I = torch.eye(3, device=rv.device, dtype=rv.dtype).unsqueeze(0)
    sin_a = angles.sin().unsqueeze(-1)   # (B, 1, 1)
    cos_a = angles.cos().unsqueeze(-1)   # (B, 1, 1)
    return I + sin_a * K + (1.0 - cos_a) * (K @ K)


def _geodesic_per_sample(rv_pred: torch.Tensor, rv_gt: torch.Tensor) -> torch.Tensor:
    """Per-sample geodesic angle in radians. Returns shape (B,)."""
    R_pred = _rotvec_to_rotmat(rv_pred)
    R_gt = _rotvec_to_rotmat(rv_gt)
    R_rel = R_pred.transpose(-1, -2) @ R_gt
    trace = R_rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    # clamp avoids nan from floating-point noise at trace == 3 or trace == -1
    cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return cos_theta.acos()  # (B,)


def geodesic_rotation_loss(rv_pred: torch.Tensor, rv_gt: torch.Tensor) -> torch.Tensor:
    """Mean geodesic angle (radians) between predicted and ground-truth rotations."""
    return _geodesic_per_sample(rv_pred, rv_gt).mean()


def pose_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    log_sigma_sq_t: torch.Tensor,
    log_sigma_sq_r: torch.Tensor,
) -> torch.Tensor:
    """Homoscedastic uncertainty loss with speed-adaptive sample weighting.

    Per-sample component losses are first uncertainty-weighted (Kendall & Gal,
    CVPR 2018) then re-weighted by the GT translation magnitude so dynamic
    (moving) frames dominate over near-zero hovering samples:

        per_sample = 0.5*(exp(-s_t)*lt + s_t + exp(-s_r)*lr + s_r)
        weight     = ||Δt_gt|| / mean(||Δt_gt||)   (mean ≈ 1 by construction)
        L          = mean(per_sample * weight)

    clamping ||Δt_gt|| from below at 1 mm prevents hovering samples from being
    zeroed out entirely — they still contribute a small signal.  Dividing by
    the batch mean keeps the loss magnitude stable regardless of data mix.
    """
    # Per-sample component losses — shape (B,)
    lt = F.mse_loss(pred[:, :3], gt[:, :3], reduction="none").mean(dim=1)
    lr = _geodesic_per_sample(pred[:, 3:], gt[:, 3:])

    # Uncertainty weighting (scalar parameters broadcast over batch)
    s_t = log_sigma_sq_t.clamp(-10.0, 10.0)
    s_r = log_sigma_sq_r.clamp(-10.0, 10.0)
    per_sample = 0.5 * (torch.exp(-s_t) * lt + s_t + torch.exp(-s_r) * lr + s_r)  # (B,)

    # Speed-adaptive weighting.
    # clamp(min=1e-3): hovering samples get at least weight proportional to 1 mm
    # / mean → keeps absolute loss scale constant across variable-speed batches.
    speed = gt[:, :3].norm(dim=1).clamp(min=1e-3)    # (B,)  metres
    weight = speed / speed.mean().clamp(min=1e-8)     # (B,)  mean ≈ 1

    return (per_sample * weight).mean()


def train_epoch(
    model, loader, opt, device, model_kind: str, scaler: GradScaler, grad_clip_norm: float = 5.0
) -> float:
    model.train()
    total = 0.0
    n = 0
    use_amp = device == "cuda"
    for batch in loader:
        img0 = batch["img0"].to(device, non_blocking=True)
        img1 = batch["img1"].to(device, non_blocking=True)
        imu = batch["imu"].to(device, non_blocking=True)
        gt = batch["pose"].to(device, non_blocking=True)
        opt.zero_grad()
        with autocast("cuda", enabled=use_amp):
            if model_kind == "imu":
                pred = model(None, None, imu)
            else:
                pred = model(img0, img1, imu)
            loss = pose_loss(pred, gt, model.log_sigma_sq_t, model.log_sigma_sq_r)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        scaler.step(opt)
        scaler.update()
        total += loss.item() * imu.size(0)
        n += imu.size(0)
    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, device, model_kind: str) -> float:
    model.eval()
    total = 0.0
    n = 0
    use_amp = device == "cuda"
    for batch in loader:
        img0 = batch["img0"].to(device, non_blocking=True)
        img1 = batch["img1"].to(device, non_blocking=True)
        imu = batch["imu"].to(device, non_blocking=True)
        gt = batch["pose"].to(device, non_blocking=True)
        with autocast("cuda", enabled=use_amp):
            if model_kind == "imu":
                pred = model(None, None, imu)
            else:
                pred = model(img0, img1, imu)
            loss = pose_loss(pred, gt, model.log_sigma_sq_t, model.log_sigma_sq_r)
        total += loss.item() * imu.size(0)
        n += imu.size(0)
    return total / max(n, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Deep VIO pose models.")
    parser.add_argument("--model", required=True, choices=["vision", "imu", "fusion"])
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader worker processes (0=main thread).")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="If >0, use only the first N samples per train/val split (fast debug).",
    )
    args = parser.parse_args()

    cfg = Config()
    if args.data_root:
        cfg.data_root = Path(args.data_root)
        cfg.processed_dir = cfg.data_root / "processed"
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.device:
        cfg.device = args.device
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers

    device = cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("CUDA not available, using CPU.")

    mean, std = ensure_imu_stats(cfg)

    train_ds = VIODataset(
        cfg.processed_dir / "train.jsonl",
        cfg.data_root,
        img_size=cfg.img_size,
        use_imagenet_norm=cfg.use_imagenet_norm,
        imu_mean=mean,
        imu_std=std,
        augment=False,
    )
    val_ds = VIODataset(
        cfg.processed_dir / "val.jsonl",
        cfg.data_root,
        img_size=cfg.img_size,
        use_imagenet_norm=cfg.use_imagenet_norm,
        imu_mean=mean,
        imu_std=std,
        augment=False,
    )

    if args.max_samples and args.max_samples > 0:
        train_ds.samples = train_ds.samples[: args.max_samples]
        n_val = min(args.max_samples, len(val_ds.samples))
        val_ds.samples = val_ds.samples[:n_val]
        print(f"Debug: using max_samples={args.max_samples} (train={len(train_ds)}, val={len(val_ds)})")

    use_workers = cfg.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device == "cuda",
        persistent_workers=use_workers,
        prefetch_factor=2 if use_workers else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device == "cuda",
        persistent_workers=use_workers,
        prefetch_factor=2 if use_workers else None,
    )

    model = build_model(args.model, cfg).to(device)
    scaler = GradScaler("cuda", enabled=(device == "cuda"))
    opt = Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(
        opt,
        mode="min",
        patience=cfg.scheduler_patience,
        factor=cfg.scheduler_factor,
    )

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = cfg.checkpoint_dir / f"best_{args.model}.pt"
    best_val = float("inf")
    stale = 0

    for epoch in tqdm(range(1, cfg.epochs + 1), unit='epoch'):
        tr = train_epoch(model, train_loader, opt, device, args.model, scaler, cfg.grad_clip_norm)
        va = validate(model, val_loader, device, args.model)
        scheduler.step(va)
        sigma_t = float(torch.exp(0.5 * model.log_sigma_sq_t).item())
        sigma_r = float(torch.exp(0.5 * model.log_sigma_sq_r).item())
        print(
            f"Epoch {epoch:03d}  train={tr:.6f}  val={va:.6f}"
            f"  σ_t={sigma_t:.4f}  σ_r={sigma_r:.4f}"
        )

        if va < best_val:
            best_val = va
            stale = 0
            torch.save(
                {
                    "model_kind": args.model,
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "epoch": epoch,
                    "val_loss": va,
                    "sigma_t": sigma_t,
                    "sigma_r": sigma_r,
                },
                best_path,
            )
            print(f"  saved checkpoint -> {best_path}")
        else:
            stale += 1
            if stale >= cfg.early_stop_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"Done. Best val_loss={best_val:.6f}")


if __name__ == "__main__":
    main()
