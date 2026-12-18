"""Evaluate checkpoints: dead-reckoning, RMSE ATE (Umeyama), trajectory plots."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# Allow `python Phase2/evaluate.py` from `Code/`
_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from phase2_deep_vio.evaluation import integrate_relative_poses, save_trajectory_png

from Phase2.config import Config
from Phase2.dataset import VIODataset, ensure_imu_stats
from Phase2.models import build_model
from Phase2.utils_pose import rmse_ate, rotvec_to_quat_xyzw


def load_checkpoint(path: Path, device: torch.device) -> tuple[str, dict]:
    # PyTorch 2.6+ defaults weights_only=True; checkpoints include full dict with Path, etc.
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    kind = ckpt.get("model_kind", "")
    state = ckpt["model_state"]
    return kind, state


def poses_xyz_by_row_index(sequence_dir: Path) -> np.ndarray:
    """poses.csv rows aligned with timestep index (same as IMU rows)."""
    path = sequence_dir / "poses.csv"
    xyz = []
    with path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            xyz.append([float(row["tx"]), float(row["ty"]), float(row["tz"])])
    return np.asarray(xyz, dtype=np.float64)


def frame_indices_for_chain(samples: list[dict]) -> list[int]:
    if not samples:
        return []
    out = [int(Path(samples[0]["img0"]).stem)]
    for s in samples:
        out.append(int(Path(s["img1"]).stem))
    return out


def predict_sequence(
    model: torch.nn.Module,
    model_kind: str,
    ds: VIODataset,
    indices: list[int],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Return (N, 6) predicted pose rows in same order as indices."""
    sub = Subset(ds, indices)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=0)
    preds: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            im0 = batch["img0"].to(device)
            im1 = batch["img1"].to(device)
            imu = batch["imu"].to(device)
            if model_kind == "imu":
                p = model(None, None, imu)
            else:
                p = model(im0, im1, imu)
            preds.append(p.cpu().numpy())
    if not preds:
        return np.zeros((0, 6), dtype=np.float64)
    return np.vstack(preds)


def pred_to_csv_rows(preds: np.ndarray, samples: list[dict]) -> list[dict[str, float]]:
    rows = []
    for i, s in enumerate(samples):
        dtx, dty, dtz = preds[i, 0], preds[i, 1], preds[i, 2]
        q = rotvec_to_quat_xyzw(preds[i, 3:6])
        rows.append(
            {
                "timestamp_s": float(s["t1"]),
                "dtx": float(dtx),
                "dty": float(dty),
                "dtz": float(dtz),
                "dqx": float(q[0]),
                "dqy": float(q[1]),
                "dqz": float(q[2]),
                "dqw": float(q[3]),
            }
        )
    return rows


def integrate_from_preds(preds: np.ndarray, samples: list[dict]) -> np.ndarray:
    """Return (N+1, 3) positions from dead-reckoning."""
    rows = pred_to_csv_rows(preds, samples)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["timestamp_s", "dtx", "dty", "dtz", "dqx", "dqy", "dqz", "dqw"],
        )
        w.writeheader()
        w.writerows(rows)
        tmp = Path(f.name)
    try:
        _, pos, _ = integrate_relative_poses(tmp)
        return pos
    finally:
        tmp.unlink(missing_ok=True)


def ground_truth_positions(sequence_dir: Path, samples: list[dict]) -> np.ndarray:
    xyz_all = poses_xyz_by_row_index(sequence_dir)
    fi = frame_indices_for_chain(samples)
    out = []
    for idx in fi:
        out.append(xyz_all[idx])
    return np.asarray(out, dtype=np.float64)


def sorted_indices_for_sequence(ds: VIODataset, seq_name: str) -> list[int]:
    idxs = [i for i, s in enumerate(ds.samples) if s["sequence"] == seq_name]
    idxs.sort(key=lambda i: (ds.samples[i]["t0"], int(Path(ds.samples[i]["img0"]).stem)))
    return idxs


def evaluate_models(
    cfg: Config,
    device: torch.device,
    *,
    max_sequences: int | None = None,
    skip_3d_plot: bool = False,
) -> None:
    mean, std = ensure_imu_stats(cfg)
    test_jsonl = cfg.processed_dir / "test.jsonl"
    ds = VIODataset(
        test_jsonl,
        cfg.data_root,
        img_size=cfg.img_size,
        use_imagenet_norm=cfg.use_imagenet_norm,
        imu_mean=mean,
        imu_std=std,
        augment=False,
    )

    splits_path = cfg.processed_dir / "splits.json"
    test_seqs: list[str] = json.loads(splits_path.read_text(encoding="utf-8"))["test"]
    if max_sequences is not None and max_sequences > 0:
        test_seqs = test_seqs[:max_sequences]
        print(f"Evaluating first {len(test_seqs)} test sequence(s): {test_seqs}", flush=True)

    bs = cfg.eval_batch_size
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    results_ate: dict[str, dict[str, float]] = {"vision": {}, "imu": {}, "fusion": {}}

    models: dict[str, torch.nn.Module] = {}
    kinds: dict[str, str] = {}
    for name in ("vision", "imu", "fusion"):
        ck = cfg.checkpoint_dir / f"best_{name}.pt"
        if not ck.is_file():
            print(f"Warning: missing checkpoint {ck}, skipping {name}")
            continue
        k, state = load_checkpoint(ck, device)
        kinds[name] = k
        m = build_model(k, cfg).to(device)
        m.load_state_dict(state)
        m.eval()
        models[name] = m

    if not models:
        raise FileNotFoundError(f"No checkpoints under {cfg.checkpoint_dir}")

    for seq in test_seqs:
        idxs = sorted_indices_for_sequence(ds, seq)
        if not idxs:
            print(f"No test samples for {seq}")
            continue
        samples = [ds.samples[i] for i in idxs]
        seq_dir = cfg.data_root / seq
        gt_xyz = ground_truth_positions(seq_dir, samples)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        ax_xy = axes[0]
        ax_z = axes[1]

        colors = {"vision": "#0d47a1", "imu": "#2e7d32", "fusion": "#6a1b9a"}
        first_preds: np.ndarray | None = None
        first_name: str | None = None
        for name, model in models.items():
            preds = predict_sequence(model, kinds[name], ds, idxs, device, batch_size=bs)
            if first_preds is None:
                first_preds, first_name = preds, name
            pred_xyz = integrate_from_preds(preds, samples)
            ate = rmse_ate(pred_xyz, gt_xyz, with_scale=False)
            results_ate[name][seq] = ate
            label = f"{name} (ATE={ate:.4f}m)"
            ax_xy.plot(pred_xyz[:, 0], pred_xyz[:, 1], color=colors.get(name, "#333"), linewidth=1.2, label=label)
            steps = np.arange(len(pred_xyz))
            ax_z.plot(steps, pred_xyz[:, 2], color=colors.get(name, "#333"), linewidth=1.0, alpha=0.9)

        ax_xy.plot(gt_xyz[:, 0], gt_xyz[:, 1], color="#f06292", linewidth=1.4, label="GT")
        ax_xy.set_xlabel("x (m)")
        ax_xy.set_ylabel("y (m)")
        ax_xy.set_title(f"Top-down: {seq}")
        ax_xy.legend(loc="best", fontsize=8)
        ax_xy.axis("equal")
        ax_z.plot(np.arange(len(gt_xyz)), gt_xyz[:, 2], color="#f06292", linewidth=1.4, label="GT z")
        ax_z.set_xlabel("step")
        ax_z.set_ylabel("z (m)")
        ax_z.set_title("Altitude vs step")
        ax_z.legend(loc="best", fontsize=8)
        fig.tight_layout()
        out_png = cfg.output_dir / f"trajectory_{seq}.png"
        fig.savefig(out_png, dpi=160)
        plt.close(fig)
        print(f"Saved {out_png}", flush=True)

        if not skip_3d_plot and first_preds is not None and first_name is not None:
            png_3d = cfg.output_dir / f"trajectory_3d_{seq}.png"
            pred_xyz = integrate_from_preds(first_preds, samples)
            save_trajectory_png(png_3d, pred_xyz, gt_xyz, title=f"{seq} ({first_name})")
            print(f"Saved {png_3d}", flush=True)

    # Summary table (only sequences that were evaluated)
    lines = ["Model,sequence,rmse_ate_m"]
    seq_evaluated = [s for s in test_seqs if any(s in results_ate[n] for n in models)]
    for name in models:
        for seq in seq_evaluated:
            if seq in results_ate[name]:
                lines.append(f"{name},{seq},{results_ate[name][seq]:.6f}")
    summary_path = cfg.output_dir / "ate_summary.csv"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Mean RMSE ATE over test sequences ===")
    for name in models:
        vals = list(results_ate[name].values())
        if vals:
            print(f"  {name}: mean={np.mean(vals):.6f} m  (n={len(vals)})")
    print(f"Wrote {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Deep VIO checkpoints.")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--max_sequences",
        type=int,
        default=0,
        help="If >0, only evaluate the first N test sequences (faster smoke run).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Inference batch size (default: config.eval_batch_size).",
    )
    parser.add_argument(
        "--skip_3d",
        action="store_true",
        help="Skip trajectory_3d_*.png (saves a bit of I/O).",
    )
    args = parser.parse_args()

    cfg = Config()
    if args.data_root:
        cfg.data_root = Path(args.data_root)
        cfg.processed_dir = cfg.data_root / "processed"
    if args.batch_size is not None:
        cfg.eval_batch_size = args.batch_size
    device_s = args.device or cfg.device
    device = torch.device(device_s if torch.cuda.is_available() or device_s == "cpu" else "cpu")
    if device_s == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    mx = args.max_sequences if args.max_sequences and args.max_sequences > 0 else None
    evaluate_models(cfg, device, max_sequences=mx, skip_3d_plot=args.skip_3d)


if __name__ == "__main__":
    main()
