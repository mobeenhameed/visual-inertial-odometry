"""Sequence generation pipeline (trajectory + IMU + image placeholders/render hooks)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Iterable

import numpy as np

from .config import DatasetConfig, load_config, save_config
from .imu import synthesize_imu
from .io_utils import ensure_dir, write_camera_json, write_imu_csv, write_poses_csv
from .trajectory import generate_trajectory


TRAJECTORY_MODES = ("figure8", "circle_arc", "line_turn_bursts", "hover_yaw_translate")


def _slugify(text: str, max_len: int = 48) -> str:
    keep = []
    for ch in text.lower():
        if ch.isalnum():
            keep.append(ch)
        elif ch in ("-", "_"):
            keep.append(ch)
        else:
            keep.append("_")
    slug = "".join(keep).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug[:max_len] if slug else "unknown"


def _discover_textures(texture_glob: str, output_root: Path) -> list[Path]:
    # Search relative to output root's parent first (e.g., Code/), then cwd fallback.
    base = output_root.parent
    hits = sorted(base.glob(texture_glob))
    if hits:
        return [p.resolve() for p in hits]
    return [p.resolve() for p in sorted(Path(".").glob(texture_glob))]


def _texture_resolution_scale(path: Path) -> float:
    """Return a tiling-scale multiplier so low-res textures match the visual density of 4K ones.

    The pipeline's texture_scale range was tuned for ~4096 px images.  For a texture
    with a smaller natural resolution the same scale value means each texel covers more
    render pixels, producing visible pixelation.  Multiplying the scale by
    ``4096 / max_dim`` makes the texture tile proportionally more often so individual
    texels stay sub-pixel in the final render.  The result is capped at 8× to avoid
    excessive repetition.
    """
    _REFERENCE_PX = 4096.0
    try:
        from PIL import Image  # soft dependency; only needed at generation time

        with Image.open(path) as img:
            max_dim = float(max(img.width, img.height))
    except Exception:
        return 1.0
    if max_dim <= 0:
        return 1.0
    return min(_REFERENCE_PX / max_dim, 8.0)


def _write_blender_pose_json(
    path: Path,
    timestamps: np.ndarray,
    positions: np.ndarray,
    quats_xyzw: np.ndarray,
    scene_payload: dict,
) -> None:
    payload = {
        "timestamps_s": timestamps.tolist(),
        "positions_w": positions.tolist(),
        "quats_xyzw": quats_xyzw.tolist(),
        "scene": scene_payload,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)


def _make_placeholder_images(images_dir: Path, camera_indices: Iterable[int], width: int, height: int) -> None:
    # Store tiny deterministic PGM files as placeholders when Blender render is skipped.
    for idx in camera_indices:
        out = images_dir / f"{idx:06d}.pgm"
        ramp = np.linspace(0, 255, num=width, dtype=np.uint8)
        frame = np.tile(ramp[None, :], (height, 1))
        frame = np.roll(frame, idx % width, axis=1)
        with out.open("wb") as f:
            f.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
            f.write(frame.tobytes())


def _render_with_blender(sequence_dir: Path, blender_exe: str, script_path: Path, width: int, height: int) -> None:
    sequence_dir = sequence_dir.resolve()
    script_path = script_path.resolve()
    poses_json = sequence_dir / "poses_render.json"
    cmd = [
        blender_exe,
        "--background",
        "--python",
        str(script_path),
        "--",
        "--sequence_dir",
        str(sequence_dir),
        "--width",
        str(width),
        "--height",
        str(height),
    ]
    subprocess.run(cmd, check=True)
    if poses_json.exists():
        poses_json.unlink()


def _next_seq_idx(output_root: Path) -> int:
    """Return the first seq_idx not yet used by any existing sequence directory."""
    max_idx = -1
    if output_root.exists():
        for d in output_root.iterdir():
            if d.is_dir() and d.name.startswith("sequence_"):
                parts = d.name.split("_")
                if len(parts) >= 2:
                    try:
                        max_idx = max(max_idx, int(parts[1]))
                    except ValueError:
                        pass
    return max_idx + 1


def _build_generation_plan(
    cfg: DatasetConfig,
    texture_candidates: list[Path],
    mode: str,
    specific_trajectory: str,
    specific_texture: str,
    seq_idx_start: int = 0,
) -> list[dict]:
    plan: list[dict] = []
    mode = mode.lower()
    if mode not in {"default", "all_trajectories_same_texture", "all_trajectories_all_textures", "single_specific"}:
        raise ValueError(
            "generation_mode must be one of: default, all_trajectories_same_texture, "
            "all_trajectories_all_textures, single_specific"
        )

    if mode == "default":
        for seq_idx in range(cfg.num_sequences):
            plan.append({"seq_idx": seq_idx, "trajectory_mode": "", "texture_index": -1})
        return plan

    if mode == "single_specific":
        if not specific_trajectory:
            raise ValueError("single_specific mode requires --specific_trajectory")
        if specific_trajectory not in TRAJECTORY_MODES:
            raise ValueError(f"specific_trajectory must be one of {TRAJECTORY_MODES}")
        texture_index = -1
        if specific_texture:
            matched = [i for i, p in enumerate(texture_candidates) if p.name == specific_texture or str(p) == specific_texture]
            if not matched:
                raise ValueError(f"specific_texture not found in candidates: {specific_texture}")
            texture_index = matched[0]
        plan.append({"seq_idx": seq_idx_start, "trajectory_mode": specific_trajectory, "texture_index": texture_index})
        return plan

    if mode == "all_trajectories_all_textures":
        seq_idx = seq_idx_start
        if texture_candidates:
            for texture_index in range(len(texture_candidates)):
                for traj_mode in TRAJECTORY_MODES:
                    plan.append(
                        {
                            "seq_idx": seq_idx,
                            "trajectory_mode": traj_mode,
                            "texture_index": texture_index,
                        }
                    )
                    seq_idx += 1
        else:
            for traj_mode in TRAJECTORY_MODES:
                plan.append({"seq_idx": seq_idx, "trajectory_mode": traj_mode, "texture_index": -1})
                seq_idx += 1
        return plan

    # all_trajectories_same_texture
    texture_index = -1
    if specific_texture:
        matched = [i for i, p in enumerate(texture_candidates) if p.name == specific_texture or str(p) == specific_texture]
        if not matched:
            raise ValueError(f"specific_texture not found in candidates: {specific_texture}")
        texture_index = matched[0]
    for offset, traj_mode in enumerate(TRAJECTORY_MODES):
        plan.append({"seq_idx": seq_idx_start + offset, "trajectory_mode": traj_mode, "texture_index": texture_index})
    return plan


def generate_sequences(
    cfg: DatasetConfig,
    output_root: Path,
    use_blender: bool = False,
    blender_exe: str = "blender",
    generation_mode: str = "default",
    specific_trajectory: str = "",
    specific_texture: str = "",
) -> None:
    output_root = ensure_dir(output_root).resolve()
    save_config(output_root / "config_used.json", cfg)
    script_path = (Path(__file__).parent / "scripts" / "blender_render.py").resolve()
    texture_candidates = _discover_textures(cfg.scene.texture_glob, output_root=output_root)

    # For augmentation modes (anything except default) start seq numbering after
    # the highest index already present on disk so new sequences never collide.
    seq_idx_start = 0 if generation_mode == "default" else _next_seq_idx(output_root)
    if generation_mode != "default":
        print(f"[generator] Continuing from seq_idx {seq_idx_start} "
              f"(highest existing + 1).")

    plan = _build_generation_plan(
        cfg=cfg,
        texture_candidates=texture_candidates,
        mode=generation_mode,
        specific_trajectory=specific_trajectory,
        specific_texture=specific_texture,
        seq_idx_start=seq_idx_start,
    )
    sequence_index_path = output_root / "sequence_index.jsonl"
    # Load names of sequences already recorded so we can skip them and append safely.
    existing_sequence_names: set[str] = set()
    if sequence_index_path.exists():
        for _line in sequence_index_path.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line:
                try:
                    existing_sequence_names.add(json.loads(_line)["sequence_name"])
                except Exception:
                    pass

    for item in plan:
        seq_idx = int(item["seq_idx"])
        seq_seed = cfg.random_seed + seq_idx
        rng = np.random.default_rng(seq_seed + 4242)
        forced_mode = str(item["trajectory_mode"])

        traj = generate_trajectory(cfg, seq_seed, trajectory_mode_override=forced_mode if forced_mode else None)
        imu = synthesize_imu(cfg, traj.timestamps, traj.positions_w, traj.quats_xyzw, seed=seq_seed + 10000)

        texture_path = None
        texture_idx = int(item["texture_index"])
        if texture_candidates:
            if texture_idx < 0:
                texture_idx = int(rng.integers(0, len(texture_candidates)))
            texture_path = str(texture_candidates[texture_idx].resolve())
        texture_tag = _slugify(Path(texture_path).stem if texture_path else "procedural")
        seq_name = f"sequence_{seq_idx:04d}_{traj.mode}_{texture_tag}"

        if seq_name in existing_sequence_names:
            print(f"[generator] Skipping already-existing sequence: {seq_name}")
            continue

        seq_dir = ensure_dir(output_root / seq_name)
        images_dir = ensure_dir(seq_dir / "images")

        # Adjust tiling scale for textures whose natural resolution differs from 4 K.
        res_scale = _texture_resolution_scale(Path(texture_path)) if texture_path else 1.0

        write_poses_csv(seq_dir / "poses.csv", traj.timestamps, traj.positions_w, traj.quats_xyzw)
        write_imu_csv(seq_dir / "imu.csv", imu.timestamps, imu.gyro_rad_s, imu.accel_m_s2)
        write_camera_json(
            seq_dir / "camera.json",
            {
                "width": cfg.camera.width,
                "height": cfg.camera.height,
                "K": [[cfg.camera.fx, 0.0, cfg.camera.cx], [0.0, cfg.camera.fy, cfg.camera.cy], [0.0, 0.0, 1.0]],
                "distortion": cfg.camera.distortion,
                "frame_skip": cfg.camera.frame_skip,
            },
        )

        camera_indices = list(range(0, len(traj.timestamps), cfg.camera.frame_skip))
        scene_payload = {
            "sequence_seed": int(seq_seed),
            "plane_size_m": float(cfg.scene.plane_size_m),
            "texture_path": texture_path,
            "texture_scale": float(rng.uniform(
                cfg.scene.texture_scale_min * res_scale,
                cfg.scene.texture_scale_max * res_scale,
            )),
            "texture_rotation_rad": float(rng.uniform(0.0, 2.0 * np.pi)),
            "texture_offset_xy": [float(rng.uniform(-5.0, 5.0)), float(rng.uniform(-5.0, 5.0))],
            "sun_energy": float(rng.uniform(2.2, 4.5)),
            "world_strength": float(rng.uniform(0.7, 1.6)),
        }
        sequence_meta = {
            "sequence_name": seq_name,
            "sequence_seed": int(seq_seed),
            "trajectory_mode": traj.mode,
            "speed_tier_m_s": float(traj.speed_tier_m_s),
            "texture_path": texture_path,
            "texture_tag": texture_tag,
            "camera_frame_skip": int(cfg.camera.frame_skip),
            "num_imu_samples": int(len(traj.timestamps)),
            "num_camera_samples": int(len(camera_indices)),
        }
        (seq_dir / "metadata.json").write_text(json.dumps(sequence_meta, indent=2), encoding="utf-8")
        with sequence_index_path.open("a", encoding="utf-8") as idxf:
            idxf.write(json.dumps(sequence_meta) + "\n")

        _write_blender_pose_json(
            seq_dir / "poses_render.json",
            traj.timestamps,
            traj.positions_w,
            traj.quats_xyzw,
            scene_payload=scene_payload,
        )
        if use_blender:
            _render_with_blender(seq_dir, blender_exe=blender_exe, script_path=script_path, width=cfg.camera.width, height=cfg.camera.height)
        else:
            _make_placeholder_images(images_dir, camera_indices, cfg.camera.width, cfg.camera.height)


def _default_config(path: Path) -> None:
    save_config(path, DatasetConfig())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic data for Phase 2 deep VIO.")
    parser.add_argument("--config", type=str, default="", help="Path to config JSON.")
    parser.add_argument("--output", type=str, default="", help="Override output root.")
    parser.add_argument("--write_default_config", type=str, default="", help="Write default config JSON then exit.")
    parser.add_argument("--use_blender", action="store_true", help="Render frames through Blender.")
    parser.add_argument("--blender_exe", type=str, default="blender", help="Blender executable path.")
    parser.add_argument(
        "--generation_mode",
        type=str,
        default="default",
        choices=["default", "all_trajectories_same_texture", "all_trajectories_all_textures", "single_specific"],
        help=(
            "default: use cfg.num_sequences; "
            "all_trajectories_same_texture: one run per trajectory mode with one texture; "
            "all_trajectories_all_textures: full trajectory x texture grid; "
            "single_specific: one chosen trajectory."
        ),
    )
    parser.add_argument(
        "--specific_trajectory",
        type=str,
        default="",
        choices=["", "figure8", "circle_arc", "line_turn_bursts", "hover_yaw_translate"],
        help="Required with single_specific; optional override for other modes.",
    )
    parser.add_argument(
        "--specific_texture",
        type=str,
        default="",
        help="Optional texture file name or absolute path. If empty, sample randomly.",
    )
    args = parser.parse_args()

    if args.write_default_config:
        _default_config(Path(args.write_default_config))
        return

    cfg = load_config(args.config) if args.config else DatasetConfig()
    out = Path(args.output) if args.output else Path(cfg.output_root)
    generate_sequences(
        cfg,
        out,
        use_blender=args.use_blender,
        blender_exe=args.blender_exe,
        generation_mode=args.generation_mode,
        specific_trajectory=args.specific_trajectory,
        specific_texture=args.specific_texture,
    )


if __name__ == "__main__":
    main()
