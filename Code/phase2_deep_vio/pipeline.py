"""End-to-end orchestration for Phase 2 synthetic data generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DatasetConfig, load_config
from .generator import generate_sequences
from .packer import pack_dataset
from .qc import run_qc
from .splits import make_splits


def run_pipeline(
    cfg: DatasetConfig,
    output_root: Path,
    use_blender: bool = False,
    blender_exe: str = "blender",
    generation_mode: str = "default",
    specific_trajectory: str = "",
    specific_texture: str = "",
) -> None:
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    generate_sequences(
        cfg,
        output_root=output_root,
        use_blender=use_blender,
        blender_exe=blender_exe,
        generation_mode=generation_mode,
        specific_trajectory=specific_trajectory,
        specific_texture=specific_texture,
    )

    processed_dir = output_root / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    all_jsonl = processed_dir / "all_samples.jsonl"
    pack_dataset(output_root, frame_skip=cfg.camera.frame_skip, output_jsonl=all_jsonl)

    split_payload = make_splits(output_root, cfg)
    (processed_dir / "splits.json").write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    # Materialize split-specific manifests for easy dataloader wiring.
    lines = all_jsonl.read_text(encoding="utf-8").splitlines()
    for split_name, seq_list in split_payload.items():
        out = processed_dir / f"{split_name}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for ln in lines:
                if any(f"\"sequence\": \"{s}\"" in ln for s in seq_list):
                    f.write(ln + "\n")

    report = run_qc(output_root, cfg)
    (processed_dir / "qc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Phase 2 deep VIO data generation pipeline.")
    parser.add_argument("--config", type=str, default="", help="Path to config JSON.")
    parser.add_argument("--output", type=str, default="", help="Output root override.")
    parser.add_argument("--use_blender", action="store_true", help="Render with Blender.")
    parser.add_argument("--blender_exe", type=str, default="blender", help="Path to blender executable.")
    parser.add_argument(
        "--generation_mode",
        type=str,
        default="default",
        choices=["default", "all_trajectories_same_texture", "all_trajectories_all_textures", "single_specific"],
        help="Sequence generation policy.",
    )
    parser.add_argument(
        "--specific_trajectory",
        type=str,
        default="",
        choices=["", "figure8", "circle_arc", "line_turn_bursts", "hover_yaw_translate"],
        help="Used with single_specific mode.",
    )
    parser.add_argument(
        "--specific_texture",
        type=str,
        default="",
        help="Optional texture file name or absolute path to lock texture choice.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else DatasetConfig()
    output_root = (Path(args.output) if args.output else Path(cfg.output_root)).resolve()
    run_pipeline(
        cfg,
        output_root,
        use_blender=args.use_blender,
        blender_exe=args.blender_exe,
        generation_mode=args.generation_mode,
        specific_trajectory=args.specific_trajectory,
        specific_texture=args.specific_texture,
    )


if __name__ == "__main__":
    main()
