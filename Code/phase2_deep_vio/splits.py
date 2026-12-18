"""Deterministic sequence-level train/val/test split generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from .config import DatasetConfig, load_config


def make_splits(dataset_root: Path, cfg: DatasetConfig) -> dict[str, list[str]]:
    seqs = sorted(
        [
            p.name
            for p in dataset_root.iterdir()
            if p.is_dir() and (p / "poses.csv").exists() and (p / "imu.csv").exists() and (p / "images").is_dir()
        ]
    )
    rng = random.Random(cfg.random_seed)
    rng.shuffle(seqs)

    n = len(seqs)
    n_train = int(n * cfg.split.train)
    n_val = int(n * cfg.split.val)
    n_test = n - n_train - n_val

    train = seqs[:n_train]
    val = seqs[n_train : n_train + n_val]
    test = seqs[n_train + n_val : n_train + n_val + n_test]
    return {"train": train, "val": val, "test": test}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic sequence splits.")
    parser.add_argument("--dataset_root", required=True, type=str)
    parser.add_argument("--config", default="", type=str)
    parser.add_argument("--output_json", required=True, type=str)
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else DatasetConfig()
    splits = make_splits(Path(args.dataset_root), cfg)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(json.dumps(splits, indent=2))


if __name__ == "__main__":
    main()
