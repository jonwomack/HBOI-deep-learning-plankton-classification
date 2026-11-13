#!/usr/bin/env python3
"""Create and distribute the canonical Linnaeus ablation split manifest."""
import argparse
import pickle
import shutil
from pathlib import Path

import numpy as np
from torchvision import datasets

from training.train_dataset_final import build_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--cap", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = datasets.ImageFolder(root=args.dataset)
    targets = np.asarray(dataset.targets, dtype=np.int64)
    split = build_split(targets, dataset.classes, args.cap, args.seed)
    split.update({
        "sample_count": len(targets),
        "class_names": list(dataset.classes),
        "cap": args.cap,
        "seed": args.seed,
    })

    runs_root = Path(args.runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    canonical_path = runs_root / "augmentation_ablation_split_manifest.pkl"
    with canonical_path.open("wb") as handle:
        pickle.dump(split, handle)

    for arm in "ABCD":
        output_dir = runs_root / f"augmentation_ablation_cap{args.cap}_arm_{arm}"
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(canonical_path, output_dir / "split_manifest.pkl")

    print(canonical_path)


if __name__ == "__main__":
    main()