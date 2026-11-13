#!/usr/bin/env python3
"""Compute exact per-class TRAIN-split counts (fold 0) without reading images.

ImageFolder orders samples class-major over sorted class dirs, so each class
occupies a contiguous block of global indices. We reconstruct those blocks from
per-class file counts (metadata only) and map fold-0 train_idx into them.
"""
import os
import pickle
import sys

import numpy as np

DATASET = sys.argv[1] if len(sys.argv) > 1 else "/data/datasets-preprocessed/linnaeus475-preprocessed"
KFOLD = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/kfold.pkl")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/train_class_counts.csv")
CAPS = [128, 256, 512, 1024, 2048, 4096]

# Match torchvision ImageFolder: sorted class dir names.
classes = sorted(
    e.name for e in os.scandir(DATASET) if e.is_dir()
)
full_counts = np.array(
    [sum(1 for _ in os.scandir(os.path.join(DATASET, c))) for c in classes],
    dtype=np.int64,
)
boundaries = np.concatenate([[0], np.cumsum(full_counts)])  # class c -> [boundaries[c], boundaries[c+1])

with open(KFOLD, "rb") as f:
    kfold_split = pickle.load(f)
train_idx = np.asarray(kfold_split[0][0])

# Map each global train index to its class via the block boundaries.
cls_of_idx = np.searchsorted(boundaries, train_idx, side="right") - 1
train_counts = np.bincount(cls_of_idx, minlength=len(classes)).astype(np.int64)

with open(OUT, "w") as f:
    f.write("class,full_count,train_count\n")
    for name, fc, tc in zip(classes, full_counts, train_counts):
        f.write(f"{name},{fc},{tc}\n")

print(f"classes={len(classes)} total_train={train_counts.sum()} total_full={full_counts.sum()}")
print("cap  #classes_with_train>cap  #classes_capped(=affected)  extra_train_imgs_added_by_this_cap")
prev_effective = None
for cap in CAPS:
    above = int((train_counts > cap).sum())
    # training images actually used at this cap = sum(min(count, cap))
    used = int(np.minimum(train_counts, cap).sum())
    print(f"{cap:>5}  {above:>5}                     {above:>5}                    used_train_total={used}")
print("\nquartiles of train_count:",
      np.percentile(train_counts, [0, 25, 50, 75, 90, 95, 99, 100]).astype(int).tolist())
