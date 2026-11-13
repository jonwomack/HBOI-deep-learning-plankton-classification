#!/usr/bin/env python3
"""Plot diagnostics for selecting a per-class training cap.

The figure emphasizes the cap decision rather than individual class paths:
overall balanced accuracy versus total training volume, marginal return per
100,000 added images, and mean recall by uncapped class-count band.
"""
import argparse
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_train_counts(path):
    counts = []
    with open(path) as handle:
        next(handle)
        for line in handle:
            counts.append(int(line.rstrip("\n").split(",")[-1]))
    return np.asarray(counts, dtype=np.int64)


def best_logged_balanced_accuracy(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    column = next(name for name in rows[0] if "balanced" in name.lower())
    return max(float(row[column]) for row in rows)


def discover_runs(runs_dir):
    runs = []
    for name in os.listdir(runs_dir):
        match = re.fullmatch(r"cap(\d+)", name)
        if not match:
            continue
        run_dir = os.path.join(runs_dir, name)
        metrics = os.path.join(run_dir, "validation_metrics_1.csv")
        if os.path.exists(metrics):
            runs.append((int(match.group(1)), metrics))
    return sorted(runs)


def main():
    repository_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runs_dir = os.path.join(repository_root, "experiments", "cap-selection")
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=runs_dir)
    parser.add_argument("--counts", default=os.path.join(runs_dir, "train_class_counts.csv"))
    parser.add_argument("--dpi", type=int, default=180, help="Raster export resolution")
    parser.add_argument(
        "--out",
        default=os.path.join(
            repository_root, "publication-figures", "cap_selection_summary.png"
        ),
    )
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    runs = discover_runs(args.runs_dir)
    if len(runs) < 2:
        raise SystemExit("At least two complete cap runs are required")

    train_counts = load_train_counts(args.counts)
    caps = np.asarray([run[0] for run in runs], dtype=np.int64)
    best_balanced = np.asarray(
        [best_logged_balanced_accuracy(run[1]) for run in runs], dtype=np.float64
    )
    total_images = np.asarray(
        [np.minimum(train_counts, cap).sum() for cap in caps], dtype=np.int64
    )
    added_images = np.diff(total_images)
    accuracy_gain_pp = np.diff(best_balanced) * 100
    gain_per_100k = accuracy_gain_pp / (added_images / 100_000)

    fig = plt.figure(figsize=(17, 6.2))
    grid = fig.add_gridspec(1, 5)
    curve_ax = fig.add_subplot(grid[0, :3])
    efficiency_ax = fig.add_subplot(grid[0, 3:])

    volume_thousands = total_images / 1000
    curve_ax.plot(volume_thousands, best_balanced * 100, color="#1b6f8a", marker="o", lw=2.5)
    # The curve rises steeply on the left and flattens on the right, so these
    # labels are placed manually into the empty side of their marker.
    label_placements = {
        0: (12, -6, "left"),
        1: (12, -34, "left"),
        3: (0, 16, "center"),
        4: (0, -40, "center"),
    }
    for index, cap in enumerate(caps):
        dx, dy, align = label_placements.get(
            index, (0, 16 if index % 2 == 0 else -40, "center")
        )
        curve_ax.annotate(
            f"cap {cap}\n{best_balanced[index] * 100:.2f}%",
            (volume_thousands[index], best_balanced[index] * 100),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=align,
            fontsize=15,
        )
    curve_ax.set_title("(a) Accuracy return from increasing per-class cap", fontsize=20)
    curve_ax.set_xlabel("Total training images used (thousands)", fontsize=17)
    curve_ax.set_ylabel("Best validation balanced accuracy (%)", fontsize=17)
    curve_ax.tick_params(labelsize=15)
    curve_ax.margins(x=0.10, y=0.16)
    curve_ax.grid(alpha=0.25)

    transitions = [f"{caps[index]}\u2192{caps[index + 1]}" for index in range(len(caps) - 1)]
    bars = efficiency_ax.bar(np.arange(len(transitions)), gain_per_100k, color="#d67c2f")
    efficiency_ax.set_xticks(np.arange(len(transitions)), transitions, rotation=45, ha="right")
    efficiency_ax.set_ylabel("Gain per 100k images (pp)", fontsize=17)
    efficiency_ax.set_title("(b) Marginal data efficiency", fontsize=20)
    efficiency_ax.tick_params(labelsize=15)
    efficiency_ax.grid(axis="y", alpha=0.25)
    # Reserve headroom so the two-line bar labels stay inside the axes.
    top = max(float(gain_per_100k.max()), 0.0)
    bottom = min(float(gain_per_100k.min()), 0.0)
    span = (top - bottom) or 1.0
    efficiency_ax.set_ylim(bottom - 0.10 * span, top + 0.34 * span)
    for index, bar in enumerate(bars):
        efficiency_ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{accuracy_gain_pp[index]:+.2f} pp\n+{added_images[index] / 1000:.0f}k",
            ha="center",
            va="bottom",
            fontsize=13,
        )

    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.20, top=0.93, wspace=0.42)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)

    print("cap,total_training_images,best_balanced_accuracy,marginal_gain_pp,gain_pp_per_100k")
    for index, cap in enumerate(caps):
        gain = "" if index == 0 else f"{accuracy_gain_pp[index - 1]:.4f}"
        efficiency = "" if index == 0 else f"{gain_per_100k[index - 1]:.4f}"
        print(f"{cap},{total_images[index]},{best_balanced[index]:.6f},{gain},{efficiency}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()