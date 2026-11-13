"""Plot Linnaeus475 per-class test accuracy against final training count."""

import csv
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFUSION_MATRIX_PATH = (
    ROOT_DIR
    / "experiments"
    / "linnaeus475"
    / "standard"
    / "test_confusion_matrix.pkl"
)
SPLIT_SUMMARY_PATH = (
    ROOT_DIR
    / "experiments"
    / "linnaeus475"
    / "standard"
    / "split_summary.csv"
)
OUTPUT_PATH = ROOT_DIR / "publication-figures" / "class_count_vs_accuracy.png"
TRAINING_COUNT_BINS = [
    (1, 7, "1-7"),
    (8, 15, "8-15"),
    (16, 31, "16-31"),
    (32, 63, "32-63"),
    (64, 127, "64-127"),
    (128, 255, "128-255"),
    (256, 511, "256-511"),
    (512, 1023, "512-1,023"),
    (1024, 2047, "1,024-2,047"),
    (2048, 2048, "2,048 cap"),
]


def load_data():
    with CONFUSION_MATRIX_PATH.open("rb") as handle:
        confusion_data = pickle.load(handle)
    matrix = confusion_data["matrix"]
    class_names = confusion_data["class_names"]

    with SPLIT_SUMMARY_PATH.open(newline="") as handle:
        split_rows = list(csv.DictReader(handle))
    split_rows.sort(key=lambda row: int(row["class_id"]))
    split_names = [row["class_name"] for row in split_rows]

    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("Confusion matrix dimensions do not match class names")
    if split_names != class_names:
        raise ValueError("Split-summary classes do not match confusion-matrix classes")

    train_counts = np.asarray([int(row["train"]) for row in split_rows])
    test_support = matrix.sum(axis=1)
    correct = np.diag(matrix)
    evaluated = test_support > 0
    accuracy = correct[evaluated] / test_support[evaluated]
    return train_counts[evaluated], accuracy, test_support[evaluated], evaluated.sum()


def summarize_bins(train_counts, accuracy):
    groups = []
    assigned = np.zeros(len(train_counts), dtype=bool)
    for lower, upper, label in TRAINING_COUNT_BINS:
        mask = (train_counts >= lower) & (train_counts <= upper)
        if not mask.any():
            continue
        assigned |= mask
        values = accuracy[mask]
        groups.append({
            "label": label,
            "values": values,
            "count": len(values),
            "median": float(np.median(values)),
            "q1": float(np.quantile(values, 0.25)),
            "q3": float(np.quantile(values, 0.75)),
        })
    if not assigned.all():
        raise ValueError("Training-count bins do not cover every evaluated class")
    return groups


def main():
    train_counts, accuracy, test_support, evaluated_class_count = load_data()
    groups = summarize_bins(train_counts, accuracy)
    print(
        f"Evaluated classes={evaluated_class_count}; "
        f"test samples={int(test_support.sum())}"
    )
    for group in groups:
        print(
            f"{group['label']}: n={group['count']}, "
            f"median={group['median']:.3f}, "
            f"IQR={group['q1']:.3f}-{group['q3']:.3f}"
        )

    positions = np.arange(len(groups))
    figure, axis = plt.subplots(figsize=(13, 7))
    boxplot = axis.boxplot(
        [group["values"] for group in groups],
        positions=positions,
        widths=0.58,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        boxprops={"facecolor": "#B8CCE4", "edgecolor": "#4C78A8"},
        medianprops={"color": "#E45756", "linewidth": 2.2},
        whiskerprops={"color": "#4C78A8", "linewidth": 1.2},
        capprops={"color": "#4C78A8", "linewidth": 1.2},
    )

    random_generator = np.random.default_rng(42)
    for position, group in zip(positions, groups):
        jitter = random_generator.uniform(-0.22, 0.22, group["count"])
        axis.scatter(
            position + jitter,
            group["values"],
            s=28,
            alpha=0.6,
            color="#2F5D8A",
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
        )
        axis.text(
            position,
            1.045,
            f"n={group['count']}",
            ha="center",
            va="bottom",
            fontsize=14,
        )

    medians = [group["median"] for group in groups]
    axis.scatter(
        positions,
        medians,
        color="#E45756",
        marker="D",
        s=42,
        zorder=4,
        label="Median per-class recall",
    )

    axis.set_xlabel("Final Training Samples per Class (binned)", fontsize=18)
    axis.set_ylabel("Per-class recall on test set", fontsize=18)
    axis.set_ylim(-0.03, 1.09)
    axis.set_xticks(positions, [group["label"] for group in groups])
    axis.tick_params(axis="x", labelsize=12, rotation=35)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    axis.tick_params(axis="both", labelsize=14)
    axis.grid(True, axis="y", linestyle=":", alpha=0.5)
    axis.legend(fontsize=16, loc="lower right", frameon=True)

    figure.tight_layout()
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=600)
    plt.show()


if __name__ == "__main__":
    main()