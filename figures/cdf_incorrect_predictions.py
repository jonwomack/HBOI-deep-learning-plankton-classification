import pickle
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFUSION_MATRIX_PATH = (
    ROOT_DIR
    / "experiments"
    / "linnaeus475"
    / "standard"
    / "test_confusion_matrix.pkl"
)
OUTPUT_PATH = ROOT_DIR / "publication-figures" / "cdf_incorrect_predictions.png"
FILLER_TOKENS = {"m", "sp", "g", "f", "o", "c", "p", "k", "d"}
LEVEL_LABELS = {
    0: "None",
    1: "Domain",
    2: "Kingdom",
    3: "Phylum",
    4: "Class",
    5: "Order",
    6: "Family",
    7: "Genus",
    8: "Species",
}

def remove_leading_fillers(tax_path):
    parts = tax_path.split("-")
    while parts and parts[0] in FILLER_TOKENS:
        parts.pop(0)
    return list(reversed(parts))

def lca_depth(path1, path2):
    depth = 0
    for first, second in zip(path1, path2):
        if first != second:
            break
        if first not in FILLER_TOKENS:
            depth += 1
    return depth


def load_confusion_matrix(path):
    with path.open("rb") as handle:
        data = pickle.load(handle)
    matrix = data["matrix"]
    class_names = data["class_names"]
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("Confusion matrix dimensions do not match class names")
    return matrix, class_names


def analyze_error_depths(matrix, class_names):
    paths = [remove_leading_fillers(name) for name in class_names]
    resolved_indices = [
        index
        for index, path in enumerate(paths)
        if path and path[0] not in FILLER_TOKENS
    ]
    pair_counts = Counter(
        lca_depth(paths[first], paths[second])
        for first, second in combinations(resolved_indices, 2)
    )
    depth_counts = Counter()
    true_error_counts = Counter()
    predicted_error_counts = Counter()
    unresolved_count = 0
    for true_index, row in enumerate(matrix):
        for predicted_index, count in enumerate(row):
            if true_index == predicted_index or count == 0:
                continue
            if (
                paths[true_index][0] in FILLER_TOKENS
                or paths[predicted_index][0] in FILLER_TOKENS
            ):
                unresolved_count += int(count)
                continue
            depth = lca_depth(paths[true_index], paths[predicted_index])
            depth_counts[depth] += int(count)
            true_error_counts[true_index] += int(count)
            predicted_error_counts[predicted_index] += int(count)

    error_count = sum(depth_counts.values())
    independence_weight = sum(
        true_error_counts[true_index] * predicted_error_counts[predicted_index]
        for true_index in resolved_indices
        for predicted_index in resolved_indices
        if true_index != predicted_index
    )
    expected_counts = Counter()
    for true_index in resolved_indices:
        for predicted_index in resolved_indices:
            if true_index == predicted_index:
                continue
            depth = lca_depth(paths[true_index], paths[predicted_index])
            expected_counts[depth] += (
                error_count
                * true_error_counts[true_index]
                * predicted_error_counts[predicted_index]
                / independence_weight
            )
    return pair_counts, depth_counts, expected_counts, unresolved_count


def main():
    matrix, class_names = load_confusion_matrix(CONFUSION_MATRIX_PATH)
    pair_counts, depth_counts, expected_counts, unresolved_count = (
        analyze_error_depths(matrix, class_names)
    )
    error_count = sum(depth_counts.values())
    if error_count == 0:
        raise ValueError("The confusion matrix contains no taxonomically resolved errors")

    total_errors = int(matrix.sum() - matrix.trace())
    if error_count + unresolved_count != total_errors:
        raise ValueError("Resolved and unresolved error counts do not match the matrix")
    print(
        f"Resolved-taxonomy errors={error_count}; "
        f"unresolved-taxonomy errors excluded={unresolved_count}"
    )

    levels = list(LEVEL_LABELS)
    pair_count = sum(pair_counts.values())
    pair_shares = [100 * pair_counts[level] / pair_count for level in levels]
    error_shares = [100 * depth_counts[level] / error_count for level in levels]
    cumulative_error_shares = []
    cumulative_errors = 0
    for level in levels:
        cumulative_errors += depth_counts[level]
        cumulative_error_shares.append(100 * cumulative_errors / error_count)
    enrichments = [
        depth_counts[level] / expected_counts[level] for level in levels
    ]
    for level in levels:
        print(
            f"{LEVEL_LABELS[level]}: pairs={pair_counts[level]} "
            f"({pair_counts[level] / pair_count:.2%}), "
            f"errors={depth_counts[level]} "
            f"({depth_counts[level] / error_count:.2%}), "
            f"enrichment={depth_counts[level] / expected_counts[level]:.2f}x"
        )

    figure, (cumulative_axis, share_axis, enrichment_axis) = plt.subplots(
        3,
        1,
        figsize=(15, 15),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.25, 1]},
    )
    cumulative_axis.step(
        levels,
        cumulative_error_shares,
        where="post",
        color="#3B6D8C",
        linewidth=2.5,
    )
    cumulative_axis.scatter(
        levels,
        cumulative_error_shares,
        color="#3B6D8C",
        s=38,
        zorder=3,
    )
    for level, value in zip(levels, cumulative_error_shares):
        cumulative_axis.annotate(
            f"{value:.1f}%",
            (level, value),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=15,
        )
    cumulative_axis.set_ylabel("Cumulative share\nof errors (%)", fontsize=20)
    cumulative_axis.set_ylim(0, 112)
    cumulative_axis.grid(axis="both", alpha=0.3)

    bar_width = 0.38
    pair_bars = share_axis.bar(
        [level - bar_width / 2 for level in levels],
        pair_shares,
        width=bar_width,
        color="#4C78A8",
        label="Available label pairs",
    )
    error_bars = share_axis.bar(
        [level + bar_width / 2 for level in levels],
        error_shares,
        width=bar_width,
        color="#E45756",
        label="Observed errors",
    )
    pair_labels = [
        f"{value:.2f}" if value < 1 else f"{value:.1f}" for value in pair_shares
    ]
    share_axis.bar_label(pair_bars, labels=pair_labels, padding=4, fontsize=14)
    share_axis.bar_label(error_bars, fmt="%.1f", padding=4, fontsize=14)
    share_axis.set_ylabel("Share (%)", fontsize=20)
    share_axis.set_ylim(0, 56)
    share_axis.legend(frameon=True, fontsize=16)
    share_axis.grid(axis="y", alpha=0.3)

    enrichment_colors = [
        "#3B7C80" if value < 1 else "#E78A18" for value in enrichments
    ]
    enrichment_axis.vlines(
        levels,
        [min(1, value) for value in enrichments],
        [max(1, value) for value in enrichments],
        colors=enrichment_colors,
        linewidth=4,
        zorder=2,
    )
    enrichment_axis.scatter(
        levels,
        enrichments,
        s=150,
        color=enrichment_colors,
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
    )
    enrichment_axis.axhline(1, color="black", linewidth=1.2, linestyle="--")
    enrichment_axis.set_yscale("log")
    enrichment_axis.set_ylim(0.07, 80)
    enrichment_axis.set_ylabel("Observed-to-expected error ratio", fontsize=20)
    enrichment_axis.set_xlabel("Exact Shared Taxonomic Depth", fontsize=20)
    enrichment_axis.text(
        levels[0] - 0.35,
        1.08,
        r"Expected ($1\times$)",
        ha="left",
        va="bottom",
        fontsize=15,
    )
    for level, value in zip(levels, enrichments):
        # Depleted levels hang below the 1x line, so their stem occupies the space
        # a label above the marker would use.
        depleted = value < 1
        enrichment_axis.annotate(
            f"{value:.1f}x",
            (level, value),
            xytext=(0, -8 if depleted else 6),
            textcoords="offset points",
            ha="center",
            va="top" if depleted else "bottom",
            fontsize=15,
        )

    enrichment_axis.set_xticks(
        levels, [LEVEL_LABELS[level] for level in levels]
    )
    enrichment_axis.tick_params(axis="x", labelsize=16, rotation=35)
    enrichment_axis.tick_params(axis="y", labelsize=16)
    for label in enrichment_axis.get_xticklabels():
        label.set_horizontalalignment("right")
    share_axis.tick_params(axis="y", labelsize=16)
    cumulative_axis.tick_params(axis="y", labelsize=16)
    for axis, label in zip(
        (cumulative_axis, share_axis, enrichment_axis), ("(a)", "(b)", "(c)")
    ):
        axis.text(
            -0.115,
            1.02,
            label,
            transform=axis.transAxes,
            fontsize=22,
            fontweight="bold",
            va="bottom",
        )

    figure.subplots_adjust(left=0.115, right=0.98, top=0.955, bottom=0.10, hspace=0.18)
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=600)
    plt.show()


if __name__ == "__main__":
    main()