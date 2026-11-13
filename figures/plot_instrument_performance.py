"""Plot final Linnaeus475 performance by source imaging instrument."""

import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT_DIR = Path(__file__).resolve().parent.parent
STANDARD_PREDICTIONS_PATH = (
    ROOT_DIR
    / "experiments"
    / "linnaeus475"
    / "standard"
    / "test_predictions.csv"
)
INSTRUMENT_BALANCED_PREDICTIONS_PATH = (
    ROOT_DIR
    / "experiments"
    / "linnaeus475"
    / "instrument-stratified"
    / "test_predictions.csv"
)
FIGURE_PATH = ROOT_DIR / "publication-figures" / "instrument_performance.png"
FIGURE_SVG_PATH = ROOT_DIR / "publication-figures" / "instrument_performance.svg"
METRICS_PATH = (
    ROOT_DIR / "experiments" / "linnaeus475" / "instrument-stratified"
    / "instrument_performance_comparison.csv"
)
MIN_CLASS_SUPPORT = 10
BOOTSTRAP_REPEATS = 5000
RANDOM_SEED = 42
STANDARD_RUN = "Standard"
BALANCED_RUN = "Instrument-balanced"
SOURCE_PATTERN = re.compile(r"^(.+?)-[0-9a-f]{10}__")
SOURCE_TO_INSTRUMENT = {
    "flowcamnet": "FlowCam",
    "hboi19": "HOLOCAM",
    "isiisnet": "ISIIS",
    "kaggle38": "ISIIS",
    "kaggle83": "ISIIS",
    "noaa38": "UW ZooCam",
    "pmid23": "Optical microscope",
    "syke51": "IFCB",
    "uvp66": "UVP5",
    "whoi22": "IFCB",
    "whoi79": "IFCB",
    "zoolake35": "DSPC",
    "zooscan20": "ZooScan",
    "zooscan93": "ZooScan",
}


def source_from_path(image_path):
    match = SOURCE_PATTERN.match(Path(image_path).name)
    if not match:
        raise ValueError(f"Image path has no source prefix: {image_path}")
    source = match.group(1)
    if source not in SOURCE_TO_INSTRUMENT:
        raise ValueError(f"Unmapped source prefix: {source}")
    return source


def load_counts(predictions_path):
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    sources = defaultdict(set)
    outcomes = {}
    with predictions_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            source = source_from_path(row["image_path"])
            instrument = SOURCE_TO_INSTRUMENT[source]
            class_id = int(row["true_class_id"])
            correct = int(class_id == int(row["predicted_class_id"]))
            sample_key = (
                int(row["sample_index"]),
                Path(row["image_path"]).name,
                class_id,
            )
            if sample_key in outcomes:
                raise ValueError(f"Duplicate sealed-test sample: {sample_key}")
            counts[instrument][class_id][0] += 1
            counts[instrument][class_id][1] += correct
            sources[instrument].add(source)
            outcomes[sample_key] = (instrument, class_id, correct)
    return counts, sources, outcomes


def wilson_interval(correct, total, z_value=1.96):
    proportion = correct / total
    denominator = 1 + z_value ** 2 / total
    center = (proportion + z_value ** 2 / (2 * total)) / denominator
    margin = (
        z_value
        * np.sqrt(
            proportion * (1 - proportion) / total
            + z_value ** 2 / (4 * total ** 2)
        )
        / denominator
    )
    return center - margin, center + margin


def balanced_accuracy_interval(class_counts, random_generator):
    supports = np.asarray([values[0] for values in class_counts.values()])
    correct = np.asarray([values[1] for values in class_counts.values()])
    recalls = correct / supports
    simulated_correct = random_generator.binomial(
        supports,
        recalls,
        size=(BOOTSTRAP_REPEATS, len(supports)),
    )
    simulated_balanced_accuracy = (simulated_correct / supports).mean(axis=1)
    return np.quantile(simulated_balanced_accuracy, [0.025, 0.975])


def calculate_metrics(counts, sources):
    random_generator = np.random.default_rng(RANDOM_SEED)
    metrics = []
    for instrument, class_counts in counts.items():
        support = sum(values[0] for values in class_counts.values())
        correct = sum(values[1] for values in class_counts.values())
        recalls = [correct_count / class_support for class_support, correct_count in class_counts.values()]
        balanced_accuracy = float(np.mean(recalls))
        balanced_low, balanced_high = balanced_accuracy_interval(
            class_counts, random_generator
        )
        accuracy_low, accuracy_high = wilson_interval(correct, support)
        metrics.append({
            "instrument": instrument,
            "source_datasets": ";".join(sorted(sources[instrument])),
            "test_samples": support,
            "evaluated_classes": len(class_counts),
            "accuracy": correct / support,
            "accuracy_ci_low": accuracy_low,
            "accuracy_ci_high": accuracy_high,
            "balanced_accuracy": balanced_accuracy,
            "balanced_accuracy_ci_low": balanced_low,
            "balanced_accuracy_ci_high": balanced_high,
        })
    return sorted(metrics, key=lambda row: row["balanced_accuracy"])


def calculate_overall_metrics(counts, sources):
    combined_counts = defaultdict(lambda: [0, 0])
    for class_counts in counts.values():
        for class_id, (support, correct) in class_counts.items():
            combined_counts[class_id][0] += support
            combined_counts[class_id][1] += correct
    all_sources = set().union(*sources.values())
    return calculate_metrics(
        {"All instruments": combined_counts},
        {"All instruments": all_sources},
    )[0]


def paired_change_intervals(standard_outcomes, balanced_outcomes):
    if standard_outcomes.keys() != balanced_outcomes.keys():
        raise ValueError("The two runs do not contain the same sealed-test samples")

    differences = defaultdict(lambda: defaultdict(list))
    for sample_key, (instrument, class_id, standard_correct) in standard_outcomes.items():
        balanced_instrument, balanced_class_id, balanced_correct = balanced_outcomes[sample_key]
        if (instrument, class_id) != (balanced_instrument, balanced_class_id):
            raise ValueError(f"Mismatched sample metadata: {sample_key}")
        difference = balanced_correct - standard_correct
        differences[instrument][class_id].append(difference)
        differences["All instruments"][class_id].append(difference)

    random_generator = np.random.default_rng(RANDOM_SEED)
    intervals = {"balanced_accuracy": {}, "accuracy": {}}
    for instrument, class_differences in differences.items():
        simulated_balanced_change = np.zeros(BOOTSTRAP_REPEATS)
        simulated_correct_change = np.zeros(BOOTSTRAP_REPEATS)
        sample_count = 0
        for values in class_differences.values():
            category_counts = np.bincount(np.asarray(values) + 1, minlength=3)
            sampled_counts = random_generator.multinomial(
                len(values),
                category_counts / len(values),
                size=BOOTSTRAP_REPEATS,
            )
            class_change = sampled_counts[:, 2] - sampled_counts[:, 0]
            simulated_balanced_change += class_change / len(values)
            simulated_correct_change += class_change
            sample_count += len(values)
        simulated_balanced_change /= len(class_differences)
        simulated_accuracy_change = simulated_correct_change / sample_count
        intervals["balanced_accuracy"][instrument] = np.quantile(
            simulated_balanced_change, [0.025, 0.975]
        )
        intervals["accuracy"][instrument] = np.quantile(
            simulated_accuracy_change, [0.025, 0.975]
        )
    return intervals


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_metric_panel(
    axis, standard_metrics, balanced_metrics, change_intervals, metric_key,
    panel_title, axis_label,
):
    positions = np.arange(len(standard_metrics))
    for position, standard_row in zip(positions, standard_metrics):
        instrument = standard_row["instrument"]
        standard_value = standard_row[metric_key]
        balanced_value = balanced_metrics[instrument][metric_key]
        change = balanced_value - standard_value
        change_low, change_high = change_intervals[instrument]
        axis.plot(
            [standard_value, balanced_value],
            [position, position],
            color="#A7AAA8",
            linewidth=2,
            zorder=1,
        )
        axis.scatter(
            standard_value,
            position,
            s=62,
            facecolor="white",
            edgecolor="#666666",
            linewidth=1.5,
            zorder=3,
        )
        axis.errorbar(
            balanced_value,
            position,
            xerr=[
                [balanced_value - (standard_value + change_low)],
                [(standard_value + change_high) - balanced_value],
            ],
            fmt="o",
            markersize=7.5,
            capsize=3,
            color="#167D8D",
            ecolor="#63A8B2",
            linewidth=1.3,
            zorder=4,
        )
        axis.text(
            max(standard_value, balanced_value) + 0.008,
            position,
            f"{change * 100:+.1f}",
            fontsize=9,
            color="#333333",
            va="center",
        )

    axis.axhline(len(positions) - 1.5, color="#B8BAB8", linewidth=1)
    axis.set_xlim(0.55, 1.025)
    axis.set_xlabel(axis_label, fontsize=16)
    axis.set_yticks(positions, [row["instrument"] for row in standard_metrics])
    axis.tick_params(axis="both", labelsize=12)
    axis.grid(axis="x", linestyle=":", alpha=0.5)
    axis.set_title(panel_title, fontsize=16, loc="left", pad=24)
    axis.text(
        0,
        1.01,
        "Change in points; whiskers show paired 95% CI",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        color="#333333",
    )


def plot(metrics_by_run, change_intervals):
    standard_metrics = metrics_by_run[STANDARD_RUN]
    balanced_metrics = {
        row["instrument"]: row for row in metrics_by_run[BALANCED_RUN]
    }
    figure, (balanced_axis, accuracy_axis) = plt.subplots(
        1,
        2,
        figsize=(15, 8.5),
        sharey=True,
    )
    plot_metric_panel(
        balanced_axis,
        standard_metrics,
        balanced_metrics,
        change_intervals["balanced_accuracy"],
        "balanced_accuracy",
        "A  Balanced Accuracy",
        "Balanced Accuracy",
    )
    plot_metric_panel(
        accuracy_axis,
        standard_metrics,
        balanced_metrics,
        change_intervals["accuracy"],
        "accuracy",
        "B  Overall Accuracy",
        "Overall Accuracy",
    )
    for label in balanced_axis.get_yticklabels():
        if label.get_text() == "All instruments":
            label.set_fontweight("bold")
    figure.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                   markeredgecolor="#666666", markeredgewidth=1.5,
                   label=STANDARD_RUN),
            Line2D([0], [0], marker="o", color="#63A8B2",
                   markerfacecolor="#167D8D", markeredgecolor="#167D8D",
                   label=BALANCED_RUN),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=2,
        fontsize=11,
        frameon=False,
    )
    figure.subplots_adjust(left=0.15, right=0.98, top=0.88, bottom=0.16, wspace=0.13)
    FIGURE_PATH.parent.mkdir(exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=600)
    figure.savefig(FIGURE_SVG_PATH)
    plt.close(figure)


def main():
    run_paths = {
        STANDARD_RUN: STANDARD_PREDICTIONS_PATH,
        BALANCED_RUN: INSTRUMENT_BALANCED_PREDICTIONS_PATH,
    }
    metrics_by_run = {}
    outcomes_by_run = {}
    for run, predictions_path in run_paths.items():
        counts, sources, outcomes = load_counts(predictions_path)
        if len(outcomes) != 255804:
            raise ValueError(
                f"Expected 255804 sealed-test predictions for {run}, found {len(outcomes)}"
            )
        metrics_by_run[run] = calculate_metrics(counts, sources)
        metrics_by_run[run].append(calculate_overall_metrics(counts, sources))
        outcomes_by_run[run] = outcomes

    change_intervals = paired_change_intervals(
        outcomes_by_run[STANDARD_RUN], outcomes_by_run[BALANCED_RUN]
    )
    metric_rows = [
        {"run": run, **row}
        for run, metrics in metrics_by_run.items()
        for row in metrics
    ]
    write_csv(METRICS_PATH, metric_rows)
    for standard_row in metrics_by_run[STANDARD_RUN]:
        instrument = standard_row["instrument"]
        balanced_row = next(
            row for row in metrics_by_run[BALANCED_RUN]
            if row["instrument"] == instrument
        )
        change = balanced_row["balanced_accuracy"] - standard_row["balanced_accuracy"]
        change_low, change_high = change_intervals["balanced_accuracy"][instrument]
        print(
            f"{instrument}: balanced_accuracy="
            f"{standard_row['balanced_accuracy']:.3f} -> "
            f"{balanced_row['balanced_accuracy']:.3f} "
            f"(change={change:+.3f}, paired_95%_ci="
            f"[{change_low:+.3f}, {change_high:+.3f}])"
        )
    plot(metrics_by_run, change_intervals)


if __name__ == "__main__":
    main()