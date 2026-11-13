import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
metrics_dir = root_dir / "experiments"
source_metrics_dir = metrics_dir / "source-datasets"
datasets = {
    "HBOI19": source_metrics_dir / "hboi19" / "validation_metrics.csv",
    "ZooScanNet20": source_metrics_dir / "zooscannet20" / "validation_metrics.csv",
    "WHOI22": source_metrics_dir / "whoi22" / "validation_metrics.csv",
    "PMID23": source_metrics_dir / "pmid23" / "validation_metrics.csv",
    "ISIISNet32": source_metrics_dir / "isiisnet32" / "validation_metrics.csv",
    "ZooLake35": source_metrics_dir / "zoolake35" / "validation_metrics.csv",
    "Kaggle38": source_metrics_dir / "kaggle38" / "validation_metrics.csv",
    "UW38": source_metrics_dir / "uw38" / "validation_metrics.csv",
    "SYKE51": source_metrics_dir / "syke51" / "validation_metrics.csv",
    "UVP60": source_metrics_dir / "uvp60" / "validation_metrics.csv",
    "WHOI79": source_metrics_dir / "whoi79" / "validation_metrics.csv",
    "Kaggle83": source_metrics_dir / "kaggle83" / "validation_metrics.csv",
    "ZooScanNet93": source_metrics_dir / "zooscannet93" / "validation_metrics.csv",
    "FlowCamNet93": source_metrics_dir / "flowcamnet93" / "validation_metrics.csv",
    "Linnaeus475": metrics_dir / "linnaeus475" / "standard" / "validation_metrics.csv",
    "Linnaeus475\ninstrument-stratified": (
        metrics_dir / "linnaeus475" / "instrument-stratified" / "validation_metrics.csv"
    ),
}

# Initialize the plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

colors = plt.colormaps['tab10'].resampled(len(datasets))
for idx, (dataset_name, metrics_path) in enumerate(datasets.items()):
    data = pd.read_csv(metrics_path)

    # Plot Loss
    ax1.plot(data['epoch'], data['train_loss'], linestyle='--', color=colors(idx), linewidth=2)
    ax1.plot(data['epoch'], data['validation_loss'], linestyle='-', color=colors(idx), linewidth=2)

    # Plot the checkpoint-selection metric and mark its maximum.
    ax2.plot(
        data['epoch'],
        data['validation_balanced_accuracy'],
        color=colors(idx),
        linewidth=2,
    )
    selected = data.loc[data['validation_balanced_accuracy'].idxmax()]
    ax2.scatter(
        selected['epoch'],
        selected['validation_balanced_accuracy'],
        marker='*',
        s=180,
        color=colors(idx),
        edgecolor='black',
        linewidth=0.8,
        zorder=5,
    )

# Custom legend: datasets by color

dataset_legend = [
    Line2D(
        [0], [0], color=colors(i), lw=2, marker='*',
        markeredgecolor='black', markersize=12,
    )
    for i in range(len(datasets))
]
style_legend = [
    Line2D([0], [0], color='black', lw=2, linestyle='--', label='Training'),
    Line2D([0], [0], color='black', lw=2, linestyle='-', label='Validation')
]

plt.subplots_adjust(bottom=0.18)

# Apply to each axis
ax1.legend(handles=style_legend,
           loc='upper right',
           frameon=True,
           fontsize=16)
ax2.legend(dataset_legend, datasets.keys(),
           loc='lower right',
           frameon=True,
           fontsize=16)

ax1.tick_params(axis='both', labelsize=16)
ax2.tick_params(axis='both', labelsize=16)
ax2.set_ylim(0, 1.0)   # Accuracy is bounded

# Customize Loss Plot
ax1.set_xlabel('Epoch', fontsize=18)
ax1.set_ylabel('Loss', fontsize=18)
# ax1.legend(loc='upper right', ncol=2)  # Adjust ncol to the desired number of columns
ax1.grid(True)

# Customize Accuracy Plot
ax2.set_xlabel('Epoch', fontsize=18)
ax2.set_ylabel('Validation balanced accuracy', fontsize=18)
# ax2.legend(loc='lower right', ncol=2)  # Adjust ncol to the desired number of columns
ax2.grid(True)

plt.tight_layout()
output_dir = root_dir / "publication-figures"
output_dir.mkdir(exist_ok=True)
plt.savefig(output_dir / "training_validation_curves.png", dpi=600)
plt.close(fig)


accuracy_figure, accuracy_axes = plt.subplots(
    4, 4, figsize=(20, 15), sharex=True, sharey=True
)
loss_axes = []
for index, (axis, (dataset_name, metrics_path)) in enumerate(
    zip(accuracy_axes.flat, datasets.items())
):
    data = pd.read_csv(metrics_path)
    loss_axis = axis.twinx()
    loss_axes.append(loss_axis)
    axis.plot(
        data["epoch"], data["train_accuracy"],
        color="#555555", linestyle="--", linewidth=2, label="Training accuracy",
    )
    axis.plot(
        data["epoch"], data["validation_accuracy"],
        color="#167D8D", linewidth=2, label="Validation accuracy",
    )
    axis.plot(
        data["epoch"], data["validation_balanced_accuracy"],
        color="#D55E00", linewidth=2, label="Balanced validation accuracy",
    )
    loss_axis.plot(
        data["epoch"], data["train_loss"],
        color="#7A5195", linestyle=":", linewidth=2,
        label="Training loss",
    )
    loss_axis.plot(
        data["epoch"], data["validation_loss"],
        color="#EF5675", linewidth=2,
        label="Validation loss",
    )
    selected = data.loc[data["validation_balanced_accuracy"].idxmax()]
    axis.scatter(
        selected["epoch"],
        selected["validation_balanced_accuracy"],
        marker="*",
        s=150,
        color="#D55E00",
        edgecolor="black",
        linewidth=0.8,
        zorder=5,
    )
    axis.set_title(dataset_name, fontsize=20)
    axis.set_ylim(0, 1.0)
    axis.grid(True, linestyle=":", alpha=0.5)
    axis.tick_params(axis="both", labelsize=13)
    loss_axis.set_ylim(0, 5)
    loss_axis.yaxis.set_major_locator(MultipleLocator(1))
    loss_axis.tick_params(axis="y", labelsize=13)
    if index % 4 != 3:
        loss_axis.tick_params(axis="y", right=False, labelright=False)

for axis in accuracy_axes[-1]:
    axis.set_xlabel("Epoch", fontsize=19)
for axis in accuracy_axes[:, 0]:
    axis.set_ylabel("Accuracy", fontsize=19)
for loss_axis in loss_axes[3::4]:
    loss_axis.set_ylabel("Loss", fontsize=19)
accuracy_figure.legend(
    handles=[
        Line2D([0], [0], color="#555555", linestyle="--", linewidth=2,
               label="Training accuracy"),
        Line2D([0], [0], color="#D55E00", marker="*", linestyle="none",
             markeredgecolor="black", markeredgewidth=0.8, markersize=13,
             label="Selected checkpoint"),
        Line2D([0], [0], color="#167D8D", linewidth=2,
               label="Validation accuracy"),
        Line2D([0], [0], color="#7A5195", linestyle=":", linewidth=2,
             label="Training loss"),
         Line2D([0], [0], color="#D55E00", linewidth=2,
             label="Balanced validation accuracy"),
         Line2D([0], [0], color="#EF5675", linewidth=2,
             label="Validation loss"),
    ],
         loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3,
         frameon=False, fontsize=18,
)
accuracy_figure.tight_layout(rect=(0, 0.09, 1, 1))
accuracy_figure.savefig(
    output_dir / "training_validation_accuracy_by_experiment.png", dpi=600
)
accuracy_figure.savefig(
    output_dir / "training_validation_accuracy_by_experiment.svg"
)
plt.close(accuracy_figure)
