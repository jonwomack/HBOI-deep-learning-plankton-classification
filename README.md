# Harbor Branch Plankton Classification

Code and selected experiment results accompanying the Linnaeus475 plankton
classification manuscript. Linnaeus475 combines biologically mapped classes
from 14 source datasets into 475 classifier classes.

The preprocessed datasets, including HBOI19, UW38, and Linnaeus475, are available
on [Zenodo (v2.0.0)](https://doi.org/10.5281/zenodo.23310796).

Citation metadata for the code is provided in [CITATION.cff](CITATION.cff).

## Contents

- `training/`: final source-dataset and Linnaeus475 trainer.
- `preprocessing/`: image preparation utilities and crop templates.
- `figures/`: scripts for producing manuscript figures.
- `experiments/source-datasets/`: the 14 selected standalone experiments.
- `experiments/linnaeus475/standard/`: selected Linnaeus475 experiment.
- `experiments/linnaeus475/instrument-stratified/`: instrument-stratified comparison.
- `experiments/cap-selection/`: six published cap-selection histories and original diagnostic matrices where available.
- `experiments/augmentation-ablation/`: configurations and histories for arms A-D.
- `label-mappings/`: source-to-Linnaeus475 mapping and dataset builder.
- `publication-inputs/`: selected model's taxonomy, confusion matrix, class statistics, and original figure-image inputs.
- `publication-figures/`: generated figure outputs only; not tracked by Git.

Generated figure PNGs and SVGs, image datasets, model weights, and large
per-image prediction exports are not committed.

## Environment

```bash
conda env create -f env.yaml
conda activate plankton
```

The environment targets CUDA 11.8 for training. Figure generation does not
require a GPU.

Figure 5 requires the Calibri fonts installed with Microsoft Word on macOS, at
the paths recorded in `figures/preprocessing_pipeline_figure.py`. Matplotlib 3.10.3
matches the approved Figure 5 rendering environment; other versions can change
text rendering.

## Selected experiments

The directories below contain the results reported in the manuscript.
Values are rounded to three decimal places.

| Dataset | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| FlowCamNet93 | .839 | .841 | .702 |
| UVP60 | .625 | .683 | .438 |
| ZooScanNet20 | .880 | .915 | .906 |
| Linnaeus475 | .780 | .879 | .734 |

Other source-dataset metrics are in each dataset's `test_metrics.json`.
Public dataset names UW38, UVP60, and ZooScanNet20 correspond to the historical
identifiers `noaa38`, `uvp66`, and `zooscan20` in source labels and recorded
configurations. These identifiers are preserved so filenames, splits, and
instrument attribution remain consistent.

The final recipe uses BEiT base patch16 at 384 pixels, seed 42, a
class-stratified 80/10/10 split, a training-only cap of 2,048 images per class,
45 epochs with a 60-epoch cosine horizon, legacy [0,1] scaling, training-only
uniform D4 augmentation, and effective-number class-balanced cross-entropy
(beta 0.999). SGD uses learning rate 0.0001 and momentum 0.9. Validation balanced
accuracy selects the checkpoint; the held-out test is evaluated afterward.

```bash
python training/train_dataset_final.py \
  --dataset /path/to/linnaeus475-preprocessed \
  --output-dir /path/to/new-run \
  --cap 2048 --epochs 45 --scheduler-epochs 60 --seed 42 \
  --normalization legacy --augmentation d4
```

For the instrument-stratified comparison, add `--instrument-balanced` and
`--reference-split-manifest
experiments/linnaeus475/standard/split_manifest.pkl`, using the same ordered
image collection as the standard experiment. The saved configuration and
split manifest describe the particular collection used by each experiment.

The cap-selection figure regenerates directly from the saved sweep results
without training. The legacy trainer is excluded from this publication
snapshot. The cap sweep used an 80/20 training/validation split; it should not
be confused with the final trainer's 80/10/10 protocol.

To repeat the normalization/augmentation factorial comparison, first prepare
the shared split, then run the four arms with the final trainer:

```bash
PYTHONPATH=. python experiments/augmentation-ablation/prepare_ablation_split.py \
  --dataset /path/to/linnaeus475-preprocessed --runs-root /path/to/new-ablation
ABLATION_ARMS="A B C D" DATASET=/path/to/linnaeus475-preprocessed \
  RUNS_ROOT=/path/to/new-ablation TRAINER="$PWD/training/train_dataset_final.py" \
  bash experiments/augmentation-ablation/run_ablation_queue.sh
```

These runs use `--skip-test` so selection between arms does not use test results.

## Build Linnaeus475

Arrange the preprocessed source datasets under one directory. The builder's
`SOURCE_DIRECTORIES` lists the expected names. Blank target labels in the CSV
are excluded; retained source classes are merged into their mapped target
taxonomy folders, with collision-safe filenames.

```bash
python label-mappings/build_linnaeus_preprocessed.py \
  --sources /path/to/source-datasets \
  --destination-root /path/to/output \
  --mode copy --dry-run
```

Remove `--dry-run` to build. Use `--mode hardlink` only when sources and
destination share a filesystem. Missing retained classes fail explicitly;
do not use `--allow-missing` for a production build.

## Regenerate manuscript figures

Run from the repository root. The necessary compact inputs are bundled;
training and access to a sibling checkout are not required.

| Figure | Command |
| --- | --- |
| 3: taxonomic rank distribution | `python figures/taxonomic_rank_bar_chart.py` |
| 4: interactive radial taxonomy tree | `python figures/radial_tree.py` |
| 5: preprocessing pipeline | `python figures/preprocessing_pipeline_figure.py` |
| 6: training-cap selection | `python figures/plot_cap_selection.py` |
| 7: training and validation curves | `python figures/plot_all_validation.py` |
| 8: taxonomy-ordered confusion panels | `python figures/confusion_matrix_taxonomy_panels.py` |
| 9: taxonomic error depth | `python figures/cdf_incorrect_predictions.py` |
| 10: training support and accuracy | `python figures/class_count_vs_accuracy_and_stats.py` |

Outputs are written to `publication-figures/`. The radial tree is an interactive
SVG; optional PNG conversion requires `rsvg-convert`. Native image inputs are
preserved under `publication-inputs/images/preprocessing/` (Figure 5) and
`publication-inputs/images/confusion-panels/` (Figure 8), separately from
generated figures.

The Graphviz-based radial-tree PNG can vary between identical runs, including
with the original generator. Its node identities, labels, and colors were
verified unchanged after reorganizing the scripts.

`figures/plot_instrument_performance.py` additionally computes the instrument comparison.
It requires the two large `test_predictions.csv` exports in the standard and
instrument-stratified experiment directories. Those exports are excluded from
Git; their corresponding compact test metrics and confusion matrices are
included. The instrument comparison for manuscript Table 6 is included as
`experiments/linnaeus475/instrument-stratified/instrument_performance_comparison.csv`.

## License

See `LICENSE` for the code license. Source image datasets retain their respective
licenses and attribution requirements; including example images does not
relicense the underlying datasets.
