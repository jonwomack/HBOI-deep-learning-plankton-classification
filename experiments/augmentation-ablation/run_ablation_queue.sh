#!/usr/bin/env bash
set -euo pipefail

: "${ABLATION_ARMS:?Set ABLATION_ARMS to a space-separated arm list}"
DATASET=${DATASET:-/data/datasets-preprocessed/linnaeus475-preprocessed}
RUNS_ROOT=${RUNS_ROOT:-/data/runs}
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
TRAINER=${TRAINER:-$REPO_ROOT/training/train_dataset_final.py}
LOG=${ABLATION_QUEUE_LOG:-$HOME/ablation_queue.log}

echo "=== ablation queue start $(date -Is): $ABLATION_ARMS ===" | tee -a "$LOG"
for arm in $ABLATION_ARMS; do
    case "$arm" in
        A) normalization=legacy; augmentation=none ;;
        B) normalization=beit;   augmentation=none ;;
        C) normalization=legacy; augmentation=d4 ;;
        D) normalization=beit;   augmentation=d4 ;;
        *) echo "Unknown arm: $arm" | tee -a "$LOG"; exit 2 ;;
    esac

    output_dir="$RUNS_ROOT/augmentation_ablation_cap2048_arm_$arm"
    marker="$output_dir/.validation_complete"
    if [[ -f "$marker" ]]; then
        echo "$(date -Is) arm $arm already complete" | tee -a "$LOG"
        continue
    fi

    echo "$(date -Is) starting arm $arm ($normalization, $augmentation)" | tee -a "$LOG"
    python3 "$TRAINER" \
        --dataset "$DATASET" \
        --output-dir "$output_dir" \
        --cap 2048 \
        --epochs 45 \
        --scheduler-epochs 60 \
        --seed 42 \
        --normalization "$normalization" \
        --augmentation "$augmentation" \
        --skip-test \
        2>&1 | tee -a "$output_dir/train.log"
    touch "$marker"
    echo "$(date -Is) completed arm $arm" | tee -a "$LOG"
done
echo "=== ablation queue complete $(date -Is) ===" | tee -a "$LOG"