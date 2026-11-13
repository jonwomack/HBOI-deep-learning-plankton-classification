#!/usr/bin/env python3
"""Train one dataset with the final fixed-cap evaluation protocol.

The split is deterministic and stratified per class. The per-class cap is
applied only to training samples; validation and test partitions are uncapped.
Validation balanced accuracy selects the checkpoint, and the held-out test set
is evaluated once after training is complete.
"""
import argparse
import copy
import csv
import json
import os
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="ImageFolder dataset root")
    parser.add_argument("--output-dir", required=True, help="Run output directory")
    parser.add_argument("--cap", required=True, type=int, help="Maximum training samples per class")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="beit_base_patch16_384")
    parser.add_argument(
        "--instrument-balanced",
        action="store_true",
        help="Balance capped training samples across instruments within each class",
    )
    parser.add_argument(
        "--reference-split-manifest",
        help="Original manifest whose validation and test indices must be preserved",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--cb-beta", type=float, default=0.999)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--gradient-clip-norm", type=float)
    parser.add_argument(
        "--normalization", choices=("legacy", "beit"), default="legacy"
    )
    parser.add_argument(
        "--augmentation", choices=("none", "d4"), default="none"
    )
    parser.add_argument(
        "--scheduler-epochs",
        type=int,
        help="Cosine schedule horizon; defaults to --epochs",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Finish after validation so the held-out test remains sealed",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create and validate split artifacts without starting training",
    )
    return parser.parse_args()


class RandomD4:
    """Choose uniformly from the eight lossless symmetries of a square."""

    operations = (
        None,
        Image.Transpose.ROTATE_90,
        Image.Transpose.ROTATE_180,
        Image.Transpose.ROTATE_270,
        Image.Transpose.FLIP_LEFT_RIGHT,
        Image.Transpose.FLIP_TOP_BOTTOM,
        Image.Transpose.TRANSPOSE,
        Image.Transpose.TRANSVERSE,
    )

    def __call__(self, image):
        operation = random.choice(self.operations)
        return image if operation is None else image.transpose(operation)


def build_transform(normalization, augmentation="none"):
    operations = []
    if augmentation == "d4":
        operations.append(RandomD4())
    operations.append(transforms.ToTensor())
    if normalization == "beit":
        operations.append(
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            )
        )
    return transforms.Compose(operations)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def allocate_class_split(class_indices, rng):
    """Return train/validation/test indices, prioritizing a usable test split."""
    indices = np.asarray(class_indices, dtype=np.int64).copy()
    rng.shuffle(indices)
    count = len(indices)
    if count == 1:
        return indices, indices[:0], indices[:0]
    if count == 2:
        return indices[:1], indices[:0], indices[1:]

    validation_count = max(1, int(round(count * 0.10)))
    test_count = max(1, int(round(count * 0.10)))
    while count - validation_count - test_count < 1:
        if validation_count >= test_count and validation_count > 1:
            validation_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            break
    train_count = count - validation_count - test_count
    return (
        indices[:train_count],
        indices[train_count:train_count + validation_count],
        indices[train_count + validation_count:],
    )


def build_split(targets, class_names, cap, seed):
    split_rng = np.random.RandomState(seed)
    cap_rng = np.random.RandomState(seed)
    train_parts = []
    validation_parts = []
    test_parts = []
    rows = []

    for class_id, class_name in enumerate(class_names):
        class_indices = np.flatnonzero(targets == class_id)
        train_indices, validation_indices, test_indices = allocate_class_split(
            class_indices, split_rng
        )
        uncapped_train_count = len(train_indices)
        if len(train_indices) > cap:
            train_indices = cap_rng.choice(train_indices, size=cap, replace=False)
        train_parts.append(train_indices)
        validation_parts.append(validation_indices)
        test_parts.append(test_indices)
        rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "total": len(class_indices),
            "uncapped_train": uncapped_train_count,
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        })

    return {
        "train": np.sort(np.concatenate(train_parts)),
        "validation": np.sort(np.concatenate(validation_parts)),
        "test": np.sort(np.concatenate(test_parts)),
        "rows": rows,
    }


def instrument_from_path(image_path):
    match = SOURCE_PATTERN.match(Path(image_path).name)
    if not match:
        raise ValueError(f"Image path has no source prefix: {image_path}")
    source = match.group(1)
    if source not in SOURCE_TO_INSTRUMENT:
        raise ValueError(f"Unmapped source prefix: {source}")
    return SOURCE_TO_INSTRUMENT[source]


def water_fill_allocations(capacities, budget, rng):
    allocations = {instrument: 0 for instrument in capacities}
    tie_order = list(sorted(capacities))
    rng.shuffle(tie_order)

    while budget:
        eligible = [
            instrument for instrument in tie_order
            if allocations[instrument] < capacities[instrument]
        ]
        if not eligible:
            break
        share, remainder = divmod(budget, len(eligible))
        if share == 0:
            for instrument in eligible[:remainder]:
                allocations[instrument] += 1
            break
        distributed = 0
        for instrument in eligible:
            available = capacities[instrument] - allocations[instrument]
            amount = min(share, available)
            allocations[instrument] += amount
            distributed += amount
        budget -= distributed

    return allocations


def build_instrument_balanced_split(
    targets, samples, class_names, cap, seed, reference_split
):
    split_rng = np.random.RandomState(seed)
    sample_rng = np.random.RandomState(seed)
    train_parts = []
    validation_parts = []
    test_parts = []
    rows = []
    instrument_rows = []

    for class_id, class_name in enumerate(class_names):
        class_indices = np.flatnonzero(targets == class_id)
        train_indices, validation_indices, test_indices = allocate_class_split(
            class_indices, split_rng
        )
        uncapped_train_count = len(train_indices)
        grouped_indices = defaultdict(list)
        for index in train_indices:
            grouped_indices[instrument_from_path(samples[index][0])].append(index)

        capacities = {
            instrument: len(indices)
            for instrument, indices in grouped_indices.items()
        }
        allocations = water_fill_allocations(
            capacities, min(cap, uncapped_train_count), sample_rng
        )
        selected = []
        for instrument in sorted(grouped_indices):
            indices = np.asarray(grouped_indices[instrument], dtype=np.int64)
            allocation = allocations[instrument]
            if allocation < len(indices):
                indices = sample_rng.choice(indices, size=allocation, replace=False)
            selected.extend(indices.tolist())
            instrument_rows.append({
                "class_id": class_id,
                "class_name": class_name,
                "instrument": instrument,
                "available_train": capacities[instrument],
                "selected_train": allocation,
            })

        train_parts.append(np.asarray(selected, dtype=np.int64))
        validation_parts.append(validation_indices)
        test_parts.append(test_indices)
        rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "total": len(class_indices),
            "uncapped_train": uncapped_train_count,
            "train": len(selected),
            "validation": len(validation_indices),
            "test": len(test_indices),
        })

    validation = np.sort(np.concatenate(validation_parts))
    test = np.sort(np.concatenate(test_parts))
    if not np.array_equal(validation, reference_split["validation"]):
        raise RuntimeError("Regenerated validation indices differ from reference split")
    if not np.array_equal(test, reference_split["test"]):
        raise RuntimeError("Regenerated test indices differ from reference split")

    return {
        "train": np.sort(np.concatenate(train_parts)),
        "validation": validation,
        "test": test,
        "rows": rows,
        "instrument_rows": instrument_rows,
    }


def load_or_create_split(
    path, targets, samples, class_names, cap, seed,
    instrument_balanced=False, reference_split_path=None,
):
    if path.exists():
        with path.open("rb") as handle:
            saved = pickle.load(handle)
        expected = {
            "sample_count": len(targets),
            "class_names": list(class_names),
            "cap": cap,
            "seed": seed,
            "instrument_balanced": instrument_balanced,
        }
        for key, value in expected.items():
            if saved.get(key) != value:
                raise RuntimeError(f"Existing split manifest has incompatible {key}")
        return saved

    if instrument_balanced:
        if reference_split_path is None:
            raise RuntimeError(
                "--reference-split-manifest is required with --instrument-balanced"
            )
        with reference_split_path.open("rb") as handle:
            reference_split = pickle.load(handle)
        split = build_instrument_balanced_split(
            targets, samples, class_names, cap, seed, reference_split
        )
    else:
        split = build_split(targets, class_names, cap, seed)
    split.update({
        "sample_count": len(targets),
        "class_names": list(class_names),
        "cap": cap,
        "seed": seed,
        "instrument_balanced": instrument_balanced,
    })
    with path.open("wb") as handle:
        pickle.dump(split, handle)
    return split


def write_split_summary(path, rows):
    fieldnames = [
        "class_id", "class_name", "total", "uncapped_train",
        "train", "validation", "test",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_instrument_summary(path, rows):
    fieldnames = [
        "class_id", "class_name", "instrument",
        "available_train", "selected_train",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_loader(dataset, indices, batch_size, workers, shuffle):
    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


def evaluate(model, loader, criterion, device):
    model.eval()
    losses = []
    labels = []
    predictions = []
    with torch.no_grad():
        for inputs, batch_labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                outputs = model(inputs)
                loss = criterion(outputs, batch_labels)
            losses.append(loss.item())
            labels.extend(batch_labels.cpu().numpy())
            predictions.extend(outputs.argmax(dim=1).cpu().numpy())
    return float(np.mean(losses)), np.asarray(labels), np.asarray(predictions)


def metric_values(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_precision": precision_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "weighted_precision": precision_score(
            labels, predictions, average="weighted", zero_division=0
        ),
        "weighted_recall": recall_score(
            labels, predictions, average="weighted", zero_division=0
        ),
        "weighted_f1": f1_score(
            labels, predictions, average="weighted", zero_division=0
        ),
    }


def save_checkpoint(path, state):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def main():
    args = parse_args()
    if args.cap <= 0:
        raise SystemExit("--cap must be positive")
    if args.scheduler_epochs is None:
        args.scheduler_epochs = args.epochs
    if args.scheduler_epochs < args.epochs:
        raise SystemExit("--scheduler-epochs must be at least --epochs")
    if args.warmup_epochs < 0:
        raise SystemExit("--warmup-epochs cannot be negative")
    if args.warmup_epochs >= args.scheduler_epochs:
        raise SystemExit("--warmup-epochs must be less than --scheduler-epochs")
    if args.gradient_clip_norm is not None and args.gradient_clip_norm <= 0:
        raise SystemExit("--gradient-clip-norm must be positive")

    dataset_path = Path(args.dataset).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    model_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    completed_marker = output_dir / "test_metrics.json"
    if completed_marker.exists():
        print(f"Run already complete: {completed_marker}")
        return

    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    dataset = datasets.ImageFolder(root=dataset_path)
    targets = np.asarray(dataset.targets, dtype=np.int64)
    num_classes = len(dataset.classes)
    split = load_or_create_split(
        output_dir / "split_manifest.pkl",
        targets,
        dataset.samples,
        dataset.classes,
        args.cap,
        args.seed,
        args.instrument_balanced,
        Path(args.reference_split_manifest).expanduser().resolve()
        if args.reference_split_manifest else None,
    )
    write_split_summary(output_dir / "split_summary.csv", split["rows"])
    if args.instrument_balanced:
        write_instrument_summary(
            output_dir / "instrument_split_summary.csv",
            split["instrument_rows"],
        )
    with (output_dir / "run_config.json").open("w") as handle:
        json.dump({
            **vars(args),
            "dataset": str(dataset_path),
            "output_dir": str(output_dir),
            "num_classes": num_classes,
            "total_samples": len(dataset),
            "train_samples": len(split["train"]),
            "validation_samples": len(split["validation"]),
            "test_samples": len(split["test"]),
            "class_names": dataset.classes,
        }, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        f"Dataset={dataset_path.name} classes={num_classes} total={len(dataset)} "
        f"train={len(split['train'])} validation={len(split['validation'])} "
        f"test={len(split['test'])} cap={args.cap}"
    )

    if not len(split["validation"]) or not len(split["test"]):
        raise RuntimeError("Dataset is too small to create validation and test partitions")
    if args.prepare_only:
        print("Split preparation complete; training skipped.")
        return

    train_dataset = copy.copy(dataset)
    train_dataset.transform = build_transform(
        args.normalization, args.augmentation
    )
    evaluation_dataset = copy.copy(dataset)
    evaluation_dataset.transform = build_transform(args.normalization)
    train_loader = make_loader(
        train_dataset, split["train"], args.batch_size, args.workers, shuffle=True
    )
    validation_loader = make_loader(
        evaluation_dataset,
        split["validation"],
        args.batch_size,
        args.workers,
        shuffle=False,
    )
    test_loader = make_loader(
        evaluation_dataset,
        split["test"],
        args.batch_size,
        args.workers,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.model, pretrained=True, num_classes=num_classes).to(device)

    counts = np.bincount(targets[split["train"]], minlength=num_classes).astype(np.float64)
    effective_number = np.where(counts > 0, 1.0 - np.power(args.cb_beta, counts), 1.0)
    weights = (1.0 - args.cb_beta) / effective_number
    weights[counts == 0] = 0.0
    present = counts > 0
    weights[present] *= present.sum() / weights[present].sum()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    optimizer = optim.SGD(
        model.parameters(), lr=args.learning_rate, momentum=args.momentum
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.scheduler_epochs - args.warmup_epochs
    )
    if args.warmup_epochs:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            total_iters=args.warmup_epochs,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[args.warmup_epochs],
        )
    else:
        scheduler = cosine_scheduler

    latest_path = model_dir / "latest.pth"
    best_path = model_dir / "best.pth"
    start_epoch = 0
    best_validation_balanced_accuracy = -1.0
    if latest_path.exists():
        print(f"Loading checkpoint from {latest_path}")
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_validation_balanced_accuracy = checkpoint[
            "best_validation_balanced_accuracy"
        ]

    metrics_path = output_dir / "validation_metrics.csv"
    metrics_fields = [
        "epoch", "train_loss", "train_accuracy", "validation_loss",
        "validation_accuracy", "validation_balanced_accuracy", "validation_macro_f1",
        "learning_rate", "max_batch_loss", "max_gradient_norm",
    ]
    if not metrics_path.exists():
        with metrics_path.open("w", newline="") as handle:
            csv.DictWriter(handle, fieldnames=metrics_fields).writeheader()

    for epoch in range(start_epoch, args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}")
        model.train()
        train_losses = []
        gradient_norms = []
        train_correct = 0
        train_total = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.gradient_clip_norm
                if args.gradient_clip_norm is not None else float("inf"),
            )
            gradient_norms.append(float(gradient_norm))
            optimizer.step()
            train_losses.append(loss.item())
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += len(labels)

        validation_loss, validation_labels, validation_predictions = evaluate(
            model, validation_loader, criterion, device
        )
        validation_metrics = metric_values(validation_labels, validation_predictions)
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "train_accuracy": train_correct / train_total,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_balanced_accuracy": validation_metrics["balanced_accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "max_batch_loss": float(np.max(train_losses)),
            "max_gradient_norm": float(np.max(gradient_norms)),
        }
        with metrics_path.open("a", newline="") as handle:
            csv.DictWriter(handle, fieldnames=metrics_fields).writerow(row)

        if validation_metrics["balanced_accuracy"] > best_validation_balanced_accuracy:
            best_validation_balanced_accuracy = validation_metrics["balanced_accuracy"]
            save_checkpoint(best_path, {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_validation_balanced_accuracy": best_validation_balanced_accuracy,
                "args": vars(args),
                "class_names": dataset.classes,
            })

        scheduler.step()
        save_checkpoint(latest_path, {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_validation_balanced_accuracy": best_validation_balanced_accuracy,
            "args": vars(args),
            "class_names": dataset.classes,
        })

    if args.skip_test:
        print("Training finished; held-out test evaluation skipped.")
        return

    print(f"Evaluating held-out test set with {best_path}")
    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_loss, test_labels, test_predictions = evaluate(
        model, test_loader, criterion, device
    )
    test_metrics = metric_values(test_labels, test_predictions)
    test_metrics.update({
        "loss": test_loss,
        "best_epoch": best_checkpoint["epoch"] + 1,
        "best_validation_balanced_accuracy": best_checkpoint[
            "best_validation_balanced_accuracy"
        ],
        "test_samples": len(test_labels),
        "cap": args.cap,
        "seed": args.seed,
    })

    all_class_ids = list(range(num_classes))
    with (output_dir / "test_confusion_matrix.pkl").open("wb") as handle:
        pickle.dump({
            "matrix": confusion_matrix(
                test_labels, test_predictions, labels=all_class_ids
            ),
            "classes": all_class_ids,
            "class_names": dataset.classes,
        }, handle)
    with (output_dir / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "sample_index", "image_path", "true_class_id", "predicted_class_id",
        ])
        for sample_index, true_id, predicted_id in zip(
            split["test"], test_labels, test_predictions
        ):
            writer.writerow([
                sample_index,
                dataset.samples[int(sample_index)][0],
                true_id,
                predicted_id,
            ])

    per_class_precision = precision_score(
        test_labels,
        test_predictions,
        labels=all_class_ids,
        average=None,
        zero_division=0,
    )
    per_class_recall = recall_score(
        test_labels,
        test_predictions,
        labels=all_class_ids,
        average=None,
        zero_division=0,
    )
    per_class_f1 = f1_score(
        test_labels,
        test_predictions,
        labels=all_class_ids,
        average=None,
        zero_division=0,
    )
    test_support = np.bincount(test_labels, minlength=num_classes)
    with (output_dir / "test_class_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "class_id", "class_name", "support", "precision", "recall", "f1",
        ])
        for class_id, class_name in enumerate(dataset.classes):
            writer.writerow([
                class_id,
                class_name,
                int(test_support[class_id]),
                per_class_precision[class_id],
                per_class_recall[class_id],
                per_class_f1[class_id],
            ])
    with completed_marker.open("w") as handle:
        json.dump(test_metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(test_metrics, indent=2, sort_keys=True))
    print("Training and held-out test evaluation finished.")


if __name__ == "__main__":
    main()