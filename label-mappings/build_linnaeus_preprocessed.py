#!/usr/bin/env python3
"""Assemble a merged Linnaeus preprocessed dataset from the source mapping."""

import argparse
import csv
import ctypes
import hashlib
import os
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parent
DEFAULT_MAPPING = HERE / "source_to_linnaeus_mapping.csv"
DEFAULT_SOURCES = DATA_ROOT / "datasets-from-azure"
DEFAULT_DESTINATION_ROOT = DATA_ROOT / "datasets-preprocessed"
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SOURCE_DIRECTORIES = {
    "flowcamnet": ("flowcamnet93-preprocessed", "flowcamnet-preprocessed"),
    "hboi19": ("hboi19-preprocessed",),
    "isiisnet": ("isiisnet-preprocessed", "isiisnet32-preprocessed"),
    "kaggle38": ("kaggle38-preprocessed",),
    "kaggle83": ("kaggle83-preprocessed",),
    "noaa38": ("noaa38-preprocessed",),
    "pmid23": ("pmid23-preprocessed",),
    "syke51": ("syke51-preprocessed",),
    "uvp66": ("uvp66-preprocessed",),
    "whoi22": ("whoi22-preprocessed",),
    "whoi79": ("whoi79-preprocessed",),
    "zoolake35": ("zoolake35-preprocessed",),
    "zooscan20": ("zooscan20-preprocessed",),
    "zooscan93": ("zooscan93-preprocessed",),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--destination-root", type=Path, default=DEFAULT_DESTINATION_ROOT)
    parser.add_argument("--mode", choices=("clone", "copy", "hardlink"), default="copy")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Build with unresolved retained sources omitted (strict failure is the default)",
    )
    return parser.parse_args()


def normalized_class(name):
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", ascii_name.lower())


def locate_dataset_root(sources, dataset):
    matches = [sources / name for name in SOURCE_DIRECTORIES[dataset] if (sources / name).is_dir()]
    if not matches:
        expected = ", ".join(SOURCE_DIRECTORIES[dataset])
        raise FileNotFoundError(f"{dataset}: expected one of [{expected}] under {sources}")
    if len(matches) > 1:
        raise ValueError(f"{dataset}: multiple candidate source directories: {matches}")
    return matches[0]


def class_directories(sources):
    directories = {}
    roots = {}
    for dataset in SOURCE_DIRECTORIES:
        dataset_root = locate_dataset_root(sources, dataset)
        roots[dataset] = dataset_root
        index = {}
        for path in dataset_root.iterdir():
            if not path.is_dir():
                continue
            key = normalized_class(path.name)
            if key in index:
                raise ValueError(
                    f"{dataset}: class directories normalize to the same name: "
                    f"{index[key]} and {path}"
                )
            index[key] = path
        directories[dataset] = index
    return roots, directories


def split_source_label(source_label):
    if "/" in source_label:
        return source_label.split("/", 1)
    return source_label.split("-", 1)


def resolve_source(source_label, directories):
    dataset, class_name = split_source_label(source_label)
    return directories[dataset][normalized_class(class_name)]


def validate_mapping_header(rows):
    if not rows:
        raise ValueError("Mapping is empty")
    required = {"source_label", "target_label"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Mapping is missing columns: {sorted(missing)}")
    duplicate_sources = [
        source for source, count in Counter(row["source_label"] for row in rows).items()
        if count > 1
    ]
    if duplicate_sources:
        raise ValueError(f"Duplicate source labels in mapping: {duplicate_sources}")


def image_files(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def destination_name(source_label, source_file):
    source_hash = hashlib.sha1(source_label.encode("utf-8")).hexdigest()[:10]
    dataset = source_label.split("/", 1)[0] if "/" in source_label else source_label.split("-", 1)[0]
    name = f"{dataset}-{source_hash}__{source_file.name}"
    if len(name.encode("utf-8")) <= 255:
        return name
    file_hash = hashlib.sha1(source_file.name.encode("utf-8")).hexdigest()
    return f"{dataset}-{source_hash}__{file_hash}{source_file.suffix.lower()}"


def clone_file(source, destination):
    if not hasattr(ctypes.CDLL(None), "clonefile"):
        raise OSError("clone mode requires macOS APFS; use --mode copy or --mode hardlink")
    libc = ctypes.CDLL(None, use_errno=True)
    clonefile = libc.clonefile
    clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    clonefile.restype = ctypes.c_int
    result = clonefile(os.fsencode(source), os.fsencode(destination), 0)
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), destination)


def transfer_file(source, destination, mode):
    if mode == "clone":
        clone_file(source, destination)
    elif mode == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def main():
    args = parse_args()
    with args.mapping.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    validate_mapping_header(rows)

    targets = sorted({row["target_label"] for row in rows if row["target_label"]})
    destination = args.destination_root / f"linnaeus{len(targets)}-preprocessed"
    staging = destination.with_name(f".{destination.name}.building")
    if destination.exists() or staging.exists():
        raise SystemExit(f"Destination or staging path already exists: {destination} / {staging}")

    try:
        source_roots, directories = class_directories(args.sources)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    resolved = []
    missing = []
    image_count = 0
    dataset_counts = Counter()
    destination_names = set()
    for row in rows:
        if not row["target_label"]:
            continue
        source_label = row["source_label"]
        try:
            source_directory = resolve_source(source_label, directories)
        except KeyError as error:
            missing.append(f"{source_label}: unknown mapping key {error}")
            continue
        if not source_directory.is_dir():
            missing.append(f"{source_label}: {source_directory}")
            continue
        files = image_files(source_directory)
        if not files:
            missing.append(f"{source_label}: no images in {source_directory}")
            continue
        for source_file in files:
            key = (row["target_label"], destination_name(source_label, source_file))
            if key in destination_names:
                raise ValueError(f"Destination filename collision: {key}")
            destination_names.add(key)
        resolved.append((row, files))
        image_count += len(files)
        dataset, _ = split_source_label(source_label)
        dataset_counts[dataset] += len(files)

    if missing and not args.allow_missing:
        raise SystemExit("Unresolved source classes:\n" + "\n".join(missing))

    removed_count = sum(not row["target_label"] for row in rows)
    print(f"Mapping rows: {len(rows)} ({removed_count} removed)")
    print(f"Target classes: {len(targets)}")
    print(f"Images to transfer: {image_count}")
    for dataset, count in sorted(dataset_counts.items()):
        print(f"  {dataset:12s}: {count:10d}  ({source_roots[dataset]})")
    print(f"Destination: {destination}")
    print(f"Mode: {args.mode}")
    if missing:
        print(f"WARNING: {len(missing)} retained source classes are unresolved:")
        for item in missing:
            print(f"  {item}")
    if args.dry_run:
        print("Dry run complete; no files written.")
        return

    args.destination_root.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=False)
    for target in targets:
        (staging / target).mkdir()

    with (staging / "_build_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("source_label", "source_directory", "target_label", "image_count"),
        )
        writer.writeheader()
        for row, files in resolved:
            writer.writerow({
                "source_label": row["source_label"],
                "source_directory": str(files[0].parent),
                "target_label": row["target_label"],
                "image_count": len(files),
            })

    transferred = 0
    for row, files in resolved:
        target_directory = staging / row["target_label"]
        for source_file in files:
            output = target_directory / destination_name(row["source_label"], source_file)
            transfer_file(source_file, output, args.mode)
            transferred += 1
            if transferred % 10000 == 0:
                print(f"Transferred {transferred}/{image_count} images", flush=True)

    staging.rename(destination)
    print(f"Finished: {transferred} images across {len(targets)} classes in {destination}")


if __name__ == "__main__":
    main()