import argparse
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def normalize_class_name(name: str) -> str:
    return name.lower().replace(" ", "-")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Copy ISIISNet images into the Harbor Branch dataset layout."
    )
    parser.add_argument("source_dir", help="Source ISIISNet imgs directory")
    parser.add_argument("target_dir", help="Destination dataset directory")
    return parser.parse_args()


def count_images(directory: Path) -> int:
    return sum(
        1 for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def main():
    args = parse_args()
    source_dir = Path(args.source_dir).expanduser().resolve()
    target_dir = Path(args.target_dir).expanduser().resolve()

    if not source_dir.is_dir():
        raise SystemExit(f"Source directory does not exist: {source_dir}")

    if target_dir.exists():
        raise SystemExit(f"Target directory already exists: {target_dir}")

    class_dirs = sorted(path for path in source_dir.iterdir() if path.is_dir())
    if not class_dirs:
        raise SystemExit(f"No class directories found in: {source_dir}")

    target_dir.mkdir(parents=True, exist_ok=False)

    print(f"Copying {len(class_dirs)} class directories from {source_dir}")
    total_images = 0

    for class_dir in class_dirs:
        normalized_name = normalize_class_name(class_dir.name)
        destination = target_dir / normalized_name
        shutil.copytree(class_dir, destination)
        image_count = count_images(destination)
        total_images += image_count
        print(f"{class_dir.name} -> {normalized_name}: {image_count} images")

    print(f"Finished copying {len(class_dirs)} classes and {total_images} images to {target_dir}")


if __name__ == "__main__":
    main()