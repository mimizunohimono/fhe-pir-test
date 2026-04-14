"""Copy the first image of each Caltech101 category into a query_images folder.

Usage:
    python scripts/create_query_images.py \
        --source caltech101/101_ObjectCategories \
        --output query_images
"""

import argparse
from pathlib import Path


def copy_first_images(source_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {source_dir}")

    categories = sorted([p for p in source_dir.iterdir() if p.is_dir()])
    if not categories:
        raise ValueError(f"No category directories found under: {source_dir}")

    for category_dir in categories:
        source_image = category_dir / "image_0001.jpg"
        if not source_image.exists():
            print(f"Skipping {category_dir.name}: image_0001.jpg not found")
            continue

        target_image = output_dir / f"{category_dir.name}.jpg"
        target_image.write_bytes(source_image.read_bytes())
        print(f"Copied {source_image} -> {target_image}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy image_0001.jpg from each Caltech101 category into query_images.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("caltech101/101_ObjectCategories"),
        help="Path to the Caltech101 category root directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("query_images"),
        help="Directory where category query images will be written.",
    )

    args = parser.parse_args()
    copy_first_images(args.source, args.output)


if __name__ == "__main__":
    main()
