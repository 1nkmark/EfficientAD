#!/usr/bin/env python3
"""Create size-normalized, test-only views for Phase 1 synthetic anomalies.

Raw images are never changed.  The generated files are derived experiment
inputs and keep the source relative paths and filenames.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def normalize_directory(source: Path, destination: Path, size: tuple[int, int]) -> int:
    source = source.resolve()
    destination = destination.resolve()
    if source == destination:
        raise ValueError("destination must be separate from the raw source")
    paths = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not paths:
        raise ValueError(f"No images in {source}")
    destination.mkdir(parents=True, exist_ok=True)
    for path in paths:
        relative = path.relative_to(source)
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            converted = image.convert("RGB")
            if converted.size != size:
                converted = converted.resize(size, Image.Resampling.BILINEAR)
            converted.save(output)
            converted.close()
        with Image.open(output) as check:
            if check.size != size:
                raise ValueError(f"Unexpected output size for {output}: {check.size}")
    return len(paths)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--target-width", type=int, default=2448)
    parser.add_argument("--target-height", type=int, default=1718)
    parser.add_argument("--sample", action="append", required=True,
                        choices=["phase1_sample2", "phase1_sample4"])
    args = parser.parse_args(argv)
    if args.target_width < 1 or args.target_height < 1:
        parser.error("target dimensions must be positive")
    size = (args.target_width, args.target_height)
    total = 0
    for sample in args.sample:
        count = normalize_directory(
            args.source_root / sample / "synthetic_NG",
            args.output_root / sample / "synthetic_NG",
            size,
        )
        print(f"{sample}: {count} images -> {size[0]}x{size[1]}")
        total += count
    print(f"total: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

