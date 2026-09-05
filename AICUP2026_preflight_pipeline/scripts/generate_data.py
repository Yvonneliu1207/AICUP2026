#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from aicup_pipeline.generation import DEFECT_KNOWLEDGE, DataGenerationEngine, MockPanelFactory
from aicup_pipeline.utils import iter_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone synthetic-data generation engine")
    parser.add_argument("--clean-dir", type=Path, help="Directory containing clean panel images")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--classes", nargs="+", default=list(DEFECT_KNOWLEDGE))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--bootstrap-clean", type=int, default=10)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--grid-rows", type=int, default=6)
    parser.add_argument("--grid-cols", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    clean_dir = args.clean_dir.resolve() if args.clean_dir else output_dir / "_bootstrap_clean"
    clean_paths = list(iter_images(clean_dir)) if clean_dir.exists() else []
    if not clean_paths:
        factory = MockPanelFactory(
            width=args.width,
            height=args.height,
            grid_rows=args.grid_rows,
            grid_cols=args.grid_cols,
            seed=args.seed,
        )
        clean_paths = factory.write_dataset(clean_dir, args.bootstrap_clean)
        print(f"Created {len(clean_paths)} mock clean panels under {clean_dir}")

    engine = DataGenerationEngine(
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        seed=args.seed,
    )
    outputs = engine.generate_dataset(
        clean_dir=clean_dir,
        output_dir=output_dir,
        count=args.count,
        defect_types=args.classes,
        train_ratio=args.train_ratio,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
