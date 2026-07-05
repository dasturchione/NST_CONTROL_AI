"""Train a YOLO detector for water-meter display regions.

Usage (from the project root, with the venv active)::

    python scripts/train_yolo.py --epochs 100 --model yolov8n.pt

On success the best weights are copied to ``models/weights/meter_yolo.pt``,
which is the path the application loads when ``DETECTOR_BACKEND=yolo``.

Requires the ML extras: ``pip install -r requirements-ml.txt``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Ensure the project root is importable and paths resolve regardless of cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CONFIG = PROJECT_ROOT / "datasets" / "meter" / "data.yaml"
OUTPUT_WEIGHTS = PROJECT_ROOT / "models" / "weights" / "meter_yolo.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the meter YOLO detector.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model / weights to start from.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu", help='"cpu" or "cuda:0".')
    parser.add_argument("--name", default="meter_display", help="Run name under runs/detect/.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not DATA_CONFIG.exists():
        print(f"Dataset config not found: {DATA_CONFIG}", file=sys.stderr)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "ultralytics is not installed. Run: pip install -r requirements-ml.txt",
            file=sys.stderr,
        )
        return 1

    model = YOLO(args.model)
    results = model.train(
        data=str(DATA_CONFIG),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.exists():
        print(f"Training finished but best weights missing: {best}", file=sys.stderr)
        return 1

    OUTPUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, OUTPUT_WEIGHTS)
    print(f"Best weights copied to {OUTPUT_WEIGHTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
