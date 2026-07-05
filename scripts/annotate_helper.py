"""Helper to create and preview a YOLO label from pixel box corners.

Given an image and the pixel corners of the display region, this:
  1. writes the YOLO-format label file next to (or into labels/) the image, and
  2. saves a preview image with the box drawn, so you can verify it.

Usage::

    python scripts/annotate_helper.py IMAGE X1 Y1 X2 Y2 [--class 0] [--preview OUT]

Example (Kamstrup sample)::

    python scripts/annotate_helper.py uploads/image.jpg 252 122 368 160 --preview preview.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def to_yolo(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[float, ...]:
    """Convert pixel corners to normalised YOLO (xc, yc, bw, bh)."""

    xc = ((x1 + x2) / 2) / w
    yc = ((y1 + y2) / 2) / h
    bw = abs(x2 - x1) / w
    bh = abs(y2 - y1) / h
    return round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("x1", type=int)
    ap.add_argument("y1", type=int)
    ap.add_argument("x2", type=int)
    ap.add_argument("y2", type=int)
    ap.add_argument("--class", dest="cls", type=int, default=0)
    ap.add_argument("--preview", default=None, help="Path to save a preview with the box.")
    args = ap.parse_args()

    img_path = Path(args.image)
    buffer = np.fromfile(str(img_path), dtype=np.uint8)  # non-ASCII safe
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {img_path}")

    h, w = image.shape[:2]
    xc, yc, bw, bh = to_yolo(args.x1, args.y1, args.x2, args.y2, w, h)
    line = f"{args.cls} {xc} {yc} {bw} {bh}"

    label_path = img_path.with_suffix(".txt")
    label_path.write_text(line + "\n", encoding="utf-8")
    print(f"Wrote label: {label_path}")
    print(f"Content    : {line}")

    if args.preview:
        preview = image.copy()
        cv2.rectangle(preview, (args.x1, args.y1), (args.x2, args.y2), (0, 0, 255), 2)
        ok, encoded = cv2.imencode(".jpg", preview)
        if ok:
            encoded.tofile(args.preview)  # non-ASCII safe write
            print(f"Wrote preview: {args.preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
