# Meter display detection dataset

Trains the YOLO detector that crops the **numeric display region** of a water
meter so the OCR stage reads only the digits (not the brand name or serial).

## Layout

```
datasets/meter/
  data.yaml            # class + split config
  images/train/        # .jpg/.png training photos
  images/val/          # validation photos
  labels/train/        # one .txt per image (YOLO format)
  labels/val/
```

Each label file has the **same name** as its image (`meter_001.jpg` ->
`meter_001.txt`) and contains one line per box:

```
<class> <x_center> <y_center> <width> <height>
```

- `class` is always `0` (`display`).
- Coordinates are **normalised** to `[0, 1]` (pixel value / image width or height).
- Example — a display box centred in the image, half its width/height:
  ```
  0 0.5 0.5 0.5 0.5
  ```

## How to annotate

Draw one box tightly around the **register/LCD digits** on each photo.

Recommended tools (any produces YOLO `.txt` format):
- **LabelImg** (`pip install labelImg`, set format to "YOLO"), or
- **Roboflow** (web, export as "YOLOv8"), or
- **CVAT**.

## How much data

- Start with **at least ~150–300 labelled photos**, varied: angle, lighting,
  meter models (Kamstrup flowIQ, mechanical dials, etc.), blur.
- Split roughly **80% train / 20% val**.

## Train

```bash
pip install -r requirements-ml.txt
python scripts/train_yolo.py --epochs 100 --model yolov8n.pt --device cpu
```

The best weights are copied to `models/weights/meter_yolo.pt`. Then enable
detection:

```
# .env
DETECTOR_BACKEND=yolo
OCR_BACKEND=rapid
```
