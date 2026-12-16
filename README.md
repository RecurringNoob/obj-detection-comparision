# detbench: object detector benchmark for traffic scenes

[![CI](https://github.com/RecurringNoob/obj-detection-comparision/actions/workflows/ci.yml/badge.svg)](https://github.com/RecurringNoob/obj-detection-comparision/actions/workflows/ci.yml)

Compares a two-stage detector (Faster R-CNN, ResNet-50 FPN) with single-stage
detectors (YOLOv5su, YOLOv8s) on the COCO classes that matter for road scenes:
person, bicycle, car, motorcycle, bus, truck, traffic light and stop sign.

It reports COCO mAP, per-class AP, median and p95 latency, and parameter count.
All models are COCO-pretrained; this project does not train them.

## Results

Not yet published. Run the benchmark below and paste `results/results.md` here.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
detbench detect path/to/traffic.jpg
```

This writes one annotated image and JSON file per model, plus a plot of
detection count against confidence threshold, to `outputs/`.

## Reproduce the benchmark

Download COCO val2017 (about 1 GB of images):

```bash
mkdir -p data && cd data
curl -O http://images.cocodataset.org/zips/val2017.zip
curl -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip && cd ..

detbench benchmark --images data/val2017 \
  --annotations data/annotations/instances_val2017.json
```

Add `--limit 100` for a quick check.

## Method

- Accuracy uses `pycocotools` with a 0.001 confidence threshold, restricted to
  the eight classes above, over every selected image (including ones with no
  traffic objects, so false positives count).
- Latency is measured at batch size 1 and includes preprocessing, forward pass
  and NMS. It excludes disk reads and follows a warm-up. The 0.001 threshold makes
  NMS heavier than in a typical deployment.
- Each model keeps its library defaults for input size (800 px short side for
  Faster R-CNN, 640 px for YOLO), NMS IoU and maximum detections. This compares
  them as shipped, not at matched resolution.
- `yolov5su` is Ultralytics' anchor-free variant of YOLOv5s, not the original
  YOLOv5 release.

## Design

| Module | Responsibility |
|---|---|
| `detectors.py` | Common `Detector` interface returning class names, scores and boxes |
| `evaluate.py` | COCO metrics and latency timing |
| `visualize.py` | Annotated images and threshold plot |
| `cli.py` | `detect` and `benchmark` commands |

Detectors return class names because torchvision numbers COCO classes with 91 ids
and Ultralytics with 80. Sharing one index list mislabels objects.

To add a model, subclass `Detector` and register it in `build_detector`. Other
Ultralytics models work by name, for example `--models yolov8n yolo11s`.

## Development

```bash
ruff check . && pytest
```

The tests use fake models and need no weight downloads.

## License

The code here is MIT licensed. The `ultralytics` dependency is AGPL-3.0, so check
its terms before using this in a closed-source product.
