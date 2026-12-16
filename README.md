# detbench: object detector benchmark for traffic scenes

[![CI](https://github.com/RecurringNoob/obj-detection-comparision/actions/workflows/ci.yml/badge.svg)](https://github.com/RecurringNoob/obj-detection-comparision/actions/workflows/ci.yml)

Compares a two-stage detector (Faster R-CNN, ResNet-50 FPN) with single-stage
detectors (YOLOv5su, YOLOv8s) on the COCO classes that matter for road scenes:
person, bicycle, car, motorcycle, bus, truck, traffic light and stop sign.

It reports COCO mAP, per-class AP, median and p95 latency, and parameter count.
All models are COCO-pretrained; this project does not train them.

![YOLOv8s detections on a Kolkata street](docs/demo.jpg)

Photo: [Traffic in Kolkata](https://commons.wikimedia.org/wiki/File:Traffic_in_Kolkata.jpg)
by Arne Hückelheim, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Detection boxes added; this image is shared under the same license.

## Results

COCO val2017 (5,000 images), Tesla T4, batch size 1. mAP is averaged over the eight
traffic classes only, so it is not comparable with published 80-class COCO mAP.

| Model | Input | Params (M) | mAP@[.5:.95] | mAP@.5 | Median ms | p95 ms |
|---|---|---|---|---|---|---|
| Faster R-CNN | short side 800 | 41.8 | 0.429 | **0.676** | 122.0 | 132.5 |
| YOLOv5su | 640 (letterbox) | **9.2** | 0.451 | 0.653 | 10.1 | 15.4 |
| YOLOv8s | 640 (letterbox) | 11.2 | **0.474** | 0.673 | **9.9** | **14.4** |

- **YOLOv8s gave the best trade-off.** It was about 12x faster than Faster R-CNN at
  median latency, with 3.7x fewer parameters and 4.5 points higher mAP@[.5:.95].
- At the looser mAP@.5, Faster R-CNN and YOLOv8s were nearly tied (0.676 and 0.673).
- YOLOv8s had the highest AP in all eight classes. Traffic lights, trucks and
  bicycles were the hardest of the eight for it.

| AP@[.5:.95] | Faster R-CNN | YOLOv5su | YOLOv8s |
|---|---|---|---|
| person | 0.518 | 0.561 | **0.573** |
| bicycle | 0.279 | 0.316 | **0.347** |
| car | 0.411 | 0.419 | **0.437** |
| motorcycle | 0.395 | 0.446 | **0.476** |
| bus | 0.595 | 0.640 | **0.674** |
| truck | 0.325 | 0.306 | **0.340** |
| traffic light | 0.257 | 0.268 | **0.273** |
| stop sign | 0.649 | 0.649 | **0.673** |

## Limitations

COCO has no auto-rickshaw class. In the image above, YOLOv8s labels one
auto-rickshaw as a car (0.86). It also labels the red van as both car and truck,
and misses most people in the crowded pavement area at the 0.4 threshold.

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
- Faster R-CNN uses torchvision's `COCO_V1` weights. The results describe these
  specific pretrained models, not two-stage and single-stage detectors in general.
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

The code here is MIT licensed; the demo image is CC BY-SA 3.0. The `ultralytics` dependency is AGPL-3.0, so check
its terms before using this in a closed-source product.
