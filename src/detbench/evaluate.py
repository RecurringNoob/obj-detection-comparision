"""COCO mAP and latency measurement."""

import contextlib
import io
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

TRAFFIC_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign",
)


def read_image(path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not load image at {path}")
    return image


def evaluate(detector, image_dir, annotation_file, classes=TRAFFIC_CLASSES, limit=None,
             warmup=5) -> dict:
    """Run a detector over a COCO-format dataset.

    Latency covers preprocessing, forward pass and NMS. It excludes disk reads.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(annotation_file))

    cat_ids = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
    missing = set(classes) - set(cat_ids)
    if missing:
        raise ValueError(f"Classes not in annotation file: {sorted(missing)}")

    image_ids = sorted(coco.getImgIds())[:limit]
    if not image_ids:
        raise ValueError("No images to evaluate")

    results, latencies = [], []
    for index, image_id in enumerate(image_ids):
        image = read_image(Path(image_dir) / coco.imgs[image_id]["file_name"])
        if index == 0:
            for _ in range(warmup):
                detector.predict(image)

        start = time.perf_counter()
        detections = detector.predict(image)
        latencies.append((time.perf_counter() - start) * 1000)

        for det in detections:
            if det.label not in classes:
                continue
            x1, y1, x2, y2 = det.box
            results.append({
                "image_id": image_id,
                "category_id": cat_ids[det.label],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": det.score,
            })

    metrics = score(coco, results, image_ids, {name: cat_ids[name] for name in classes})
    metrics.update(
        images=len(image_ids),
        latency_ms_median=float(np.median(latencies)),
        latency_ms_p95=float(np.percentile(latencies, 95)),
    )
    return metrics


def score(coco, results, image_ids, categories) -> dict:
    """COCO mAP over the given categories, plus AP for each one.

    A class with no ground truth in the evaluated images gets AP None.
    """
    if not results:
        return {"map": 0.0, "map50": 0.0, "per_class": {name: 0.0 for name in categories}}

    with contextlib.redirect_stdout(io.StringIO()):
        coco_eval = COCOeval(coco, coco.loadRes(results), "bbox")
        coco_eval.params.imgIds = image_ids
        coco_eval.params.catIds = sorted(categories.values())
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    # precision has shape [iou, recall, class, area, max_dets]
    precision = coco_eval.eval["precision"][:, :, :, 0, -1]
    per_class = {}
    for name, cat_id in categories.items():
        values = precision[:, :, coco_eval.params.catIds.index(cat_id)]
        values = values[values > -1]
        per_class[name] = float(values.mean()) if values.size else None

    return {
        "map": float(coco_eval.stats[0]),
        "map50": float(coco_eval.stats[1]),
        "per_class": per_class,
    }
