"""A single detector interface over torchvision and Ultralytics models.

Every detector returns class *names*, never raw indices. The two libraries number
COCO classes differently (torchvision uses 91 ids, Ultralytics uses 80), so
sharing one index list between them mislabels objects.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Detector(ABC):
    name: str
    input_size: str
    num_params: int

    @abstractmethod
    def predict(self, image_bgr: np.ndarray) -> list[Detection]:
        """Detect objects in an HxWx3 BGR image."""


class FasterRCNNDetector(Detector):
    name = "fasterrcnn"
    input_size = "short side 800"

    def __init__(self, conf=0.25, device=None, model=None, class_names=None):
        self.device = device or default_device()
        if model is None:
            from torchvision.models import detection

            weights = detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
            # box_score_thresh defaults to 0.05, which would truncate the PR curve.
            model = detection.fasterrcnn_resnet50_fpn(weights=weights, box_score_thresh=conf)
            class_names = weights.meta["categories"]
        self.conf = conf
        self.class_names = class_names
        self.model = model.to(self.device).eval()
        self.num_params = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def predict(self, image_bgr):
        rgb = image_bgr[:, :, ::-1].copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        out = self.model([tensor])[0]
        rows = zip(out["labels"].tolist(), out["scores"].tolist(), out["boxes"].tolist(),
                   strict=True)
        return [
            Detection(self.class_names[label], score, tuple(box))
            for label, score, box in rows
            if score >= self.conf
        ]


class UltralyticsDetector(Detector):
    input_size = "640 (letterbox)"

    def __init__(self, name="yolov8s", conf=0.25, device=None):
        from ultralytics import YOLO

        self.name = name
        self.conf = conf
        self.device = device or default_device()
        self.model = YOLO(f"{name}.pt")
        self.num_params = sum(p.numel() for p in self.model.model.parameters())

    def predict(self, image_bgr):
        result = self.model.predict(
            image_bgr, conf=self.conf, device=self.device, verbose=False
        )[0]
        boxes = result.boxes
        rows = zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)
        return [Detection(result.names[int(c)], s, tuple(b)) for c, s, b in rows]


def build_detector(name: str, conf: float, device: str | None = None) -> Detector:
    if name == "fasterrcnn":
        return FasterRCNNDetector(conf=conf, device=device)
    # Ultralytics silently swaps yolov5s.pt for yolov5su.pt; make that explicit.
    if name.startswith("yolov5") and not name.endswith("u"):
        name += "u"
    return UltralyticsDetector(name, conf=conf, device=device)
