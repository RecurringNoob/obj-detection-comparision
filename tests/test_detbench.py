import json

import cv2
import numpy as np
import pytest
import torch

from detbench.cli import markdown_table
from detbench.detectors import Detection, Detector, FasterRCNNDetector
from detbench.evaluate import evaluate, read_image
from detbench.visualize import counts_by_threshold, draw

IMAGE = np.zeros((100, 100, 3), dtype=np.uint8)


class FakeDetector(Detector):
    def __init__(self, detections):
        self.detections = detections

    def predict(self, image_bgr):
        return self.detections


class FakeTorchModel(torch.nn.Module):
    def forward(self, images):
        return [{
            "labels": torch.tensor([13, 3]),
            "scores": torch.tensor([0.9, 0.1]),
            "boxes": torch.tensor([[0.0, 0, 10, 10], [5, 5, 20, 20]]),
        }]


@pytest.fixture
def dataset(tmp_path):
    cv2.imwrite(str(tmp_path / "a.jpg"), IMAGE)
    annotations = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 3, "name": "car"}, {"id": 6, "name": "bus"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "iscrowd": 0,
                         "bbox": [10, 10, 40, 40], "area": 1600}],
    }
    path = tmp_path / "ann.json"
    path.write_text(json.dumps(annotations))
    return tmp_path, path


def test_torchvision_labels_use_91_class_ids_and_respect_conf():
    names = [f"class{i}" for i in range(91)]
    names[13] = "stop sign"
    detector = FasterRCNNDetector(conf=0.5, device="cpu", model=FakeTorchModel(),
                                  class_names=names)
    assert [d.label for d in detector.predict(IMAGE)] == ["stop sign"]


def test_perfect_detection_scores_one(dataset):
    detector = FakeDetector([Detection("car", 0.9, (10, 10, 50, 50))])
    metrics = evaluate(detector, *dataset, classes=("car", "bus"))
    assert metrics["map"] == pytest.approx(1.0)
    assert metrics["per_class"] == {"car": pytest.approx(1.0), "bus": None}


def test_no_detections_scores_zero(dataset):
    assert evaluate(FakeDetector([]), *dataset, classes=("car",))["map"] == 0.0


def test_unknown_class_is_rejected(dataset):
    with pytest.raises(ValueError, match="truck"):
        evaluate(FakeDetector([]), *dataset, classes=("truck",))


def test_threshold_counts_include_the_boundary():
    detections = [Detection("car", 0.4, (0, 0, 1, 1))]
    counts = counts_by_threshold(detections, [0.4, 0.5])
    assert counts[0.4]["car"] == 1 and counts[0.5]["car"] == 0


def test_draw_does_not_modify_input():
    draw(IMAGE, [Detection("car", 0.9, (1, 1, 50, 50))])
    assert not IMAGE.any()


def test_missing_image_raises():
    with pytest.raises(FileNotFoundError):
        read_image("nope.jpg")


def test_markdown_table_handles_missing_class():
    row = {"input_size": "640", "params_m": 1.0, "map": 0.5, "map50": 0.7,
           "latency_ms_median": 1.0, "latency_ms_p95": 2.0, "per_class": {"bus": None}}
    assert "| bus | n/a |" in markdown_table({"m": row})
