"""Annotated images and confidence-threshold plots."""

from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")  # write files; works on headless machines and CI
import matplotlib.pyplot as plt  # noqa: E402


def draw(image_bgr, detections, color=(0, 255, 0)):
    canvas = image_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, det.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"{det.label} {det.score:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return canvas


def counts_by_threshold(detections, thresholds) -> dict[float, Counter]:
    return {t: Counter(d.label for d in detections if d.score >= t) for t in thresholds}


def plot_sweep(per_model, thresholds, path):
    """Plot total detections against confidence threshold, one line per model."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, detections in per_model.items():
        counts = counts_by_threshold(detections, thresholds)
        ax.plot(thresholds, [sum(counts[t].values()) for t in thresholds], marker="o", label=name)
    ax.set(xlabel="Confidence threshold", ylabel="Detections",
           title="Detections vs. confidence threshold")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
