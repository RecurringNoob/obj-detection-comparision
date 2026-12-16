"""Command line entry point: `detbench detect` and `detbench benchmark`."""

import argparse
import json
import platform
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import torch

from .detectors import build_detector, default_device
from .evaluate import evaluate, read_image
from .visualize import draw, plot_sweep

DEFAULT_MODELS = ["fasterrcnn", "yolov5su", "yolov8s"]
SWEEP = [t / 10 for t in range(1, 10)]


def run_detect(args):
    image = read_image(args.image)
    args.out.mkdir(parents=True, exist_ok=True)
    per_model = {}
    for name in args.models:
        detector = build_detector(name, conf=min(SWEEP), device=args.device)
        per_model[detector.name] = detector.predict(image)
        kept = [d for d in per_model[detector.name] if d.score >= args.conf]
        cv2.imwrite(str(args.out / f"{detector.name}.jpg"), draw(image, kept))
        (args.out / f"{detector.name}.json").write_text(
            json.dumps([asdict(d) for d in kept], indent=2))
        print(f"{detector.name}: {dict(Counter(d.label for d in kept))}")
    plot_sweep(per_model, SWEEP, args.out / "threshold_sweep.png")
    print(f"Saved to {args.out}/")


def markdown_table(results):
    lines = [
        "| Model | Input | Params (M) | mAP@[.5:.95] | mAP@.5 | Median ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['input_size']} | {r['params_m']:.1f} | {r['map']:.3f} | "
            f"{r['map50']:.3f} | {r['latency_ms_median']:.1f} | {r['latency_ms_p95']:.1f} |")
    classes = next(iter(results.values()))["per_class"]
    lines += ["", "AP@[.5:.95] per class", "",
              "| Class | " + " | ".join(results) + " |",
              "|---" * (len(results) + 1) + "|"]
    for cls in classes:
        values = [r["per_class"][cls] for r in results.values()]
        cells = ["n/a" if v is None else f"{v:.3f}" for v in values]
        lines.append(f"| {cls} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_benchmark(args):
    device = args.device or default_device()
    hardware = torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.machine()
    results = {}
    for name in args.models:
        detector = build_detector(name, conf=0.001, device=device)
        print(f"Evaluating {detector.name} on {hardware}...")
        results[detector.name] = evaluate(
            detector, args.images, args.annotations, limit=args.limit)
        results[detector.name].update(
            input_size=detector.input_size, params_m=detector.num_params / 1e6)

    images = next(iter(results.values()))["images"]
    header = f"Hardware: {hardware}. Images: {images}. Batch size: 1.\n\n"
    table = header + markdown_table(results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    (args.out / "results.md").write_text(table)
    print(table)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    common.add_argument("--device", help="cpu, cuda, cuda:0 (default: auto)")

    parser = argparse.ArgumentParser(prog="detbench", description=__doc__)
    sub = parser.add_subparsers(required=True)

    detect = sub.add_parser("detect", parents=[common], help="annotate one image")
    detect.add_argument("image", type=Path)
    detect.add_argument("--conf", type=float, default=0.4, help="0.1 or higher")
    detect.add_argument("--out", type=Path, default=Path("outputs"))
    detect.set_defaults(func=run_detect)

    bench = sub.add_parser("benchmark", parents=[common], help="mAP and latency")
    bench.add_argument("--images", type=Path, required=True)
    bench.add_argument("--annotations", type=Path, required=True)
    bench.add_argument("--limit", type=positive_int, help="evaluate the first N images")
    bench.add_argument("--out", type=Path, default=Path("results"))
    bench.set_defaults(func=run_benchmark)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "conf", 1) < min(SWEEP):
        parser.error("--conf must be 0.1 or higher")
    args.func(args)
