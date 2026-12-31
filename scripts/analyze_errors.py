"""Where the detector fails: by pothole size, lighting and country, with examples."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pothole.dataset import read_manifest
from pothole.detector import read_image
from pothole.evaluate import load_predictions, read_exclusions
from pothole.metrics import iou_matrix, match

SIZES = (("small (<32 px)", 0, 32), ("medium (32-96 px)", 32, 96), ("large (>96 px)", 96, 1e9))
LIGHT = (("dark", 0, 85), ("normal", 85, 150), ("bright", 150, 256))
GREEN, ORANGE = (60, 180, 60), (0, 150, 255)
# United States photos carry a Google watermark; only the rest is shown in figures.
SHOWN = ("India", "Japan", "Czech")
# Counted in the numbers, but not shown: a licence plate is close to readable.
PRIVATE = frozenset({"Japan_001180"})


def bucket(value: float, table: tuple[tuple[str, float, float], ...]) -> str:
    return next(name for name, low, high in table if low <= value < high)


def overlap_kind(box: Any, truth: Any) -> str:
    """Why a detection that touches an annotation was still a false positive."""
    if len(truth) == 0:
        return "away_from_annotations"
    if iou_matrix(box[None], truth).max() >= 0.5:
        return "duplicate_of_a_match"
    width = np.minimum(box[2], truth[:, 2]) - np.maximum(box[0], truth[:, 0])
    height = np.minimum(box[3], truth[:, 3]) - np.maximum(box[1], truth[:, 1])
    touching = np.any((width > 0) & (height > 0))
    return "loose_box" if touching else "away_from_annotations"


def tile(sample: Any, truth: Any, found: Any, focus: Any, side: int = 320) -> Any:
    """Square crop around ``focus`` with truth in green and detections in orange."""
    image = read_image(sample.path).copy()
    for box, colour in [(b, GREEN) for b in truth] + [(b, ORANGE) for b in found]:
        x1, y1, x2, y2 = (round(float(v)) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
    height, width = image.shape[:2]
    half = int(
        min(max(focus[2] - focus[0], focus[3] - focus[1]) * 1.5 + 60, min(height, width) / 2)
    )
    cx = int(np.clip((focus[0] + focus[2]) / 2, half, width - half))
    cy = int(np.clip((focus[1] + focus[3]) / 2, half, height - half))
    crop = image[cy - half : cy + half, cx - half : cx + half]
    return cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="v2")
    parser.add_argument("--manifest", type=Path, default=Path("results/split.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--predictions", type=Path, default=Path("data/predictions"))
    parser.add_argument("--out", type=Path, default=Path("results/errors.json"))
    parser.add_argument("--figure", type=Path, default=Path("docs/images/errors.jpg"))
    args = parser.parse_args()

    threshold = json.loads(args.metrics.read_text())["thresholds"][args.model]
    samples = read_manifest(args.manifest, args.raw, "test")
    predictions = load_predictions(args.predictions / f"{args.model}__test.npz", samples)
    excluded, _ = read_exclusions(Path("results/test_exclusions.csv"))
    kept_rows = [i for i, s in enumerate(samples) if s.name not in excluded]
    samples, predictions = [samples[i] for i in kept_rows], [predictions[i] for i in kept_rows]
    recall: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    alarms: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    missed, false = [], []
    for sample, (boxes, scores) in zip(samples, predictions, strict=True):
        kept = scores >= threshold
        boxes, scores = boxes[kept], scores[kept]
        truth = np.array(sample.boxes, dtype=float).reshape(-1, 4)
        assigned = match(boxes, truth, np.array([0.5]))[0]
        grey = cv2.imread(str(sample.path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        light = bucket(float(np.mean(grey[len(grey) // 2 :])), LIGHT)  # lower half: the road
        for i, box in enumerate(truth):
            hit = int(i in assigned)
            size = bucket(float(np.sqrt((box[2] - box[0]) * (box[3] - box[1]))), SIZES)
            for name, key in (("size", size), ("light", light), ("country", sample.country)):
                recall[name][key][0] += hit
                recall[name][key][1] += 1
            if not hit:
                missed.append((-(box[2] - box[0]) * (box[3] - box[1]), sample, truth, boxes, box))
        wrong = np.flatnonzero(assigned < 0)
        for name, key in (("light", light), ("country", sample.country)):
            alarms[name][key][0] += len(wrong)
            alarms[name][key][1] += 1
        false += [(-float(scores[i]), sample, truth, boxes, boxes[i]) for i in wrong]

    kinds = Counter(overlap_kind(focus, truth) for _, _, truth, _, focus in false)
    result = {
        "threshold": threshold,
        "false_positives": {"total": len(false), **dict(sorted(kinds.items()))},
        "recall": {
            name: {k: {"found": f, "potholes": n, "recall": round(f / n, 4)}
                   for k, (f, n) in sorted(table.items())}
            for name, table in recall.items()
        },
        "false_positives_per_image": {
            name: {k: {"false_positives": f, "images": n, "rate": round(f / n, 4)}
                   for k, (f, n) in sorted(table.items())}
            for name, table in alarms.items()
        },
    }  # fmt: skip
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

    rows = []
    for title, colour, cases in (
        ("Largest missed potholes", GREEN, missed),
        ("Most confident false positives", ORANGE, false),
    ):
        chosen, seen = [], set()
        for _, sample, truth, boxes, focus in sorted(cases, key=lambda c: c[0]):
            if sample.name in PRIVATE:
                continue
            if sample.country in SHOWN and sample.group not in seen:
                seen.add(sample.group)
                chosen.append(tile(sample, truth, boxes, focus))
            if len(chosen) == 5:
                break
        chosen += [np.full((320, 320, 3), 255, np.uint8)] * (5 - len(chosen))
        header = np.full((36, 1600, 3), 255, np.uint8)
        label = f"{title} (green: annotation, orange: detection)"
        shade = tuple(c // 2 for c in colour)
        cv2.putText(header, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, shade, 2, cv2.LINE_AA)
        rows += [header, np.hstack(chosen)]
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.figure), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
