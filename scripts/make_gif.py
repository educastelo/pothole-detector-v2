"""Demo GIF: randomly drawn test photos with annotations and detections.

The photos are drawn with a fixed seed instead of picked by hand, so the GIF shows the
misses and false alarms too.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from analyze_errors import GREEN, ORANGE, PRIVATE, SHOWN

from pothole.dataset import read_manifest
from pothole.detector import OnnxBackend, PotholeDetector, read_image
from pothole.evaluate import read_exclusions

SIDE = 480


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("release/pothole-v2.onnx"))
    parser.add_argument("--manifest", type=Path, default=Path("results/split.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--photos", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("docs/images/demo.gif"))
    args = parser.parse_args()
    threshold = json.loads(Path("results/metrics.json").read_text())["thresholds"]["v2"]
    detector = PotholeDetector(OnnxBackend(args.model, threads=4))

    # One photo per place, only photos with potholes: empty roads would say little.
    excluded, _ = read_exclusions(Path("results/test_exclusions.csv"))
    places = {}
    for sample in read_manifest(args.manifest, args.raw, "test"):
        if sample.name in PRIVATE or sample.name in excluded:
            continue
        if sample.boxes and sample.country in SHOWN:
            places.setdefault(sample.group, sample)
    pool = [places[key] for key in sorted(places)]
    chosen = np.random.default_rng(args.seed).choice(len(pool), args.photos, replace=False)
    with tempfile.TemporaryDirectory() as folder:
        for number, index in enumerate(chosen):
            sample = pool[index]
            image = read_image(sample.path)
            found = detector(image, threshold)
            canvas = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
            scale = np.array([SIDE / sample.width, SIDE / sample.height] * 2)
            for boxes, colour in ((np.array(sample.boxes), GREEN), (found.boxes, ORANGE)):
                for x1, y1, x2, y2 in (boxes.reshape(-1, 4) * scale).round().astype(int).tolist():
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
            bar = np.full((28, SIDE, 3), 255, np.uint8)
            text = f"{sample.country}   green: annotation   orange: v2 detection"
            cv2.putText(bar, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1,
                        cv2.LINE_AA)  # fmt: skip
            cv2.imwrite(f"{folder}/{number:02d}.png", np.vstack([canvas, bar]))
            print(sample.name, f"{len(sample.boxes)} annotated, {len(found)} detected")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        filters = (
            "split[a][b];[a]palettegen=max_colors=128[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4"
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-framerate", "2/3", "-i", f"{folder}/%02d.png",
             "-vf", filters, args.out], check=True,
        )  # fmt: skip
        sheet = [cv2.imread(f"{folder}/{i:02d}.png") for i in range(args.photos)]
        preview = Path("data/gif_preview.jpg")  # contact sheet to check for faces and plates
        half = args.photos // 2
        cv2.imwrite(str(preview), np.vstack([np.hstack(sheet[:half]), np.hstack(sheet[half:])]))
    print(f"{args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
