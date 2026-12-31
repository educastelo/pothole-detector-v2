"""Annotate a clip with the released ONNX model and write a small GIF."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from pothole.detector import OnnxBackend, PotholeDetector
from pothole.video import process_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=Path("release/pothole-v2.onnx"))
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--out", type=Path, default=Path("docs/images/demo.gif"))
    args = parser.parse_args()
    threshold = json.loads(Path("results/metrics.json").read_text())["thresholds"]["v2"]
    with tempfile.TemporaryDirectory() as folder:
        clip, annotated = Path(folder) / "clip.mp4", Path(folder) / "annotated.webm"
        ffmpeg = ["ffmpeg", "-v", "error", "-y", "-threads", "2"]
        subprocess.run(
            [*ffmpeg, "-ss", str(args.start), "-t", str(args.seconds), "-i", args.video,
             "-an", "-vf", "scale=960:-2,fps=10", clip], check=True,
        )  # fmt: skip
        frames = process_video(
            clip, PotholeDetector(OnnxBackend(args.model, threads=4)), threshold,
            annotated=annotated,
        )  # fmt: skip
        palette = (
            "scale=640:-2,split[a][b];[a]palettegen=max_colors=96[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4"
        )
        subprocess.run([*ffmpeg, "-i", annotated, "-vf", palette, args.out], check=True)
    found = sum(len(f.detections) > 0 for f in frames)
    print(f"{found}/{len(frames)} frames with detections, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
