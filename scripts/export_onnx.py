"""Export a checkpoint to ONNX (float32, dynamic batch, NMS left out)."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

# Must precede the import: Ultralytics would otherwise rewrite the per-user settings file.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("data/ultralytics").resolve()))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/v2/weights/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("release/pothole-v2"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out.with_suffix(".pt")
    shutil.copyfile(args.model, checkpoint)
    # Batches are dynamic so the evaluation can use them; the image size stays fixed.
    exported = YOLO(str(checkpoint)).export(
        format="onnx", imgsz=640, dynamic=True, simplify=True, opset=17, device="cpu"
    )
    target = args.out.with_suffix(".onnx")
    if Path(exported).resolve() != target.resolve():
        shutil.move(exported, target)
    lines = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in (checkpoint, target)
    ]
    (args.out.parent / "SHA256SUMS").write_text("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()
