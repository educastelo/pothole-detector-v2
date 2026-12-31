"""Prepare the weights for publication: clean checkpoint, ONNX export and checksums.

The ONNX model is float32, takes any batch size, height and width that are multiples of 32,
and leaves NMS out. The project always feeds it 640 x 640.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

# Must precede the import: Ultralytics would otherwise rewrite the per-user settings file.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("data/ultralytics").resolve()))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

import onnx  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from pothole.release_check import findings, git_details  # noqa: E402

# What a checkpoint needs in order to load; the rest describes the machine it came from.
KEEP = ("version", "license", "docs", "epoch", "model")
KEEP_ARGS = ("task", "imgsz", "single_cls")
DESCRIPTION = "Pothole detector v2 (YOLO11s) trained on RDD2022, class D40"


def clean_checkpoint(source: Path, target: Path) -> None:
    checkpoint: dict[str, Any] = torch.load(source, map_location="cpu", weights_only=False)
    model = checkpoint["model"]
    model.args = {k: v for k, v in dict(model.args).items() if k in KEEP_ARGS}
    model.pt_path = target.name
    cleaned = {k: checkpoint[k] for k in KEEP}
    # Ultralytics reads these keys when loading, so they stay, empty of private content.
    cleaned |= {"ema": None, "train_args": {}}
    torch.save(cleaned, target)


def clean_onnx(path: Path) -> None:
    model = onnx.load(path)
    kept = {p.key: p.value for p in model.metadata_props if p.key not in ("description", "args")}
    del model.metadata_props[:]
    onnx.helper.set_model_props(model, {**kept, "description": DESCRIPTION})
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/v2/weights/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("release"))
    parser.add_argument("--name", default="pothole-v2")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Joined as text: with_suffix would cut the end of a name such as "pothole-v2.1".
    checkpoint = args.out / f"{args.name}.pt"
    target = args.out / f"{args.name}.onnx"
    clean_checkpoint(args.model, checkpoint)
    exported = Path(
        YOLO(str(checkpoint)).export(
            format="onnx", imgsz=640, dynamic=True, simplify=True, opset=17, device="cpu"
        )
    )
    if exported.resolve() != target.resolve():
        exported.replace(target)
    clean_onnx(target)
    problems = [f for p in (checkpoint, target) for f in (*findings(p), *git_details(p))]
    if problems:
        raise SystemExit("\n".join(problems))
    lines = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in (checkpoint, target)
    ]
    (args.out / "SHA256SUMS").write_text("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()
