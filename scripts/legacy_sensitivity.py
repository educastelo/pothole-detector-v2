"""Why the v1 validation score cannot be trusted: same weights, same 16 images.

The only change between the two runs is Ultralytics' ``rect`` option, which adds a
grey border of a few pixels around the image. It should not matter.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# Must precede the import: Ultralytics would otherwise rewrite the per-user settings file.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("data/ultralytics").resolve()))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/weights/v1.pt"))
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/legacy_sensitivity.json"))
    args = parser.parse_args()
    names = [p.name for p in (args.legacy / "test" / "images").glob("*.jpg")]
    train = [p.name for p in (args.legacy / "train" / "images").glob("*.jpg")]
    result: dict[str, Any] = {
        "validation_files": len(names),
        "validation_distinct_photos": len({n.split("_jpg.rf.")[0] for n in names}),
        "training_files": len(train),
        "training_distinct_photos": len({n.split("_jpg.rf.")[0] for n in train}),
        "reported_at_training_time": {"map50": 0.86783, "map50_95": 0.48615},
    }
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / "data.yaml"
        images = (args.legacy / "test" / "images").resolve()
        data.write_text(f"train: {images}\nval: {images}\nnc: 1\nnames: [pothole]\n")
        for rect in (True, False):
            box = (
                YOLO(str(args.model))
                .val(data=str(data), device="cpu", rect=rect, plots=False, workers=0,
                     project=folder, verbose=False)
                .box
            )  # fmt: skip
            result[f"rect_{str(rect).lower()}"] = {
                "map50": round(float(box.map50), 4),
                "map50_95": round(float(box.map), 4),
            }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
