"""Train v2, in time-limited blocks so that a shared GPU can be released.

Each call trains for at most ``--minutes`` and exits with status 75 right after a
checkpoint if epochs remain; calling it again resumes. ``scripts/train.sh`` loops.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

# Must be set before importing Ultralytics: no global config, no surprise pip installs.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("data/ultralytics").resolve()))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402
from ultralytics import YOLO, settings  # noqa: E402

EXIT_UNFINISHED = 75


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/yolo/data.yaml"))
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--name", default="v2")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--minutes", type=float, default=25)
    args = parser.parse_args()
    settings.update({"sync": False, "weights_dir": str(Path("data/weights").resolve())})

    run = Path("runs").resolve() / args.name
    done = run / "DONE"
    if done.exists():
        return
    last = run / "weights" / "last.pt"
    if last.exists() and torch.load(last, map_location="cpu", weights_only=False)["epoch"] == -1:
        # Training ended but the final validation was interrupted: Ultralytics has already
        # removed the optimizer, so there is nothing left to resume.
        done.touch()
        return
    started = time.monotonic()

    def release_gpu(trainer: Any) -> None:
        finished = trainer.epoch + 1 >= trainer.epochs or trainer.stop
        if not finished and time.monotonic() - started > args.minutes * 60:
            print(f"pausing after epoch {trainer.epoch + 1}", flush=True)
            sys.stdout.flush()
            # A normal stop would strip the optimizer from last.pt and make resuming impossible.
            os._exit(EXIT_UNFINISHED)

    model = YOLO(str(last) if last.exists() else args.model)
    model.add_callback("on_model_save", release_gpu)
    if last.exists():
        model.train(resume=True, workers=4)
    else:
        model.train(
            data=str(args.data.resolve()),
            epochs=args.epochs,
            imgsz=640,
            batch=args.batch,
            seed=0,
            deterministic=True,
            workers=4,
            patience=20,
            cos_lr=True,
            project=str(run.parent),
            name=run.name,
            exist_ok=True,
            plots=False,
        )
    done.touch()


if __name__ == "__main__":
    main()
