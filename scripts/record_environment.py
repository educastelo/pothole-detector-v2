"""Write the versions behind the published results to ``results/environment.txt``."""

from __future__ import annotations

import platform
from importlib.metadata import version
from pathlib import Path

PACKAGES = (
    "torch", "torchvision", "ultralytics", "onnx", "onnxslim", "onnxruntime-gpu",
    "opencv-python", "numpy", "fastapi", "uvicorn", "python-multipart",
)  # fmt: skip


def main() -> None:
    lines = [f"python=={platform.python_version()}"]
    for name in PACKAGES:
        try:
            lines.append(f"{name}=={version(name)}")
        except ModuleNotFoundError:
            lines.append(f"# {name}: not installed")
    Path("results/environment.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
