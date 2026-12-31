"""Assemble a self-contained Hugging Face Space in ``release/space``. Nothing is uploaded."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "release" / "space"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(root / "space", out, ignore=shutil.ignore_patterns("__pycache__"))
    (out / "pothole").mkdir()
    for name in ("__init__.py", "detector.py"):
        shutil.copy(root / "src" / "pothole" / name, out / "pothole" / name)
    shutil.copy(root / "LICENSE", out / "LICENSE")
    shutil.copy(root / "release" / "pothole-v2.onnx", out / "pothole-v2.onnx")
    threshold = json.loads((root / "results" / "metrics.json").read_text())["thresholds"]["v2"]
    (out / "config.json").write_text(json.dumps({"threshold": threshold}) + "\n")
    # Spaces stores files above 10 MB in LFS.
    (out / ".gitattributes").write_text("*.onnx filter=lfs diff=lfs merge=lfs -text\n")
    print(out.relative_to(root))


if __name__ == "__main__":
    main()
