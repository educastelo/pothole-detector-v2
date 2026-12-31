from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from pothole.release_check import findings


@pytest.mark.parametrize(
    "private", ["/home/someone/project", "me@company.com", "C:\\\\Users\\\\me"]
)
def test_private_details_are_found_inside_archives(tmp_path: Path, private: str) -> None:
    path = tmp_path / "weights.pt"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("best/data.pkl", f"trained on {private} by someone")
    assert findings(path)


def test_clean_file_passes_and_extra_words_are_searched(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"author Ultralytics https://ultralytics.com/license machine-7")
    assert findings(path) == []
    assert findings(path, ("machine-7",))
