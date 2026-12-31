from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pothole import evaluate


def test_report_works_without_v1_and_without_excluded_photos(tmp_path: Path, monkeypatch) -> None:
    fields = ("name", "country", "split", "group", "width", "height", "boxes")
    rows = [
        (f"{split}{i}", "India", split, f"{split}{i}", 100, 100, "10 10 50 50")
        for split in ("val", "test")
        for i in range(3)
    ]
    with (tmp_path / "split.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows([fields, *rows])
    (tmp_path / "out.csv").write_text("name,group\ntest0,test0\n")
    for split in ("val", "test"):
        np.savez(
            tmp_path / f"v2__{split}.npz", source=np.array("fake runtime, model.pt sha256 1"),
            counts=np.array([1, 1, 1]),
            names=np.array([f"{split}{i}" for i in range(3)]),
            boxes=np.float32([[10, 10, 50, 50]] * 3), scores=np.float32([0.9, 0.8, 0.7]),
        )  # fmt: skip
    arguments = ["evaluate", "report", "--sets", "test", "--manifest", str(tmp_path / "split.csv")]
    arguments += ["--predictions", str(tmp_path), "--exclusions", str(tmp_path / "out.csv")]
    monkeypatch.setattr(sys, "argv", [*arguments, "--out", str(tmp_path / "m.json")])
    monkeypatch.setattr(evaluate, "BOOTSTRAP_SAMPLES", 5)
    evaluate.main()
    report = json.loads((tmp_path / "m.json").read_text())
    assert (report["test"]["v2"]["images"], report["test"]["v2"]["map50"]["value"]) == (2, 1.0)
    assert report["test_first_evaluation"]["v2"]["images"] == 3
    assert "v1" not in report["test"]


def test_missing_exclusions_stop_the_report(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="is missing"):
        evaluate.read_exclusions(tmp_path / "absent.csv")


def test_threshold_and_scores_must_come_from_the_same_weights(tmp_path: Path) -> None:
    files = [tmp_path / "a.npz", tmp_path / "b.npz"]
    for path, digest in zip(files, "12", strict=True):
        np.savez(path, source=np.array(f"pytorch cuda, model.pt sha256 {digest}"))
    evaluate.check_same_weights(files[:1])
    with pytest.raises(SystemExit, match="different weights"):
        evaluate.check_same_weights(files)
