from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from pothole import video
from pothole.detector import PotholeDetector
from pothole.video import VideoError, VideoLimits, iter_frames, process_video


class Capture:
    """Three frames shown at 0, 1 and 2 s in a file that claims 10 frames per second."""

    size = (64, 64)

    def __init__(self, _: str) -> None:
        self.read_count = 0

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        values = {cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_POS_MSEC: (self.read_count - 1) * 1000}
        return float(values.get(prop, 64))

    def read(self):
        self.read_count += 1
        return self.read_count <= 3, np.zeros((*self.size, 3), np.uint8)

    def release(self) -> None:
        pass


def test_uneven_frames_use_their_timestamps(backend, tmp_path: Path, monkeypatch) -> None:
    real = cv2.VideoCapture
    monkeypatch.setattr(video.cv2, "VideoCapture", Capture)
    out = tmp_path / "out.webm"
    frames = process_video(tmp_path / "x", PotholeDetector(backend), 0.5, annotated=out)
    assert [f.seconds for f in frames] == [0, 1, 2]
    with pytest.raises(VideoError, match="longer"):
        list(iter_frames(tmp_path / "x", VideoLimits(max_seconds=1.5)))
    written = real(str(out))
    count = 0
    while written.read()[0]:
        count += 1
    assert count == 21  # 2 s at 10 frames per second, plus the last frame


def test_frame_larger_than_declared_is_refused(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(Capture, "size", (100, 100))
    monkeypatch.setattr(video.cv2, "VideoCapture", Capture)
    with pytest.raises(VideoError, match="resolution"):
        list(iter_frames(tmp_path / "x", VideoLimits(max_pixels=64 * 64)))
