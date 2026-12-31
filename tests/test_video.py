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


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "source"
    path.write_bytes(b"\x1aE\xdf\xa3")  # the fake capture never reads further
    return path


def test_uneven_frames_use_their_timestamps(backend, source, tmp_path, monkeypatch) -> None:
    real = cv2.VideoCapture
    monkeypatch.setattr(
        video.cv2, "VideoCapture", lambda p: Capture(p) if p == str(source) else real(p)
    )
    out = tmp_path / "out.webm"
    frames = process_video(source, PotholeDetector(backend), 0.5, annotated=out)
    assert [f.seconds for f in frames] == [0, 1, 2]
    with pytest.raises(VideoError, match="longer"):
        list(iter_frames(source, VideoLimits(max_seconds=1.5)))
    written = real(str(out))
    count = 0
    while written.read()[0]:
        count += 1
    assert count == 21  # 2 s at 10 frames per second, plus the last frame


def test_frame_larger_than_declared_is_refused(source, monkeypatch) -> None:
    monkeypatch.setattr(Capture, "size", (100, 100))
    monkeypatch.setattr(video.cv2, "VideoCapture", Capture)
    with pytest.raises(VideoError, match="resolution"):
        list(iter_frames(source, VideoLimits(max_pixels=64 * 64)))


def make_avi(path: Path, size: tuple[int, int], frames: int, fps: int = 30) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize(
    "head", [b"\x89PNG\r\n\x1a\n", b"#EXTM3U\nhttp://x", b"ffconcat version 1.0"]
)
def test_images_and_playlists_are_not_videos(tmp_path: Path, head: bytes) -> None:
    path = tmp_path / "x"
    path.write_bytes(head)
    with pytest.raises(VideoError, match="only MP4"):
        list(iter_frames(path, VideoLimits()))


def test_processing_time_is_limited(backend, tmp_path: Path) -> None:
    path = make_avi(tmp_path / "a.avi", (64, 64), 5)
    with pytest.raises(VideoError, match="to process"):
        process_video(
            path, PotholeDetector(backend), 0.5, limits=VideoLimits(max_processing_seconds=0)
        )


def test_too_many_frames_is_not_reported_as_duration(tmp_path: Path) -> None:
    path = make_avi(tmp_path / "a.avi", (64, 64), 12, fps=120)
    with pytest.raises(VideoError, match="more than 10 frames"):
        list(iter_frames(path, VideoLimits(max_frames=10)))


def test_large_output_is_reduced(backend, tmp_path: Path) -> None:
    path, out = make_avi(tmp_path / "a.avi", (1920, 1080), 3), tmp_path / "o.webm"
    process_video(path, PotholeDetector(backend), 0.5, annotated=out)
    assert cv2.VideoCapture(str(out)).read()[1].shape == (720, 1280, 3)


def test_truncated_output_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "cut.webm"
    path.write_bytes(b"\x1aE\xdf\xa3")
    with pytest.raises(RuntimeError, match="incomplete"):
        video._check_complete(path, 30)


def test_time_limit_also_covers_repeated_frames(backend, source, tmp_path, monkeypatch) -> None:
    """Two frames far apart make the writer repeat the first one many times."""
    clock = iter(range(1000))
    monkeypatch.setattr(video.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(video.cv2, "VideoCapture", Capture)
    limits = VideoLimits(max_processing_seconds=6)  # 6 readings of the clock
    with pytest.raises(VideoError, match="to process"):
        process_video(source, PotholeDetector(backend), 0.5, 1, limits, tmp_path / "o.webm")
