"""Bounded video decoding and annotation."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2

from pothole.detector import Detections, ImageArray, PotholeDetector, draw


class VideoError(ValueError):
    """The file cannot be processed; the message is safe to show to the client."""


@dataclass(frozen=True)
class VideoLimits:
    max_seconds: float = 30.0
    max_frames: int = 1800
    max_pixels: int = 3840 * 2160


@dataclass(frozen=True)
class FrameResult:
    index: int
    seconds: float
    detections: Detections


def _open(path: Path, limits: VideoLimits) -> tuple[cv2.VideoCapture, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoError("file is not a readable video")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if width * height > limits.max_pixels:
        capture.release()
        raise VideoError("video resolution is too large")
    if not math.isfinite(fps) or not 1 <= fps <= 240:
        fps = 25.0
    return capture, fps


def iter_frames(path: Path, limits: VideoLimits) -> Iterator[tuple[int, float, ImageArray]]:
    """Yield ``(index, fps, frame)``.

    Container metadata is chosen by whoever made the file, so limits are enforced on
    the frames actually decoded rather than on the declared duration.
    """
    capture, fps = _open(path, limits)
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= limits.max_frames or index / fps > limits.max_seconds:
                raise VideoError(f"video is longer than {limits.max_seconds:g} s")
            yield index, fps, frame  # type: ignore[misc]
            index += 1
        if index == 0:
            raise VideoError("video has no decodable frames")
    finally:
        capture.release()


def process_video(
    path: Path,
    detector: PotholeDetector,
    conf: float,
    stride: int = 1,
    limits: VideoLimits | None = None,
    annotated: Path | None = None,
) -> list[FrameResult]:
    """Detect on every ``stride``-th frame; optionally write an annotated WebM.

    VP8/WebM is used because the PyPI OpenCV wheels ship it and browsers play it;
    H.264 encoding is not included in those wheels.
    """
    results: list[FrameResult] = []
    writer: cv2.VideoWriter | None = None
    current = None
    try:
        for index, fps, frame in iter_frames(path, limits or VideoLimits()):
            if index % stride == 0:
                current = detector(frame, conf)
                results.append(FrameResult(index, index / fps, current))
            if annotated is not None:
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    fourcc = cv2.VideoWriter.fourcc(*"VP80")
                    writer = cv2.VideoWriter(str(annotated), fourcc, fps, size)
                    if not writer.isOpened():
                        raise RuntimeError("no WebM encoder available")
                assert current is not None  # index 0 is always processed
                writer.write(draw(frame, current))
    finally:
        if writer is not None:
            writer.release()
    return results
