"""Bounded video decoding and annotation."""

from __future__ import annotations

import math
import time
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
    max_processing_seconds: float = 60.0


@dataclass(frozen=True)
class FrameResult:
    index: int
    seconds: float
    detections: Detections


# First bytes of MP4/MOV, WebM/MKV and AVI. FFmpeg would also open still images, which it
# decodes before any size can be checked, and playlists, which point to other files.
_MP4_ATOMS = (b"ftyp", b"moov", b"mdat", b"wide", b"free")
MAX_OUTPUT_SIDE = 1280


def _is_video(path: Path) -> bool:
    with path.open("rb") as handle:
        head = handle.read(12)
    return (
        head[4:8] in _MP4_ATOMS
        or head[:4] == b"\x1aE\xdf\xa3"
        or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")
    )


def _open(path: Path, limits: VideoLimits) -> tuple[cv2.VideoCapture, float]:
    if not _is_video(path):
        raise VideoError("only MP4, MOV, WebM, MKV and AVI videos are accepted")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoError("file is not a readable video")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if width < 1 or height < 1:
        capture.release()
        raise VideoError("video does not declare its size")
    if width * height > limits.max_pixels:
        capture.release()
        raise VideoError("video resolution is too large")
    if capture.get(cv2.CAP_PROP_FRAME_COUNT) > limits.max_frames:
        capture.release()  # declared by the file: refusing early only saves time
        raise VideoError(f"video has more than {limits.max_frames} frames")
    if not math.isfinite(fps) or not 1 <= fps <= 240:
        fps = 25.0
    return capture, fps


def iter_frames(path: Path, limits: VideoLimits) -> Iterator[tuple[int, float, float, ImageArray]]:
    """Yield ``(index, fps, seconds, frame)``.

    Container metadata is chosen by whoever made the file, so limits are enforced on
    the frames actually decoded rather than on the declared duration.
    """
    capture, fps = _open(path, limits)
    try:
        index = 0
        seconds = 0.0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            # Frames can be unevenly spaced, so index / fps is only a fallback for files
            # whose timestamps are missing or go backwards.
            stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            valid = math.isfinite(stamp) and (stamp > seconds or index == 0) and stamp >= 0
            seconds = stamp if valid else max(seconds, index / fps)
            if index >= limits.max_frames:
                raise VideoError(f"video has more than {limits.max_frames} frames")
            if seconds > limits.max_seconds:
                raise VideoError(f"video is longer than {limits.max_seconds:g} s")
            # OpenCV rescales to the declared size, so this should never fire; it keeps the
            # limit true if that ever changes.
            if frame.shape[0] * frame.shape[1] > limits.max_pixels:
                raise VideoError("video resolution is too large")
            yield index, fps, seconds, frame  # type: ignore[misc]
            index += 1
        if index == 0:
            raise VideoError("video has no decodable frames")
    finally:
        capture.release()


def _shrink(frame: ImageArray) -> ImageArray:
    """Encoding 4K takes longer than detecting potholes in it, and a preview is enough."""
    scale = MAX_OUTPUT_SIDE / max(frame.shape[:2])
    if scale >= 1:
        return frame
    # VP8 stores colour at half resolution, so both sides must be even.
    height, width = (max(2, 2 * round(side * scale / 2)) for side in frame.shape[:2])
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)  # type: ignore[return-value]


def _check_complete(path: Path, frames: int) -> None:
    """OpenCV does not report a full disk: the file is simply cut short."""
    capture = cv2.VideoCapture(str(path))
    stored = capture.get(cv2.CAP_PROP_FRAME_COUNT) if capture.isOpened() else 0
    capture.release()
    if abs(stored - frames) > 1:
        raise RuntimeError(f"annotated video is incomplete: {stored:g} of {frames} frames")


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
    written = 0
    previous: ImageArray | None = None
    writer: cv2.VideoWriter | None = None
    current = None
    limits = limits or VideoLimits()
    deadline = time.monotonic() + limits.max_processing_seconds

    def check_time() -> None:
        # Checked between frames: one call into FFmpeg or the network cannot be interrupted.
        if time.monotonic() > deadline:
            raise VideoError(
                f"video takes more than {limits.max_processing_seconds:g} s to process; "
                "send a shorter or smaller one, or use a larger stride"
            )

    try:
        for index, fps, seconds, frame in iter_frames(path, limits):
            check_time()
            if index % stride == 0:
                current = detector(frame, conf)
                results.append(FrameResult(index, seconds, current))
            if annotated is not None:
                if writer is None:
                    height, width = _shrink(frame).shape[:2]
                    size = (width, height)
                    fourcc = cv2.VideoWriter.fourcc(*"VP80")
                    writer = cv2.VideoWriter(str(annotated), fourcc, fps, size)
                    if not writer.isOpened():
                        raise RuntimeError("no WebM encoder available")
                assert current is not None  # index 0 is always processed
                # The output has a constant rate: a frame stays on screen until the next
                # one is due, or an uneven video would play too fast.
                due = round(seconds * fps)
                while previous is not None and written < due:
                    check_time()  # one long gap can mean thousands of repeated frames
                    writer.write(previous)
                    written += 1
                previous = _shrink(draw(frame, current))
                if written <= due:
                    writer.write(previous)
                    written += 1
    finally:
        if writer is not None:
            writer.release()
    if annotated is not None:
        _check_complete(annotated, written)
    return results
