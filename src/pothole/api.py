"""HTTP API: potholes in an image or a short video."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from starlette.background import BackgroundTask

from pothole.detector import Detections, ImageArray, OnnxBackend, PotholeDetector, draw
from pothole.limits import UploadLimits
from pothole.video import VideoError, VideoLimits, process_video

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
VIDEO_LIMITS = VideoLimits()
STATIC = Path(__file__).parent / "static"
_CHUNK = 1 << 20

# Two jobs at a time: ONNX Runtime already uses several threads per request, so more
# parallel requests would only make every one of them slower.
_slots = threading.BoundedSemaphore(2)


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    score: float


class ImageResult(BaseModel):
    width: int
    height: int
    threshold: float
    inference_ms: float
    detections: list[Box]


class Frame(BaseModel):
    index: int
    seconds: float
    detections: list[Box]


class VideoResult(BaseModel):
    threshold: float
    frames_analyzed: int
    frames_with_potholes: int
    frames: list[Frame]


def _boxes(detections: Detections) -> list[Box]:
    return [
        Box(x1=x1, y1=y1, x2=x2, y2=y2, score=score)
        for (x1, y1, x2, y2), score in zip(
            detections.boxes.tolist(), detections.scores.tolist(), strict=True
        )
    ]


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Tests inject a fake detector before startup.
    if getattr(app.state, "detector", None) is None:
        path = os.environ.get("POTHOLE_MODEL", "release/pothole-v2.onnx")
        if not Path(path).is_file():
            raise RuntimeError(f"model not found at {path}: download it from the Releases page")
        threads = int(os.environ.get("POTHOLE_THREADS", "4"))
        app.state.detector = PotholeDetector(OnnxBackend(path, threads=threads))
    yield


app = FastAPI(title="Pothole detector", version="2.0.0", lifespan=_lifespan)
app.add_middleware(
    UploadLimits, max_bytes={"/v1/image": MAX_IMAGE_BYTES, "/v1/video": MAX_VIDEO_BYTES}
)
# Best F1 on the validation split; tests/test_api.py keeps it equal to results/metrics.json.
RELEASE_THRESHOLD = 0.307577520608902
DEFAULT_THRESHOLD = float(os.environ.get("POTHOLE_THRESHOLD", RELEASE_THRESHOLD))
Threshold = Annotated[float, Query(ge=0.01, le=1.0, description="Minimum score")]


@contextmanager
def _slot() -> Iterator[None]:
    if not _slots.acquire(timeout=30):
        raise HTTPException(503, "server is busy, try again later")
    try:
        yield
    finally:
        _slots.release()


def _read(upload: UploadFile, limit: int) -> bytes:
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file is larger than {limit // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(422, "file is empty")
    return data


def _image_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from a JPEG or PNG header, without decoding pixels.

    A few kilobytes can declare a gigapixel image; the size has to be known before
    the decoder allocates memory for it.
    """
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] != b"\xff\xd8":
        return None
    position = 2
    while position + 9 <= len(data):
        if data[position] != 0xFF:
            return None
        marker = data[position + 1]
        if marker == 0xFF:  # fill byte
            position += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:  # markers without a length field
            position += 2
            continue
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height = int.from_bytes(data[position + 5 : position + 7], "big")
            width = int.from_bytes(data[position + 7 : position + 9], "big")
            return width, height
        position += 2 + int.from_bytes(data[position + 2 : position + 4], "big")
    return None


def _decode_image(data: bytes) -> ImageArray:
    size = _image_size(data)
    if size is None:
        raise HTTPException(415, "only JPEG and PNG images are accepted")
    if 0 in size:  # a JPEG may leave its height for later, which would dodge the next check
        raise HTTPException(422, "image does not declare its size")
    if size[0] * size[1] > MAX_IMAGE_PIXELS:
        raise HTTPException(413, "image has too many pixels")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(422, "image is corrupted")
    return image  # type: ignore[return-value]


# Runs on the event loop: worker threads can all be busy with uploads, and a health check
# waiting for one would report a working container as broken.
@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


# The detection endpoints are plain ``def`` so FastAPI runs them in worker threads:
# inference is blocking and would otherwise stall the event loop.
@app.post("/v1/image", response_model=ImageResult)
def detect_image(
    request: Request,
    file: Annotated[UploadFile, File()],
    threshold: Threshold = DEFAULT_THRESHOLD,
    render: Annotated[bool, Query(description="Return an annotated JPEG")] = False,
) -> ImageResult | Response:
    # Decoding is inside the slot too: 25 megapixels take 75 MB once decoded.
    with _slot():
        image = _decode_image(_read(file, MAX_IMAGE_BYTES))
        start = time.perf_counter()
        detections = request.app.state.detector(image, threshold)
        elapsed = (time.perf_counter() - start) * 1000
        if render:
            ok, encoded = cv2.imencode(".jpg", draw(image, detections))
            if not ok:
                raise HTTPException(500, "could not encode the result")
            return Response(encoded.tobytes(), media_type="image/jpeg")
    return ImageResult(
        width=image.shape[1],
        height=image.shape[0],
        threshold=threshold,
        inference_ms=round(elapsed, 2),
        detections=_boxes(detections),
    )


def _spool(upload: UploadFile, target: Path) -> None:
    total = 0
    with target.open("wb") as handle:
        while chunk := upload.file.read(_CHUNK):
            total += len(chunk)
            if total > MAX_VIDEO_BYTES:
                raise HTTPException(413, f"file is larger than {MAX_VIDEO_BYTES >> 20} MB")
            handle.write(chunk)
    if total == 0:
        raise HTTPException(422, "file is empty")


@app.post("/v1/video", response_model=VideoResult)
def detect_video(
    request: Request,
    file: Annotated[UploadFile, File()],
    threshold: Threshold = DEFAULT_THRESHOLD,
    stride: Annotated[int, Query(ge=1, le=30, description="Analyze every n-th frame")] = 5,
    render: Annotated[bool, Query(description="Return an annotated WebM")] = False,
) -> VideoResult | Response:
    workdir = tempfile.TemporaryDirectory(prefix="pothole-")
    try:
        source = Path(workdir.name) / "input"
        output = Path(workdir.name) / "annotated.webm"
        with _slot():
            _spool(file, source)
            file.file.close()  # frees the framework's copy; /tmp is small
            frames = process_video(
                source,
                request.app.state.detector,
                threshold,
                stride,
                VIDEO_LIMITS,
                output if render else None,
            )
    except VideoError as error:
        workdir.cleanup()
        raise HTTPException(422, str(error)) from error
    except BaseException:
        workdir.cleanup()
        raise
    if render:
        # The file is streamed after this function returns, so cleanup must wait.
        return FileResponse(
            output, media_type="video/webm", background=BackgroundTask(workdir.cleanup)
        )
    workdir.cleanup()
    return VideoResult(
        threshold=threshold,
        frames_analyzed=len(frames),
        frames_with_potholes=sum(len(f.detections) > 0 for f in frames),
        frames=[
            Frame(index=f.index, seconds=round(f.seconds, 3), detections=_boxes(f.detections))
            for f in frames
        ],
    )
