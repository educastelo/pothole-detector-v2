from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pothole import api
from pothole.detector import PotholeDetector
from pothole.video import VideoLimits


@pytest.fixture
def client(backend, monkeypatch):
    monkeypatch.setattr(api.app.state, "detector", PotholeDetector(backend), raising=False)
    with TestClient(api.app) as test_client:
        yield test_client


def encoded(extension: str = ".jpg") -> bytes:
    return cv2.imencode(extension, np.zeros((640, 640, 3), np.uint8))[1].tobytes()


@pytest.fixture
def clip(tmp_path: Path) -> bytes:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(20):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    return path.read_bytes()


def test_health_and_page(client) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert "Pothole" in client.get("/").text


@pytest.mark.parametrize("extension", [".jpg", ".png"])
def test_image(client, extension: str) -> None:
    response = client.post("/v1/image?threshold=0.5", files={"file": encoded(extension)})
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"], len(body["detections"])) == (640, 640, 1)


def test_image_render(client) -> None:
    response = client.post("/v1/image?render=true", files={"file": encoded()})
    assert response.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(response.content, np.uint8), 1).shape == (640, 640, 3)


def huge_png() -> bytes:
    header = struct.pack(">IIBBBBB", 50_000, 50_000, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + header
    return (
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + chunk + struct.pack(">I", zlib.crc32(chunk))
    )


@pytest.mark.parametrize(
    ("payload", "status"),
    [(b"", 422), (b"not an image", 415), (encoded()[:300], 422), (huge_png(), 413)],
)
def test_bad_images_are_rejected(client, payload: bytes, status: int) -> None:
    assert client.post("/v1/image", files={"file": ("x.jpg", payload)}).status_code == status


def test_image_size_limit(client, monkeypatch) -> None:
    monkeypatch.setattr(api, "MAX_IMAGE_BYTES", 100)
    assert client.post("/v1/image", files={"file": encoded()}).status_code == 413


def test_threshold_is_validated(client) -> None:
    assert client.post("/v1/image?threshold=2", files={"file": encoded()}).status_code == 422


def test_video(client, clip: bytes) -> None:
    body = client.post("/v1/video?stride=5", files={"file": clip}).json()
    assert body["frames_analyzed"] == body["frames_with_potholes"] == 4
    assert body["frames"][1]["seconds"] == 0.5


def test_video_render_is_playable(client, clip: bytes, tmp_path: Path) -> None:
    response = client.post("/v1/video?render=true", files={"file": clip})
    assert response.headers["content-type"] == "video/webm"
    path = tmp_path / "out.webm"
    path.write_bytes(response.content)
    assert cv2.VideoCapture(str(path)).read()[0]


def test_video_limits(client, clip: bytes, monkeypatch) -> None:
    assert client.post("/v1/video", files={"file": b"garbage"}).status_code == 422
    monkeypatch.setattr(api, "VIDEO_LIMITS", VideoLimits(max_seconds=1))
    response = client.post("/v1/video", files={"file": clip})
    assert response.status_code == 422 and "longer" in response.json()["detail"]
    monkeypatch.setattr(api, "MAX_VIDEO_BYTES", 100)
    assert client.post("/v1/video", files={"file": clip}).status_code == 413


def test_temporary_files_are_removed(client, clip: bytes, tmp_path: Path, monkeypatch) -> None:
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setattr(api.tempfile, "tempdir", str(spool))
    client.post("/v1/video?render=true", files={"file": clip})
    client.post("/v1/video", files={"file": b"garbage"})
    assert list(spool.glob("pothole-*")) == []


def test_default_threshold_is_the_one_chosen_on_validation() -> None:
    metrics = json.loads((Path(__file__).parent.parent / "results/metrics.json").read_text())
    assert metrics["thresholds"]["v2"] == api.RELEASE_THRESHOLD
