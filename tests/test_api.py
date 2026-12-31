from __future__ import annotations

import asyncio
import inspect
import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException

from pothole import api
from pothole.detector import PotholeDetector
from pothole.limits import UploadLimits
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


def test_oversized_upload_is_refused_before_it_is_stored() -> None:
    """Without Content-Length, reading must stop at the limit instead of at the end."""
    sent = 0

    async def endpoint(scope, receive, send):
        while (await receive())["more_body"]:
            pass

    async def receive():
        nonlocal sent
        sent += 1
        return {"type": "http.request", "body": b"x" * 65536, "more_body": sent < 1000}

    scope = {"type": "http", "method": "POST", "path": "/up", "headers": []}
    guard = UploadLimits(endpoint, {"/up": 65536})
    with pytest.raises(HTTPException) as error:
        asyncio.run(guard(scope, receive, None))
    assert error.value.status_code == 413
    assert sent == 3


def test_chunked_upload_above_the_limit_gets_413(client) -> None:
    def body():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n'
        for _ in range(11):
            yield bytes(1 << 20)
        yield b"\r\n--b--\r\n"

    headers = {"content-type": "multipart/form-data; boundary=b"}
    assert client.post("/v1/image", content=body(), headers=headers).status_code == 413


def test_small_chunked_upload_is_accepted(client) -> None:
    def body():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n'
        yield encoded()
        yield b"\r\n--b--\r\n"

    headers = {"content-type": "multipart/form-data; boundary=b"}
    response = client.post("/v1/image", content=body(), headers=headers)
    assert "content-length" not in response.request.headers
    assert response.status_code == 200


SCOPE = {"type": "http", "method": "POST", "path": "/up", "headers": []}


async def stalled():
    await asyncio.sleep(60)


async def whole_body():
    return {"type": "http.request", "body": b"x", "more_body": False}


def test_stalled_uploads_do_not_take_the_place_of_complete_ones() -> None:
    async def scenario() -> tuple[int, int]:
        served = 0

        async def endpoint(scope, receive, send):
            nonlocal served
            await receive()
            served += 1

        guard = UploadLimits(endpoint, {"/up": 10}, max_active=1, max_silence=0.2)
        idle = [asyncio.create_task(guard(SCOPE, stalled, None)) for _ in range(4)]
        await asyncio.sleep(0.05)
        await guard(SCOPE, whole_body, None)
        results = await asyncio.gather(*idle, return_exceptions=True)
        assert [e.status_code for e in results] == [408] * 4
        assert (guard._active, guard._receiving, guard._stored) == (0, 0, 0)
        return served, len(results)

    assert asyncio.run(scenario()) == (1, 4)


def test_work_connections_and_storage_are_limited() -> None:
    async def scenario() -> list[int]:
        statuses: list[int] = []
        gate = asyncio.Event()

        async def endpoint(scope, receive, send):
            await receive()
            await gate.wait()

        async def send(message):
            if message["type"] == "http.response.start":
                statuses.append(message["status"])

        working = UploadLimits(endpoint, {"/up": 10}, max_active=1)
        first = asyncio.create_task(working(SCOPE, whole_body, send))
        await asyncio.sleep(0.05)
        await working(SCOPE, whole_body, send)
        gate.set()
        await first

        crowded = UploadLimits(endpoint, {"/up": 10}, max_receiving=0)
        await crowded(SCOPE, whole_body, send)

        full = UploadLimits(endpoint, {"/up": 10}, max_stored=0)
        with pytest.raises(HTTPException) as error:
            await full(SCOPE, whole_body, send)
        return [*statuses, error.value.status_code]

    assert asyncio.run(scenario()) == [503, 503, 503]


def test_image_is_decoded_inside_the_slot(client, monkeypatch) -> None:
    free: list[int] = []
    original = api._decode_image
    monkeypatch.setattr(
        api, "_decode_image", lambda data: free.append(api._slots._value) or original(data)
    )
    client.post("/v1/image", files={"file": encoded()})
    assert free == [1]


def test_health_check_does_not_need_a_worker_thread() -> None:
    assert inspect.iscoroutinefunction(api.healthz)


def test_jpeg_header_edge_cases(client) -> None:
    plain = encoded()
    with_tem = plain[:2] + b"\xff\x01" + plain[2:]
    assert api._image_size(with_tem) == (640, 640)
    start = plain.index(b"\xff\xc0") + 5
    no_height = plain[:start] + b"\0\0" + plain[start + 2 :]
    assert client.post("/v1/image", files={"file": no_height}).status_code == 422
