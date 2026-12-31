"""Repeat the review's attacks against a running container and record what happened.

Needs ``docker compose up`` and ffmpeg. The service must refuse or finish each attack,
keep answering the health check and never restart.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

HEALTH_LIMIT = 3.0  # seconds, the timeout of the container health check


def docker(*arguments: str) -> str:
    return subprocess.run(
        ["docker", *arguments], capture_output=True, text=True, check=True
    ).stdout.strip()


class HealthProbe(threading.Thread):
    """Calls /healthz during an attack and keeps the slowest answer."""

    def __init__(self, base: str) -> None:
        super().__init__(daemon=True)
        self.base, self.done, self.slowest, self.failures = base, threading.Event(), 0.0, 0

    def run(self) -> None:
        while not self.done.is_set():
            start = time.monotonic()
            try:
                httpx.get(f"{self.base}/healthz", timeout=30).raise_for_status()
            except httpx.HTTPError:
                self.failures += 1
            self.slowest = max(self.slowest, time.monotonic() - start)
            time.sleep(0.1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=Path("results/stress_api.json"))
    args = parser.parse_args()
    report: dict[str, Any] = {}

    def stalled_connections(photo: bytes, count: int) -> None:
        """Connections that announce an upload and go silent must not block a real one."""
        address = httpx.URL(args.base)
        head = (
            b"POST /v1/image HTTP/1.1\r\nHost: x\r\nContent-Length: 1000000\r\n"
            b"Content-Type: multipart/form-data; boundary=x\r\n\r\n--x\r\n"
        )
        sockets = [
            socket.create_connection((address.host, address.port or 80)) for _ in range(count)
        ]
        for connection in sockets:
            connection.sendall(head)
        time.sleep(1)
        start = time.monotonic()
        attack(f"one photo while {count} connections are stalled", "/v1/image", [photo])
        replies = []
        for connection in sockets:
            connection.settimeout(90)
            replies.append(connection.recv(200).split(b"\r\n")[0].decode())
            connection.close()
        entry = report[f"one photo while {count} connections are stalled"]
        entry["stalled_connections_got"] = dict(Counter(replies))
        entry["stalled_connections_closed_after_s"] = round(time.monotonic() - start + 1, 1)

    def attack(name: str, path: str, bodies: list[bytes]) -> None:
        def send(body: bytes) -> tuple[str, float, str]:
            start = time.monotonic()
            try:
                answer = httpx.post(f"{args.base}{path}", files={"file": body}, timeout=180)
                code, detail = str(answer.status_code), ""
                if answer.status_code != 200:
                    detail = str(answer.json().get("detail"))
            except httpx.HTTPError as error:
                code, detail = "connection closed", type(error).__name__
            return code, time.monotonic() - start, detail

        probe = HealthProbe(args.base)
        probe.start()
        with ThreadPoolExecutor(len(bodies)) as pool:
            answers = list(pool.map(send, bodies))
        probe.done.set()
        probe.join()
        state = json.loads(docker("inspect", args.container))[0]
        report[name] = {
            "requests": len(bodies),
            "answers": dict(sorted(Counter(code for code, _, _ in answers).items())),
            "messages": sorted({detail for *_, detail in answers if detail}),
            "slowest_answer_s": round(max(seconds for _, seconds, _ in answers), 1),
            "slowest_health_check_s": round(probe.slowest, 2),
            "health_check_failures": probe.failures,
            "container_restarts": state["RestartCount"],
            "still_running": state["State"]["Running"],
        }
        print(name, json.dumps(report[name]), flush=True)

    rng = np.random.default_rng(0)
    small = cv2.resize(rng.integers(0, 255, (50, 50, 3), np.uint8), (5000, 5000))
    photo = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes()
    with tempfile.TemporaryDirectory() as folder:
        clip = Path(folder) / "4k.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-threads", "4", "-f", "lavfi", "-i",
             "testsrc=s=3840x2160:r=60:d=29", "-c:v", "libx264", "-preset", "ultrafast",
             "-pix_fmt", "yuv420p", str(clip)], check=True,
        )  # fmt: skip
        video = clip.read_bytes()
    padded = video + bytes(max(0, 45 * 2**20 - len(video)))  # players ignore the tail
    attack("16 photos of 25 megapixels", "/v1/image", [photo] * 16)
    attack("4 videos of 45 MB", "/v1/video?stride=30", [padded] * 4)
    attack("300 MB body", "/v1/video", [bytes(300 * 2**20)])
    attack("2 videos in 4K, every frame, rendered", "/v1/video?render=true&stride=1", [video] * 2)
    attack("45 photos at once", "/v1/image", [photo] * 45)
    stalled_connections(photo, 4)
    stalled_connections(photo, 40)
    attack("one ordinary photo afterwards", "/v1/image", [photo])
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    bad = [
        name
        for name, r in report.items()
        if r["container_restarts"] or not r["still_running"] or r["health_check_failures"]
        or r["slowest_health_check_s"] > HEALTH_LIMIT
        or "500" in r["answers"] or ("one" in name and r["answers"] != {"200": 1})
    ]  # fmt: skip
    if bad:
        raise SystemExit(f"failed: {bad}")


if __name__ == "__main__":
    main()
