"""Limits applied while a request is still arriving.

The web framework stores the whole upload in ``/tmp`` before an endpoint runs, so a size
check inside the endpoint comes too late. This ASGI middleware counts bytes as they arrive.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Boundaries and part headers around the file itself.
MULTIPART_OVERHEAD = 64 * 1024


class UploadLimits:
    """Cap body size, upload time and number of uploads held at once."""

    def __init__(
        self,
        app: ASGIApp,
        max_bytes: Mapping[str, int],
        max_active: int = 4,
        max_seconds: float = 60.0,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.max_active = max_active
        self.max_seconds = max_seconds
        self._active = 0  # only touched from the event loop, so no lock is needed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        file_limit = self.max_bytes.get(scope["path"]) if scope["type"] == "http" else None
        if file_limit is None or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        limit = file_limit + MULTIPART_OVERHEAD
        message = f"file is larger than {file_limit // (1024 * 1024)} MB"
        declared = dict(scope["headers"]).get(b"content-length", b"0")
        if not declared.isdigit() or int(declared) > limit:
            await JSONResponse({"detail": message}, 413)(scope, receive, send)
            return
        if self._active >= self.max_active:
            busy = JSONResponse(
                {"detail": "server is busy, try again later"}, 503, {"Retry-After": "10"}
            )
            await busy(scope, receive, send)
            return

        deadline = time.monotonic() + self.max_seconds
        received = 0
        complete = False

        async def limited() -> Message:
            nonlocal received, complete
            if complete:  # from here on the server only waits for a disconnect
                return await receive()
            try:
                event = await asyncio.wait_for(receive(), max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                raise HTTPException(408, "upload took too long") from None
            # Content-Length can be absent (chunked), so the bytes are what counts.
            received += len(event.get("body", b""))
            if received > limit:
                raise HTTPException(413, message)
            complete = not event.get("more_body", False)
            return event

        self._active += 1
        try:
            await self.app(scope, limited, send)
        finally:
            self._active -= 1
