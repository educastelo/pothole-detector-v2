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

BUSY = "server is busy, try again later"
RETRY = {"Retry-After": "10"}
# Boundaries and part headers around the file itself.
MULTIPART_OVERHEAD = 64 * 1024


# Uploads in progress may hold this much of /tmp together; compose.yaml sizes it accordingly.
MAX_STORED_BYTES = 200 * 1024 * 1024


class UploadLimits:
    """Cap body size, upload time and work, without letting idle connections block anyone.

    A place in the work queue is taken only once the whole body has arrived. Connections
    that are still sending are limited separately: by number, by silence and by the space
    they use together. A client that opens many slow connections on purpose can still fill
    ``max_receiving``; limiting each address is the job of the proxy in front.
    """

    def __init__(
        self,
        app: ASGIApp,
        max_bytes: Mapping[str, int],
        max_active: int = 4,
        max_receiving: int = 64,
        max_seconds: float = 60.0,
        max_silence: float = 5.0,
        max_stored: int = MAX_STORED_BYTES,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.max_active = max_active
        self.max_receiving = max_receiving
        self.max_seconds = max_seconds
        self.max_silence = max_silence
        self.max_stored = max_stored
        # Only touched from the event loop, so no lock is needed.
        self._active = 0
        self._receiving = 0
        self._stored = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        file_limit = self.max_bytes.get(scope["path"]) if scope["type"] == "http" else None
        if file_limit is None or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        limit = file_limit + MULTIPART_OVERHEAD
        message = f"file is larger than {file_limit // (1024 * 1024)} MB"
        # Without Content-Length (chunked upload) the request goes on and is counted below.
        declared = dict(scope["headers"]).get(b"content-length", b"0")
        if not declared.isdigit() or int(declared) > limit:
            await JSONResponse({"detail": message}, 413)(scope, receive, send)
            return
        # Checked before receiving too: no point in uploading 50 MB to be refused at the end.
        if self._active >= self.max_active or self._receiving >= self.max_receiving:
            await JSONResponse({"detail": BUSY}, 503, RETRY)(scope, receive, send)
            return

        deadline = time.monotonic() + self.max_seconds
        received = 0
        complete = False

        async def limited() -> Message:
            nonlocal received, complete
            if complete:  # from here on the server only waits for a disconnect
                return await receive()
            patience = min(self.max_silence, max(0.0, deadline - time.monotonic()))
            try:
                event = await asyncio.wait_for(receive(), patience)
            except TimeoutError:
                raise HTTPException(408, "upload took too long") from None
            size = len(event.get("body", b""))
            received += size
            self._stored += size
            if received > limit:
                raise HTTPException(413, message)
            if self._stored > self.max_stored:
                raise HTTPException(503, BUSY, RETRY)
            if not event.get("more_body", False):
                if self._active >= self.max_active:
                    raise HTTPException(503, BUSY, RETRY)
                complete = True
                self._receiving -= 1
                self._active += 1
            return event

        self._receiving += 1
        try:
            await self.app(scope, limited, send)
        finally:
            self._stored -= received
            if complete:
                self._active -= 1
            else:
                self._receiving -= 1
