"""Download selected countries of RDD2022 without fetching the whole archive.

The official Figshare file is a single 13.3 GB zip whose members are themselves
one zip per country. Norway alone accounts for 10.6 GB, so the outer archive is
read through HTTP range requests and only the requested members are copied, in
parallel blocks because a single connection is slow. The CRC-32 stored in the
outer archive is checked afterwards, so a corrupted transfer raises instead of
producing a silently broken dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RDD2022_URL = "https://ndownloader.figshare.com/files/38030910"
DEFAULT_COUNTRIES = ("India", "Japan", "Czech", "United_States", "China_MotorBike")
_CHUNK = 8 << 20


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable file backed by HTTP range requests."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._pos = 0
        with self._get(0, 0) as response:
            content_range = response.headers.get("Content-Range")
            if content_range is None:
                raise OSError(f"{url} does not support range requests")
            self._size = int(content_range.rsplit("/", 1)[1])

    def _get(self, start: int, end: int):  # type: ignore[no-untyped-def]
        request = urllib.request.Request(self._url, headers={"Range": f"bytes={start}-{end}"})
        return urllib.request.urlopen(request, timeout=120)

    def read_range(self, start: int, length: int, attempts: int = 4) -> bytes:
        """Stateless read, safe to call from several threads."""
        for attempt in range(attempts):
            try:
                with self._get(start, start + length - 1) as response:
                    payload: bytes = response.read()
                if len(payload) == length:
                    return payload
            # A cut connection raises IncompleteRead, which is not an OSError.
            except (OSError, http.client.HTTPException):
                if attempt == attempts - 1:
                    raise
        raise OSError(f"short read at offset {start}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = base + offset
        return self._pos

    def readinto(self, buffer) -> int:  # type: ignore[no-untyped-def]
        if self._pos >= self._size or len(buffer) == 0:
            return 0
        end = min(self._size, self._pos + len(buffer)) - 1
        payload = self.read_range(self._pos, end - self._pos + 1)
        buffer[: len(payload)] = payload
        self._pos += len(payload)
        return len(payload)


def _copy_member(remote: HttpRangeFile, info: zipfile.ZipInfo, target: Path, workers: int) -> str:
    """Copy one uncompressed member in parallel blocks; return its SHA-256."""
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{info.filename} is compressed; block copy is not possible")
    # The local header repeats the name and has its own extra field, whose length can
    # differ from the central directory, so the data offset must be read from it.
    header = remote.read_range(info.header_offset, 30)
    name_length = int.from_bytes(header[26:28], "little")
    extra_length = int.from_bytes(header[28:30], "little")
    origin = info.header_offset + 30 + name_length + extra_length

    with target.open("wb") as handle:
        handle.truncate(info.file_size)
        descriptor = handle.fileno()

        def fetch(offset: int) -> None:
            length = min(_CHUNK, info.file_size - offset)
            os.pwrite(descriptor, remote.read_range(origin + offset, length), offset)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fetch, range(0, info.file_size, _CHUNK)))

    crc, digest = 0, hashlib.sha256()
    with target.open("rb") as copied:
        while block := copied.read(_CHUNK):
            crc = zlib.crc32(block, crc)
            digest.update(block)
    if crc != info.CRC:
        raise OSError(f"CRC mismatch for {info.filename}")
    return digest.hexdigest()


def download(
    countries: tuple[str, ...], out_dir: Path, workers: int = 8
) -> dict[str, dict[str, object]]:
    """Fetch and extract ``countries``; already extracted ones are skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    remote = HttpRangeFile(RDD2022_URL)
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as outer:
        members = {country: outer.getinfo(f"RDD2022/{country}.zip") for country in countries}
    for country, info in members.items():
        if country in manifest:
            continue
        target = out_dir / f"{country}.zip"
        digest = _copy_member(remote, info, target, workers)
        with zipfile.ZipFile(target) as inner:
            # The official test images ship without labels, so they are useless here.
            inner.extractall(out_dir, [m for m in inner.namelist() if "/test/" not in m])
        target.unlink()
        manifest[country] = {"sha256": digest, "bytes": info.file_size}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{country}: {info.file_size / 1e6:.0f} MB, sha256 {digest}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--countries", nargs="+", default=list(DEFAULT_COUNTRIES))
    args = parser.parse_args()
    download(tuple(args.countries), args.out)


if __name__ == "__main__":
    main()
