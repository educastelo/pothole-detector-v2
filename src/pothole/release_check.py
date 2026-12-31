"""Refuse to publish files that carry local paths, user names or Git details.

Training and export tools write where they ran into the weights. Compressed or pickled
content hides that from a plain text search, so archives are opened member by member.
"""

from __future__ import annotations

import argparse
import getpass
import re
import socket
import zipfile
from collections.abc import Iterator
from pathlib import Path

# Folders of personal machines, plus the keys Ultralytics uses for repository details.
PATTERNS = (
    rb"/home/[\w.-]+",
    rb"/Users/[\w.-]+",
    rb"/run/media/[\w.-]+",
    rb"/root/",
    rb"/tmp/[\w.-]+",
    rb"[A-Za-z]:\\+Users\\+[\w.-]+",
    rb"[\w.+-]+@(?!users\.noreply)[\w-]+\.(?:com|org|net|br)\b",
    rb"\bgit@|\borigin/main\b",
)


def contents(path: Path) -> Iterator[tuple[str, bytes]]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                yield f"{path.name}:{name}", archive.read(name)
    else:
        yield path.name, path.read_bytes()


def findings(path: Path, extra: tuple[str, ...] = ()) -> list[str]:
    """Readable description of everything private found in ``path``."""
    patterns = [*PATTERNS, *(re.escape(word).encode() for word in extra if len(word) > 3)]
    found = []
    for name, data in contents(path):
        # Tensor storage is random bytes; short matches there would be chance, and the
        # patterns are long enough for that not to happen in practice.
        for pattern in patterns:
            found += [f"{name}: {m.group()[:80]!r}" for m in re.finditer(pattern, data)]
    return found


def git_details(path: Path) -> list[str]:
    """Keys of the repository record inside a PyTorch checkpoint, if any survived."""
    if path.suffix != ".pt":
        return []
    import torch
    from ultralytics import YOLO  # noqa: F401  (registers the classes the file refers to)

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return [
        f"{path.name}: {k}" for k in ("git", "train_args", "train_results") if checkpoint.get(k)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("release"))
    folder = parser.parse_args().folder
    machine = (getpass.getuser(), socket.gethostname())
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"{folder} is empty")
    problems = [f for path in files for f in (*findings(path, machine), *git_details(path))]
    for problem in problems:
        print(problem)
    if problems:
        raise SystemExit(f"{len(problems)} private details found")
    print(f"{len(files)} files checked, nothing private found")


if __name__ == "__main__":
    main()
