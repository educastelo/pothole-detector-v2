"""Find photos of the same stretch of road by looking at them.

RDD2022 file numbers are shuffled and the files carry no location, so nothing in
the metadata says that two photos were taken a few metres apart. Two steps
recover it:

1. a generic image embedding proposes the most similar photos (fast, imprecise);
2. local features plus a RANSAC geometry check confirm that the pair really
   shows the same static scene (slow, precise).

Perceptual hashing alone is not enough: it only catches almost identical frames.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from pothole.dataset import HELD_OUT, IN_DOMAIN, SPLIT_INLIERS, load_country

NEIGHBOURS = 15
_FEATURES = 600
_SIDE = 640
# The camera car's bonnet and dashboard look the same in every photo it took and would
# "confirm" unrelated streets, so the bottom of the frame is ignored.
_VISIBLE = 0.72

Features = tuple[NDArray[np.float32], NDArray[np.uint8]]


def embed(paths: Sequence[Path], device: str = "cuda", batch: int = 64) -> NDArray[np.float32]:
    """L2-normalised ImageNet ResNet-50 embeddings."""
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model = model.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def load(path: Path) -> NDArray[np.uint8]:
        image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
        if image is None:
            raise ValueError(f"cannot read {path}")
        return cv2.resize(image, (288, 288), interpolation=cv2.INTER_AREA)[:, :, ::-1]  # type: ignore[return-value]

    chunks = []
    with ThreadPoolExecutor(4) as pool, torch.inference_mode():
        for start in range(0, len(paths), batch):
            images = np.stack(list(pool.map(load, paths[start : start + batch])))
            tensor = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255
            output = model((tensor - mean) / std)
            chunks.append(torch.nn.functional.normalize(output).cpu().numpy())
    return np.concatenate(chunks)


def candidate_pairs(embeddings: NDArray[np.float32], k: int = NEIGHBOURS) -> NDArray[np.int64]:
    """Unique ``(i, j)`` pairs, i < j, where one is in the other's top ``k``."""
    k = min(k, len(embeddings) - 1)
    found = []
    for start in range(0, len(embeddings), 2048):
        similarity = embeddings[start : start + 2048] @ embeddings.T
        rows = np.arange(len(similarity))
        similarity[rows, rows + start] = -np.inf
        top = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        left = np.repeat(rows + start, k)
        found.append(np.stack([left, top.reshape(-1)], axis=1))
    return np.unique(np.sort(np.concatenate(found), axis=1), axis=0)


def local_features(path: Path) -> Features:
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise ValueError(f"cannot read {path}")
    scale = _SIDE / max(grey.shape)
    grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    grey = grey[: int(grey.shape[0] * _VISIBLE)]
    keypoints, descriptors = cv2.SIFT.create(nfeatures=_FEATURES).detectAndCompute(grey, None)
    if descriptors is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    # OpenCV returns integers 0-255 stored as float32; uint8 is lossless and 4x smaller.
    return cv2.KeyPoint.convert(keypoints), descriptors.astype(np.uint8)  # type: ignore[return-value]


def inliers(a: Features, b: Features) -> int:
    """Number of feature matches consistent with one camera motion."""
    if len(a[0]) < 8 or len(b[0]) < 8:
        return 0
    # Exact nearest neighbours through one matrix product, faster than cv2.BFMatcher.
    x, y = a[1].astype(np.float32), b[1].astype(np.float32)
    squared = (x**2).sum(1)[:, None] + (y**2).sum(1)[None] - 2 * (x @ y.T)
    nearest = np.argpartition(squared, 1, axis=1)[:, :2]
    pair = np.take_along_axis(squared, nearest, axis=1)
    swap = pair[:, 0] > pair[:, 1]
    nearest[swap], pair[swap] = nearest[swap, ::-1], pair[swap, ::-1]
    good = np.flatnonzero(pair[:, 0] < 0.75**2 * pair[:, 1])
    # Many features matching one point is a sign of repeated texture, not of a match.
    unique = {int(nearest[q, 0]): int(q) for q in good}
    # Fewer matches than the acceptance cut can never reach it, so the geometry is skipped.
    # This must follow the cut: a higher floor silently drops the pairs in between.
    if len(unique) < SPLIT_INLIERS:
        return 0
    left, right = a[0][list(unique.values())], b[0][list(unique.keys())]
    try:
        _, mask = cv2.findFundamentalMat(left, right, cv2.USAC_MAGSAC, 1.5, 0.999, 2000)
    except cv2.error:
        # MAGSAC raises on some degenerate layouts. Treating those as "different place"
        # could hide a duplicate, so the classic estimator decides instead.
        _, mask = cv2.findFundamentalMat(left, right, cv2.FM_RANSAC, 1.5, 0.999, 2000)
    return 0 if mask is None else int(mask.sum())


def verify(paths: Sequence[Path], pairs: NDArray[np.int64], workers: int = 4) -> NDArray[np.int64]:
    cv2.setNumThreads(1)  # parallelism comes from the pool below
    with ThreadPoolExecutor(workers) as pool:
        features = list(pool.map(local_features, paths))
        counts = pool.map(lambda p: inliers(features[p[0]], features[p[1]]), pairs)
        return np.fromiter(counts, dtype=np.int64, count=len(pairs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/pairs"))
    parser.add_argument("--countries", nargs="+", default=[*IN_DOMAIN, HELD_OUT])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("embed", "verify"), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Countries are independent, so each stage is resumable country by country.
    for country in args.countries:
        paths = [s.path for s in load_country(args.raw, country)]
        embedding_file = args.out / f"{country}.embeddings.npy"
        pairs_file = args.out / f"{country}.npz"
        if args.stage == "embed" and not embedding_file.exists():
            # Written under another name first: a half-written file would pass for a finished one.
            partial = args.out / f"{country}.{os.getpid()}.partial.npy"
            np.save(partial, embed(paths, args.device))
            partial.replace(embedding_file)
        elif args.stage == "verify" and not pairs_file.exists():
            pairs = candidate_pairs(np.load(embedding_file))
            counts = verify(paths, pairs, args.workers)
            names = np.array([p.stem for p in paths])
            partial = args.out / f"{country}.{os.getpid()}.partial.npz"
            np.savez_compressed(partial, names=names, pairs=pairs, inliers=counts)
            partial.replace(pairs_file)
            print(
                f"{country}: {len(pairs)} candidates, {(counts >= SPLIT_INLIERS).sum()} confirmed"
            )


if __name__ == "__main__":
    main()
