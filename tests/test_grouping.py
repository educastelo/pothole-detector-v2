from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pothole.dataset import SPLIT_INLIERS
from pothole.grouping import candidate_pairs, inliers, local_features


def scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((640, 640), 128, np.uint8)
    for _ in range(250):
        x, y = rng.integers(0, 620, 2).tolist()
        w, h = rng.integers(6, 40, 2).tolist()
        cv2.rectangle(image, (x, y), (x + w, y + h), int(rng.integers(0, 255)), -1)
    return image


def test_shifted_view_is_confirmed_and_other_scene_is_not(tmp_path: Path) -> None:
    base = scene(0)
    moved = cv2.warpAffine(base, np.float32([[1.05, 0, 12], [0, 1.05, -8]]), (640, 640))
    for name, image in {"a": base, "b": moved, "c": scene(1)}.items():
        cv2.imwrite(str(tmp_path / f"{name}.png"), image)
    a, b, c = (local_features(tmp_path / f"{n}.png") for n in "abc")
    assert inliers(a, b) >= SPLIT_INLIERS
    assert inliers(a, c) < SPLIT_INLIERS


def test_estimator_failure_falls_back_instead_of_hiding_a_pair(tmp_path: Path, monkeypatch) -> None:
    cv2.imwrite(str(tmp_path / "a.png"), scene(0))
    a = local_features(tmp_path / "a.png")
    original = cv2.findFundamentalMat

    def flaky(left, right, method, *rest):
        if method == cv2.USAC_MAGSAC:
            raise cv2.error("degenerate")
        return original(left, right, method, *rest)

    monkeypatch.setattr(cv2, "findFundamentalMat", flaky)
    assert inliers(a, a) >= SPLIT_INLIERS


def test_candidate_pairs_are_unique_and_exclude_self() -> None:
    vectors = np.float32([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    assert candidate_pairs(vectors, k=1).tolist() == [[0, 1], [2, 3]]


def test_every_pair_the_split_accepts_is_reported() -> None:
    """A pair with as many matches as the cut must not be dropped before the geometry."""
    rng = np.random.default_rng(0)
    points = rng.uniform(50, 590, (SPLIT_INLIERS, 2)).astype(np.float32)
    descriptors = rng.integers(0, 255, (SPLIT_INLIERS, 128)).astype(np.uint8)
    moved = (points * 1.02 + 5).astype(np.float32)
    assert inliers((points, descriptors), (moved, descriptors)) == SPLIT_INLIERS
