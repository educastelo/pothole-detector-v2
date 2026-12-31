"""Second, stronger search for test photos whose place also occurs in training or validation.

The split was built with a light matcher (600 features). Measuring leakage with the same
matcher is circular, so this one uses four times the features at a higher resolution, and
looks for neighbours of each test photo only among the photos it must not resemble. The
candidates of the light matcher are added, because being neighbours is not symmetric: a test
photo can be among the closest to a training photo without the opposite being true.

The rule was fixed before any score was computed on the reduced test set. A test photo is
removed when at least one of these holds for a training or validation photo:

* ``inliers`` >= cut, the smallest cut that at most 0.1% of the control pairs reach
  (controls are photos from two different countries, which cannot show the same place);
* the light matcher accepts the pair with its floor corrected to ``SPLIT_INLIERS``;
* the perceptual hashes differ in at most 8 bits (the split only used 6).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from pothole.dataset import IN_DOMAIN, SPLIT_INLIERS, hash_all, near_pairs, read_manifest

FEATURES, SIDE, VISIBLE = 2500, 960, 0.72
NEIGHBOURS = 30
CONTROL_PAIRS = 20_000
CONTROL_RATE = 0.001
LOOSE_HASH = 8
SEED = 0


def extract(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    scale = SIDE / max(grey.shape)
    grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    grey = grey[: int(grey.shape[0] * VISIBLE)]
    keypoints, descriptors = cv2.SIFT.create(nfeatures=FEATURES).detectAndCompute(grey, None)
    points = np.zeros((FEATURES, 2), np.float32)
    packed = np.zeros((FEATURES, 128), np.uint8)
    count = min(len(keypoints), FEATURES)
    if count:
        points[:count] = cv2.KeyPoint.convert(keypoints)[:count]
        packed[:count] = descriptors[:count].astype(np.uint8)
    return points, packed, count


def geometry(left: np.ndarray, right: np.ndarray) -> int:
    if len(left) < 8:
        return 0
    try:
        _, mask = cv2.findFundamentalMat(left, right, cv2.USAC_MAGSAC, 1.5, 0.999, 2000)
    except cv2.error:
        _, mask = cv2.findFundamentalMat(left, right, cv2.FM_RANSAC, 1.5, 0.999, 2000)
    return 0 if mask is None else int(mask.sum())


def candidates(samples: list, embeddings: np.ndarray) -> np.ndarray:
    """(test photo, one of its nearest training/validation photos) index pairs."""
    split = np.array([s.split for s in samples])
    test, other = np.flatnonzero(split == "test"), np.flatnonzero(np.isin(split, ["train", "val"]))
    pairs = []
    for start in range(0, len(test), 512):
        rows = test[start : start + 512]
        near = np.argpartition(-(embeddings[rows] @ embeddings[other].T), NEIGHBOURS)
        near = near[:, :NEIGHBOURS]
        pairs.append(np.stack([np.repeat(rows, NEIGHBOURS), other[near].reshape(-1)], axis=1))
    return np.concatenate(pairs)


def extract_all(samples: list, photos: np.ndarray, work: Path, workers: int) -> None:
    """Features of the photos at these indices, kept on disk because they do not fit in RAM."""
    work.mkdir(parents=True, exist_ok=True)
    # One row per photo of the manifest; -1 marks photos not extracted yet, so it resumes.
    counts_file = work / "counts.npy"
    mode = "r+" if counts_file.exists() else "w+"
    points = np.lib.format.open_memmap(
        work / "points.npy", mode, np.float32, (len(samples), FEATURES, 2)
    )
    packed = np.lib.format.open_memmap(
        work / "descriptors.npy", mode, np.uint8, (len(samples), FEATURES, 128)
    )
    counts = np.load(counts_file) if mode == "r+" else np.full(len(samples), -1)
    missing = photos[counts[photos] < 0]
    print(f"{len(missing)} photos to extract", flush=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(workers) as pool:
        # Small batches: pool.map would otherwise keep every finished result in memory.
        for start in range(0, len(missing), 64):
            rows = missing[start : start + 64]
            for row, (p, d, n) in zip(
                rows, pool.map(extract, [samples[i].path for i in rows]), strict=True
            ):
                points[row], packed[row], counts[row] = p, d, n
            if start % 2560 == 0:
                points.flush()
                packed.flush()
                np.save(counts_file, counts)
                print(f"{start}/{len(missing)}", flush=True)
    points.flush()
    packed.flush()
    np.save(counts_file, counts)


def stage_pairs(args: argparse.Namespace) -> None:
    """Choose candidates and controls, then extract features of every photo involved."""
    samples = [s for s in read_manifest(args.manifest, args.raw) if s.country in IN_DOMAIN]
    country = np.array([s.country for s in samples])
    index = {s.name: i for i, s in enumerate(samples)}
    test = np.flatnonzero(np.array([s.split for s in samples]) == "test")
    found = []
    for name in IN_DOMAIN:
        rows = np.flatnonzero(country == name)
        # Same order as grouping.py: annotation files sorted by name.
        embedding = np.load(args.pairs / f"{name}.embeddings.npy")
        if len(embedding) != len(rows):
            raise ValueError(f"{name}: embeddings do not match the manifest")
        found.append(rows[candidates([samples[i] for i in rows], embedding)])
    near = np.concatenate(found)
    from_test = near
    split = np.array([s.split for s in samples])
    known = [near]
    for name in IN_DOMAIN:
        with np.load(args.light / f"{name}.npz") as data:
            listed = np.array([index[str(n)] for n in data["names"]])[data["pairs"]]
        for pair in (listed, listed[:, ::-1]):
            keep = (split[pair[:, 0]] == "test") & np.isin(split[pair[:, 1]], ["train", "val"])
            known.append(pair[keep])
    near = np.unique(np.concatenate(known), axis=0)
    rng = np.random.default_rng(SEED)
    # Controls reuse photos already needed by the candidates, so they cost no extraction.
    used = np.unique(from_test[:, 1])
    drawn = np.stack([rng.choice(test, 4 * CONTROL_PAIRS), rng.choice(used, 4 * CONTROL_PAIRS)], 1)
    same = country[drawn[:, 0]] == country[drawn[:, 1]]
    control, control_same = drawn[~same][:CONTROL_PAIRS], drawn[same][:CONTROL_PAIRS]

    photos = np.unique(np.concatenate([near, control, control_same]))
    print(f"{len(near)} candidate pairs, {len(photos)} photos", flush=True)
    extract_all(samples, photos, args.work, args.workers)
    np.savez(
        args.work / "pairs.npz", near=near, control=control, control_same=control_same,
        names=np.array([s.name for s in samples]),
    )  # fmt: skip


def count_inliers(pairs: np.ndarray, work: Path, workers: int) -> np.ndarray:
    """Mutual nearest neighbours with a ratio test on the GPU, geometry on the CPU."""
    import torch

    counts = np.load(work / "counts.npy")
    points = np.load(work / "points.npy", mmap_mode="r")
    packed = np.load(work / "descriptors.npy", mmap_mode="r")
    order = np.argsort(pairs[:, 0], kind="stable")
    result = np.zeros(len(pairs), np.int64)

    def load(rows: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(packed[rows])).cuda().float()

    def match(rows: np.ndarray) -> list:
        left, right = pairs[rows, 0], pairs[rows, 1]
        unique, inverse = np.unique(left, return_inverse=True)
        a, b = load(unique)[torch.from_numpy(inverse).cuda()], load(right)
        # Unused rows are zero vectors; pushing them away keeps them out of every match.
        steps = torch.arange(FEATURES, device="cuda")
        empty_a = steps[None] >= torch.from_numpy(counts[left]).cuda()[:, None]
        empty_b = steps[None] >= torch.from_numpy(counts[right]).cuda()[:, None]
        squared = (a**2).sum(2)[:, :, None] + (b**2).sum(2)[:, None] - 2 * a @ b.transpose(1, 2)
        squared.masked_fill_(empty_a[:, :, None], torch.inf)
        squared.masked_fill_(empty_b[:, None], torch.inf)
        best, where = squared.topk(2, dim=2, largest=False)
        back = squared.argmin(1)
        mutual = torch.gather(back, 1, where[:, :, 0]) == steps[None]
        good = (best[:, :, 0] < 0.75**2 * best[:, :, 1]) & mutual & ~empty_a
        good_cpu, where_cpu = good.cpu().numpy(), where[:, :, 0].cpu().numpy()
        jobs = []
        for k, row in enumerate(rows):
            q = np.flatnonzero(good_cpu[k])
            jobs.append((row, points[left[k]][q], points[right[k]][where_cpu[k][q]]))
        return jobs

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(workers) as pool, torch.inference_mode():
        for start in range(0, len(order), 24):
            jobs = match(order[start : start + 24])
            for (row, _, _), n in zip(
                jobs, pool.map(lambda j: geometry(*j[1:]), jobs), strict=True
            ):
                result[row] = n
            if start % 24_000 == 0:
                print(f"{start}/{len(order)}", flush=True)
    return result


def stage_match(args: argparse.Namespace) -> None:
    with np.load(args.work / "pairs.npz") as data:
        sets = {k: data[k] for k in ("near", "control", "control_same")}
    np.savez(
        args.work / "inliers.npz",
        **{k: count_inliers(v, args.work, args.workers) for k, v in sets.items()},
    )


def stage_report(args: argparse.Namespace) -> None:
    samples = read_manifest(args.manifest, args.raw)
    by_name = {s.name: s for s in samples}
    with np.load(args.work / "pairs.npz") as data:
        near, names = data["near"], data["names"]
    with np.load(args.work / "inliers.npz") as data:
        inliers, control, control_same = data["near"], data["control"], data["control_same"]
    allowed = int(CONTROL_RATE * len(control))
    cut = next(c for c in range(8, 1000) if int((control >= c).sum()) <= allowed)

    reasons: dict[str, dict[str, tuple[int, str]]] = {}
    linked_to_train: set[str] = set()

    def add(test: str, other: str, reason: str, value: int) -> None:
        kept = reasons.setdefault(test, {})
        if by_name[other].split == "train":
            linked_to_train.add(test)
        if reason not in kept or (value > kept[reason][0]) == (reason != "hash"):
            kept[reason] = (value, other)

    for (i, j), n in zip(near[inliers >= cut], inliers[inliers >= cut], strict=True):
        add(str(names[i]), str(names[j]), "strong", int(n))
    floor = {"pairs": 0, "pairs_with_15_to_19_inliers": 0}
    for country in IN_DOMAIN:
        with np.load(args.light / f"{country}.npz") as data:
            chosen = data["inliers"] >= SPLIT_INLIERS
            light = zip(data["pairs"][chosen], data["inliers"][chosen], strict=True)
            listed = data["names"]
        for (i, j), n in light:
            a, b = str(listed[i]), str(listed[j])
            splits = {by_name[a].split, by_name[b].split}
            if "test" in splits and splits & {"train", "val"}:
                a, b = (a, b) if by_name[a].split == "test" else (b, a)
                add(a, b, "light", int(n))
                floor["pairs"] += 1
                floor["pairs_with_15_to_19_inliers"] += int(n < 20)
    test = [s for s in samples if s.split == "test"]
    other = [s for s in samples if s.split in ("train", "val")]
    hashes, others = hash_all([s.path for s in test]), hash_all([s.path for s in other])
    for i, j in near_pairs(hashes, others, LOOSE_HASH):
        distance = int(np.bitwise_count(hashes[i] ^ others[j]))
        add(test[i].name, other[j].name, "hash", distance)

    fields = [f"{r}_{c}" for r in ("strong", "light", "hash") for c in ("value", "photo")]
    # Complete or absent: a shortened list would silently put suspects back in the test.
    partial = args.exclusions.with_name(f"{args.exclusions.name}.{os.getpid()}.partial")
    with partial.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["name", "group", "potholes", *fields])
        for name in sorted(reasons):
            cells = [v for r in ("strong", "light", "hash") for v in reasons[name].get(r, ("", ""))]
            sample = by_name[name]
            writer.writerow([name, sample.group, len(sample.boxes), *cells])
    partial.replace(args.exclusions)

    def tally(chosen: list[str]) -> dict[str, int]:
        return {
            "images": len(chosen),
            "images_with_potholes": sum(bool(by_name[n].boxes) for n in chosen),
            "potholes": sum(len(by_name[n].boxes) for n in chosen),
        }

    result = {
        "matcher": {
            "features": FEATURES, "image_side": SIDE, "neighbours": NEIGHBOURS,
            "candidate_pairs": len(near), "cut": cut,
        },
        "controls": {
            "different_countries": {
                "pairs": len(control), "max": int(control.max()),
                "at_or_above_cut": int((control >= cut).sum()),
            },
            "same_country_at_random": {
                "pairs": len(control_same), "max": int(control_same.max()),
                "at_or_above_cut": int((control_same >= cut).sum()),
            },
        },
        "light_matcher_floor_15": floor,
        "test_before": tally([s.name for s in test]),
        "removed": tally(list(reasons)),
        "removed_by_rule": {
            r: tally([n for n, why in reasons.items() if r in why])
            for r in ("strong", "light", "hash")
        },
        "test_images_by_strong_inliers": {
            f">={c}": len(set(near[inliers >= c, 0].tolist())) for c in (cut, 20, 25)
        },
        "removed_images_linked_to_a_training_photo": len(linked_to_train),
        "share_of_test_images_removed": round(len(reasons) / len(test), 4),
    }  # fmt: skip
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=("pairs", "match", "report"), required=True)
    parser.add_argument("--manifest", type=Path, default=Path("results/split.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--pairs", type=Path, default=Path("data/pairs"), help="embeddings")
    parser.add_argument("--light", type=Path, default=Path("data/pairs"), help="light matcher")
    parser.add_argument("--work", type=Path, default=Path("data/recheck"))
    parser.add_argument("--exclusions", type=Path, default=Path("results/test_exclusions.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/leakage_recheck.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    {"pairs": stage_pairs, "match": stage_match, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
