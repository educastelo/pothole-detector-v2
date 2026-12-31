"""Build a leak-checked YOLO dataset from RDD2022.

RDD2022 images come from vehicles driving along a road, so the same pothole can
appear in several photos taken a few metres apart. A random split would put those
twins on both sides. File numbers are shuffled and cannot reveal them, so images
are grouped by content (see ``grouping.py``, plus a perceptual hash) and whole
groups are assigned to a split.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

POTHOLE = "D40"
IN_DOMAIN = ("India", "Japan", "Czech", "United_States")
HELD_OUT = "China_MotorBike"  # never seen in training: measures generalization
HASH_DISTANCE = 6  # of 64 bits
# Low on purpose, because errors are asymmetric: a wrong merge only makes a group larger, a
# missed one leaks a test location into training. ``grouping.py`` uses the same number.
SPLIT_INLIERS = 15
SPLIT_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Sample:
    """One image and its pothole boxes in pixels."""

    name: str
    country: str
    path: Path
    width: int
    height: int
    boxes: tuple[Box, ...]
    group: str = ""
    split: str = ""


def parse_annotation(path: Path) -> tuple[int, int, tuple[Box, ...]]:
    """Image size and valid pothole boxes from a Pascal VOC file."""
    root = ET.parse(path).getroot()
    width = int(float(root.findtext("size/width", "0")))
    height = int(float(root.findtext("size/height", "0")))
    boxes: list[Box] = []
    for item in root.iter("object"):
        if item.findtext("name") != POTHOLE:
            continue
        x1, y1, x2, y2 = (
            float(item.findtext(f"bndbox/{key}") or "nan")
            for key in ("xmin", "ymin", "xmax", "ymax")
        )
        # Checked before clipping: max() and min() would turn a NaN into the image border.
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 - x1 >= 1 and y2 - y1 >= 1:  # also drops inverted boxes
            boxes.append((x1, y1, x2, y2))
    return width, height, tuple(boxes)


def load_country(raw: Path, country: str) -> list[Sample]:
    base = raw / country / "train"
    samples = []
    for xml in sorted((base / "annotations" / "xmls").glob("*.xml")):
        image = base / "images" / f"{xml.stem}.jpg"
        if image.exists():
            width, height, boxes = parse_annotation(xml)
            samples.append(Sample(xml.stem, country, image, width, height, boxes))
    return samples


def perceptual_hash(path: Path, mirror: bool = False) -> int:
    """64-bit DCT hash; robust to re-encoding and small brightness changes."""
    grey = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if grey is None:
        raise ValueError(f"cannot read {path}")
    if mirror:
        grey = cv2.flip(grey, 1)
    small = cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int(np.packbits(bits).view(">u8")[0])


def hash_all(paths: Iterable[Path], workers: int = 4, mirror: bool = False) -> NDArray[np.uint64]:
    with ThreadPoolExecutor(workers) as pool:
        return np.array(
            list(pool.map(lambda p: perceptual_hash(p, mirror), paths)), dtype=np.uint64
        )


def near_pairs(
    a: NDArray[np.uint64], b: NDArray[np.uint64], distance: int
) -> list[tuple[int, int]]:
    """Index pairs whose hashes differ in at most ``distance`` bits."""
    pairs: list[tuple[int, int]] = []
    for start in range(0, len(a), 1024):
        rows, cols = np.nonzero(
            np.bitwise_count(a[start : start + 1024, None] ^ b[None, :]) <= distance
        )
        pairs.extend(zip((rows + start).tolist(), cols.tolist(), strict=True))
    return pairs


def assign_groups(samples: list[Sample], pairs: Iterable[tuple[int, int]]) -> list[Sample]:
    """Connected components of the "shows the same place" relation."""
    parent = list(range(len(samples)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[find(i)] = find(j)
    return [replace(s, group=samples[find(i)].name) for i, s in enumerate(samples)]


def matched_pairs(
    directory: Path, country: str, index: dict[str, int], minimum: int
) -> list[tuple[int, int]]:
    """Pairs from ``grouping.py`` with at least ``minimum`` inliers, as sample indices."""
    with np.load(directory / f"{country}.npz") as data:
        chosen = data["inliers"] >= minimum
        names, pairs = data["names"], data["pairs"][chosen]
    return [(index[str(names[i])], index[str(names[j])]) for i, j in pairs]


def smallest_link(directory: Path) -> int:
    """Lowest inlier count that really joined two photos; shows the cut that was in effect."""
    lowest = []
    for country in (*IN_DOMAIN, HELD_OUT):
        with np.load(directory / f"{country}.npz") as data:
            accepted = data["inliers"][data["inliers"] >= SPLIT_INLIERS]
        if len(accepted):
            lowest.append(int(accepted.min()))
    return min(lowest)


def assign_splits(samples: list[Sample], seed: int) -> list[Sample]:
    """Place whole groups so each country keeps its share of images and potholes.

    Large groups go first, each to the split that is furthest below its target;
    random order would leave no room to balance the big ones at the end.
    """
    rng = np.random.default_rng(seed)
    result: dict[str, str] = {}
    by_group: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        by_group[sample.group].append(sample)
    by_country: dict[str, list[str]] = defaultdict(list)
    for name, members in by_group.items():
        by_country[Counter(m.country for m in members).most_common(1)[0][0]].append(name)
    for country in sorted(by_country):
        names = by_country[country]
        size = {
            n: np.array([len(by_group[n]), sum(len(s.boxes) for s in by_group[n])]) for n in names
        }
        total = np.maximum(sum(size.values()), 1)
        filled = {split: np.zeros(2) for split in SPLIT_SHARES}
        shuffled = [names[i] for i in rng.permutation(len(names))]
        for name in sorted(shuffled, key=lambda n: -int(size[n].sum())):
            split = max(
                SPLIT_SHARES,
                key=lambda s: float(
                    (SPLIT_SHARES[s] - (filled[s] / total)).mean() / SPLIT_SHARES[s]
                ),
            )
            filled[split] += size[name]
            result[name] = split
    return [replace(s, split=result[s.group]) for s in samples]


def yolo_label(sample: Sample) -> str:
    lines = []
    for x1, y1, x2, y2 in sample.boxes:
        cx, cy = (x1 + x2) / 2 / sample.width, (y1 + y2) / 2 / sample.height
        w, h = (x2 - x1) / sample.width, (y2 - y1) / sample.height
        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    return "".join(lines)


def write_yolo(samples: list[Sample], out: Path, seed: int) -> None:
    """Symlink images and write labels.

    Training uses as many pothole-free images as images with potholes: more would
    spend GPU time on easy background. Validation and test keep every image, so
    false alarms are measured at the dataset's natural frequency.
    """
    if out.exists() and any(out.iterdir()) and not (out / "data.yaml").exists():
        raise ValueError(f"{out} is not a folder written by this command; refusing to delete it")
    shutil.rmtree(out, ignore_errors=True)  # links from an older split would mix the sets
    rng = np.random.default_rng(seed)
    empty = [i for i, s in enumerate(samples) if s.split == "train" and not s.boxes]
    positives = sum(1 for s in samples if s.split == "train" and s.boxes)
    kept = set(rng.permutation(empty)[:positives].tolist())
    lists: dict[str, list[str]] = defaultdict(list)
    for i, sample in enumerate(samples):
        if sample.split == "train" and not sample.boxes and i not in kept:
            continue
        image = out / "images" / sample.split / f"{sample.name}.jpg"
        label = out / "labels" / sample.split / f"{sample.name}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        if not image.is_symlink():
            image.symlink_to(os.path.relpath(sample.path.resolve(), image.parent.resolve()))
        label.write_text(yolo_label(sample))
        lists[sample.split].append(sample.name)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "nc: 1\nnames: [pothole]\n"
    )


FIELDS = ("name", "country", "split", "group", "width", "height", "boxes")


def write_manifest(samples: list[Sample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        for s in samples:
            boxes = ";".join(" ".join(f"{v:g}" for v in box) for box in s.boxes)
            writer.writerow([s.name, s.country, s.split, s.group, s.width, s.height, boxes])


def read_manifest(path: Path, raw: Path, split: str | None = None) -> list[Sample]:
    samples = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if split is not None and row["split"] != split:
                continue
            boxes = tuple(
                (float(a), float(b), float(c), float(d))
                for a, b, c, d in (box.split() for box in row["boxes"].split(";") if box)
            )
            image = raw / row["country"] / "train" / "images" / f"{row['name']}.jpg"
            samples.append(
                Sample(row["name"], row["country"], image, int(row["width"]), int(row["height"]),
                       boxes, row["group"], row["split"])
            )  # fmt: skip
    return samples


def audit(samples: list[Sample], hashes: NDArray[np.uint64]) -> dict[str, object]:
    """Counts per split plus near-duplicate pairs that cross a split boundary."""
    split = np.array([s.split for s in samples])
    crossing: dict[str, dict[str, int]] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test"), ("train", "ood")):
        left, right = hashes[split == a], hashes[split == b]
        crossing[f"{a}-{b}"] = {
            f"hamming<={d}": len(near_pairs(left, right, d)) for d in (0, 4, HASH_DISTANCE, 8)
        }
    table: dict[str, dict[str, dict[str, int]]] = {}
    for s in samples:
        row = table.setdefault(s.split, {}).setdefault(
            s.country, {"images": 0, "images_with_potholes": 0, "potholes": 0}
        )
        row["images"] += 1
        row["images_with_potholes"] += bool(s.boxes)
        row["potholes"] += len(s.boxes)
    groups = Counter(s.group for s in samples)
    return {
        "split_inliers": SPLIT_INLIERS,
        "hash_distance": HASH_DISTANCE,
        "groups": len(groups),
        "largest_group": max(groups.values()),
        "groups_per_split": {
            name: len({s.group for s in samples if s.split == name}) for name in sorted(set(split))
        },
        "splits": table,
        "near_duplicate_pairs_across_splits": crossing,
    }


def leakage(splits: NDArray[np.str_], pairs: list[tuple[int, int]]) -> dict[str, float]:
    """Share of evaluation images with a same-place photo in the training split."""
    leaked = set()
    for i, j in pairs:
        if splits[i] == "train":
            leaked.add(j)
        if splits[j] == "train":
            leaked.add(i)
    return {
        name: round(len([i for i in leaked if splits[i] == name]) / int((splits == name).sum()), 4)
        for name in ("val", "test")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--pairs", type=Path, default=Path("data/pairs"))
    parser.add_argument("--out", type=Path, default=Path("data/yolo"))
    parser.add_argument("--manifest", type=Path, default=Path("results/split.csv"))
    parser.add_argument("--report", type=Path, default=Path("results/dataset.json"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--from-manifest",
        action="store_true",
        help="rebuild the YOLO folder from the published split, without grouping again",
    )
    args = parser.parse_args()

    if args.from_manifest:
        # The manifest keeps the original order, so the same negatives are drawn again.
        write_yolo(read_manifest(args.manifest, args.raw), args.out, args.seed)
        return

    samples = [s for c in (*IN_DOMAIN, HELD_OUT) for s in load_country(args.raw, c)]
    hashes = hash_all([s.path for s in samples])
    index = {s.name: i for i, s in enumerate(samples)}
    confirmed: list[tuple[int, int]] = []
    for country in (*IN_DOMAIN, HELD_OUT):
        confirmed += matched_pairs(args.pairs, country, index, SPLIT_INLIERS)
    pairs = confirmed + near_pairs(hashes, hashes, HASH_DISTANCE)
    samples = assign_groups(samples, pairs)
    held_out = {s.group for s in samples if s.country == HELD_OUT}
    inside = assign_splits([s for s in samples if s.group not in held_out], args.seed)
    placed = {s.name: s.split for s in inside}
    # An in-domain image that looks like a held-out one can serve neither side.
    samples = [
        replace(s, split="ood" if s.country == HELD_OUT else placed.get(s.name, "excluded"))
        for s in samples
    ]
    write_manifest(samples, args.manifest)
    write_yolo(samples, args.out, args.seed)
    report = audit(samples, hashes)
    report["smallest_linked_inliers"] = smallest_link(args.pairs)
    splits = np.array([s.split for s in samples])
    # The usual image-level random split, for comparison: same sizes, shuffled labels.
    inside_index = np.flatnonzero(np.isin(splits, list(SPLIT_SHARES)))
    shuffled = splits.copy()
    shuffled[inside_index] = np.random.default_rng(args.seed).permutation(splits[inside_index])
    # The links found by the matcher that built the split: 0 here is by construction. The
    # independent measurement is scripts/recheck_leakage.py.
    report["images_linked_to_train_by_the_splitting_matcher"] = {
        "this_split": leakage(splits, pairs),
        "random_split_for_comparison": leakage(shuffled, pairs),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
