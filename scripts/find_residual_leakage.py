"""Repeated places left in the reviewed test, found by a review after its result was frozen.

The recheck compared each test photo with its closest training and validation photos. This
follows another path: test photo -> removed photo of the same group -> the training or
validation photos that one matched. Pairs already examined are skipped.

The photos found are NOT removed from the main test. They only feed one extra row that shows
how much they matter, because correcting a test over and over also biases it.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from recheck_leakage import count_inliers, extract_all

from pothole.dataset import IN_DOMAIN, read_manifest

CUT = 20  # the reviewer's; no control pair of the review reached 16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("data/recheck"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    manifest = read_manifest(args.results / "split.csv", Path("data/raw"))
    samples = [s for s in manifest if s.country in IN_DOMAIN]
    with (args.results / "test_exclusions.csv").open(newline="") as handle:
        removed = {r["name"] for r in csv.DictReader(handle)}
    near = np.load(args.work / "pairs.npz")["near"]
    inliers = np.load(args.work / "inliers.npz")["near"]
    examined = set(map(tuple, near.tolist()))
    matched: dict[str, set[int]] = defaultdict(set)
    for (i, j), n in zip(near.tolist(), inliers, strict=True):
        if n >= CUT:
            matched[samples[i].group].add(j)
    clean = [i for i, s in enumerate(samples) if s.split == "test" and s.name not in removed]
    pairs = np.array(
        [(i, j) for i in clean for j in sorted(matched[samples[i].group]) if (i, j) not in examined]
    )
    extract_all(samples, np.unique(pairs), args.work, args.workers)
    counts = count_inliers(pairs, args.work, args.workers)
    best: dict[int, tuple[int, int]] = {}
    for (i, j), n in zip(pairs.tolist(), counts.tolist(), strict=True):
        if n >= CUT and n > best.get(i, (0, 0))[0]:
            best[i] = (n, j)
    with (args.results / "test_residual_matches.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["name", "group", "potholes", "inliers", "photo", "photo_split"])
        for i, (n, j) in sorted(best.items(), key=lambda item: samples[item[0]].name):
            s = samples[i]
            writer.writerow([s.name, s.group, len(s.boxes), n, samples[j].name, samples[j].split])
    report = {
        "pairs_examined": len(pairs),
        "cut": CUT,
        "images": len(best),
        "images_with_potholes": sum(bool(samples[i].boxes) for i in best),
        "potholes": sum(len(samples[i].boxes) for i in best),
        "share_of_reviewed_test": round(len(best) / len(clean), 4),
        "max_inliers": int(counts.max()),
    }
    (args.results / "residual_leakage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
