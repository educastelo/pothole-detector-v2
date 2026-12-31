"""Effect of the matcher floor (20 matches instead of 15) that round one of review found."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pothole.dataset import IN_DOMAIN, SPLIT_INLIERS, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=Path("data/pairs"))
    parser.add_argument("--after", type=Path, default=Path("data/pairs15"))
    parser.add_argument("--out", type=Path, default=Path("results/floor_effect.json"))
    args = parser.parse_args()
    samples = {s.name: s for s in read_manifest(Path("results/split.csv"), Path("data/raw"))}
    result: dict[str, int] = {
        "candidate_pairs": 0, "changed_counts_above_floor": 0, "pairs_recovered": 0,
    }  # fmt: skip
    crossing: dict[str, int] = {}
    test_images: dict[str, set[str]] = {}
    for country in IN_DOMAIN:
        with (
            np.load(args.before / f"{country}.npz") as old,
            np.load(args.after / f"{country}.npz") as new,
        ):
            if not np.array_equal(old["pairs"], new["pairs"]):
                raise ValueError(f"{country}: the candidate lists differ")
            before, after = old["inliers"], new["inliers"]
            names, pairs = new["names"], new["pairs"]
        result["candidate_pairs"] += len(pairs)
        # Wherever the old run did count, the new one must agree.
        result["changed_counts_above_floor"] += int(((before > 0) & (before != after)).sum())
        recovered = (before < SPLIT_INLIERS) & (after >= SPLIT_INLIERS)
        result["pairs_recovered"] += int(recovered.sum())
        for i, j in pairs[recovered]:
            a, b = samples[str(names[i])], samples[str(names[j])]
            key = "-".join(sorted({a.split, b.split})) if a.split != b.split else "same split"
            crossing[key] = crossing.get(key, 0) + 1
            for s in (a, b):
                if s.split == "test" and key != "same split":
                    test_images.setdefault(key, set()).add(s.name)
    report = {
        **result,
        "recovered_by_split": dict(sorted(crossing.items())),
        "test_images_affected": {k: len(v) for k, v in sorted(test_images.items())},
        "test_potholes_affected": {
            k: sum(len(samples[n].boxes) for n in v) for k, v in sorted(test_images.items())
        },
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
