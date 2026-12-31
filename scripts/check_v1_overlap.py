"""Did v1 train on any image of the new test sets? Perceptual-hash comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pothole.dataset import HASH_DISTANCE, hash_all, near_pairs, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/v1_overlap.json"))
    args = parser.parse_args()
    # Every augmented file, and mirrored test images: the hash does not survive a flip.
    old = hash_all(sorted((args.legacy / "train" / "images").glob("*.jpg")))
    result: dict[str, int] = {"v1_training_files": len(old), "hash_distance": HASH_DISTANCE}
    for name in ("test", "ood"):
        paths = [s.path for s in read_manifest(Path("results/split.csv"), Path("data/raw"), name)]
        result[f"{name}_images"] = len(paths)
        for key, mirror in (("near_duplicates", False), ("mirrored_near_duplicates", True)):
            result[f"{name}_{key}"] = len(
                near_pairs(old, hash_all(paths, mirror=mirror), HASH_DISTANCE)
            )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
