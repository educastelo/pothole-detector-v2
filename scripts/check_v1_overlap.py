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
    # One file per original photo: the others are augmented copies of it.
    originals = {
        p.name.split("_jpg.rf.")[0]: p for p in (args.legacy / "train" / "images").glob("*.jpg")
    }
    old = hash_all(originals.values())
    result: dict[str, int] = {"v1_training_photos": len(old), "hash_distance": HASH_DISTANCE}
    for name in ("test", "ood"):
        samples = read_manifest(Path("results/split.csv"), Path("data/raw"), name)
        new = hash_all([s.path for s in samples])
        result[f"{name}_images"] = len(new)
        result[f"{name}_near_duplicates"] = len(near_pairs(old, new, HASH_DISTANCE))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
