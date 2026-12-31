"""How often does the geometry check confirm a pair that is certainly different?

Photos from two countries never show the same place, so every confirmation between
countries is an error. That gives a false-positive rate without manual labels.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from pothole.dataset import IN_DOMAIN, SPLIT_INLIERS, load_country
from pothole.grouping import inliers, local_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--per-country", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("results/grouping_calibration.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)  # parallelism comes from the pool below
    rng = np.random.default_rng(0)
    features = {}
    for country in IN_DOMAIN:
        samples = load_country(args.raw, country)
        chosen = rng.choice(len(samples), args.per_country, replace=False)
        features[country] = [local_features(samples[i].path) for i in chosen]
    pairs = [
        (a, b)
        for i, first in enumerate(IN_DOMAIN)
        for second in IN_DOMAIN[i + 1 :]
        for a in features[first]
        for b in features[second]
    ]
    with ThreadPoolExecutor(4) as pool:
        counts = np.array(list(pool.map(lambda pair: inliers(*pair), pairs)))
    result = {
        "pairs": len(counts),
        "min_inliers_used": SPLIT_INLIERS,
        "false_confirmations": {str(t): int((counts >= t).sum()) for t in (15, 20, 25, 30, 40)},
        "max_inliers": int(counts.max()),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
