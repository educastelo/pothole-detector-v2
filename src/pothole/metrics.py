"""Detection metrics with cluster-bootstrap confidence intervals.

Ultralytics reports a single mAP number. An interval needs AP recomputed on
thousands of resampled test sets, so matching (done once per image) is separated
from the precision-recall accumulation (cheap, repeated per resample).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
_RECALL_GRID = np.linspace(0, 1, 101)
Array = NDArray[np.float64]


def iou_matrix(a: NDArray[np.floating], b: NDArray[np.floating]) -> Array:
    """Pairwise IoU between two sets of xyxy boxes."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None] - inter
    return np.asarray(np.divide(inter, union, out=np.zeros_like(inter), where=union > 0))


def match(
    boxes: NDArray[np.floating], truth: NDArray[np.floating], thresholds: Array = IOU_THRESHOLDS
) -> NDArray[np.int64]:
    """Greedy COCO-style matching.

    ``boxes`` must be sorted by descending score. Returns, for each threshold and
    detection, the index of the matched ground-truth box or -1.
    """
    result = np.full((len(thresholds), len(boxes)), -1, dtype=np.int64)
    if len(boxes) == 0 or len(truth) == 0:
        return result
    ious = iou_matrix(boxes, truth)
    for t, threshold in enumerate(thresholds):
        free = np.ones(len(truth), dtype=bool)
        for d in np.flatnonzero(ious.max(axis=1) >= threshold):
            candidates = np.where(free, ious[d], -1.0)
            best = int(candidates.argmax())
            if candidates[best] >= threshold:
                result[t, d] = best
                free[best] = False
    return result


@dataclass(frozen=True)
class Evaluation:
    """Matched detections of a whole dataset, globally sorted by descending score."""

    scores: Array  # (D,)
    hits: NDArray[np.bool_]  # (T, D)
    image: NDArray[np.int64]  # (D,) image index of each detection
    truths: NDArray[np.int64]  # (I,) number of ground-truth boxes per image
    group: NDArray[np.int64]  # (I,) resampling unit of each image

    @classmethod
    def build(
        cls,
        predictions: Sequence[tuple[NDArray[np.floating], NDArray[np.floating]]],
        truths: Sequence[NDArray[np.floating]],
        groups: Sequence[str],
    ) -> Evaluation:
        """``predictions`` holds one ``(boxes, scores)`` pair per image."""
        hits = [match(b, t) >= 0 for (b, _), t in zip(predictions, truths, strict=True)]
        scores = np.concatenate([np.asarray(s, float) for _, s in predictions])
        image = np.repeat(np.arange(len(predictions)), [len(s) for _, s in predictions])
        order = np.argsort(-scores, kind="stable")
        return cls(
            scores=scores[order],
            hits=np.concatenate(hits, axis=1)[:, order],
            image=image[order],
            truths=np.array([len(t) for t in truths], dtype=np.int64),
            group=np.unique(np.asarray(groups), return_inverse=True)[1],
        )

    def average_precision(self, weights: Array | None = None) -> Array:
        """AP per IoU threshold (101-point interpolation).

        Detections with exactly the same score keep the order of the image list, as in the
        COCO tools. In the published test both extreme orders give the same mAP50.

        ``weights`` says how many times each image occurs in a bootstrap resample.
        """
        if weights is None:
            weights = np.ones(len(self.truths))
        total = float(weights @ self.truths)
        if total == 0:
            return np.full(len(self.hits), np.nan)
        w = weights[self.image]
        seen = np.cumsum(w)
        out = np.zeros(len(self.hits))
        for t, hit in enumerate(self.hits):
            tp = np.cumsum(w * hit)
            precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            position = np.searchsorted(tp / total, _RECALL_GRID, side="left")
            reached = position < len(envelope)
            out[t] = envelope[position[reached]].sum() / len(_RECALL_GRID)
        return out

    def operating_point(self, threshold: float, weights: Array | None = None) -> dict[str, float]:
        """Precision, recall and F1 at IoU 0.5, plus false alarms on empty images."""
        if weights is None:
            weights = np.ones(len(self.truths))
        kept = self.scores >= threshold
        w = weights[self.image] * kept
        tp = float(w @ self.hits[0])
        found, total = float(w.sum()), float(weights @ self.truths)
        empty = self.truths == 0
        flagged = np.zeros(len(self.truths), dtype=bool)
        flagged[self.image[kept]] = True
        n_empty = float(weights @ empty)
        return {
            "precision": tp / found if found else float("nan"),
            "recall": tp / total if total else float("nan"),
            "f1": 2 * tp / (found + total) if found + total else float("nan"),
            "false_alarm_rate": float(weights @ (empty & flagged)) / n_empty
            if n_empty
            else float("nan"),
        }

    def best_f1_threshold(self) -> float:
        """Score threshold with the highest F1 at IoU 0.5. Use on validation data only."""
        if len(self.scores) == 0:
            raise ValueError("no detections to choose a threshold from")
        tp = np.cumsum(self.hits[0])
        f1 = 2 * tp / (np.arange(1, len(tp) + 1) + self.truths.sum())
        # A threshold keeps every detection with that score, so only the last one of a tie
        # describes a point that can really be reached.
        reachable = np.append(self.scores[1:] != self.scores[:-1], True)
        return float(self.scores[int(np.where(reachable, f1, -1.0).argmax())])

    def bootstrap_weights(self, samples: int, seed: int) -> Array:
        """Image weights for each resample, drawing whole groups with replacement.

        Images from one group (consecutive frames, near-duplicates) are not
        independent; resampling single images would give intervals that are too narrow.
        """
        rng = np.random.default_rng(seed)
        n = int(self.group.max()) + 1
        counts = rng.multinomial(n, np.full(n, 1 / n), size=samples)
        return np.asarray(counts[:, self.group], dtype=float)


def summarize(evaluation: Evaluation, threshold: float, weights: Array | None = None) -> Array:
    """[mAP50, mAP50-95, precision, recall, f1, false_alarm_rate] as a vector."""
    ap = evaluation.average_precision(weights)
    point = evaluation.operating_point(threshold, weights)
    return np.array([ap[0], ap.mean(), *point.values()])


SUMMARY_NAMES = ("map50", "map50_95", "precision", "recall", "f1", "false_alarm_rate")


def interval(values: Array, level: float = 0.95) -> list[float]:
    """Percentile interval, ignoring resamples where the metric is undefined."""
    tail = (1 - level) / 2
    return [float(q) for q in np.nanquantile(values, [tail, 1 - tail])]


def bootstrap(
    evaluation: Evaluation,
    statistic: Callable[[Evaluation, Array], Array],
    samples: int = 1000,
    seed: int = 0,
) -> Array:
    """``statistic`` evaluated on every resample, shape ``(samples, k)``."""
    return np.stack([statistic(evaluation, w) for w in evaluation.bootstrap_weights(samples, seed)])
