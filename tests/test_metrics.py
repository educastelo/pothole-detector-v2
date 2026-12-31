from __future__ import annotations

import numpy as np
import pytest

from pothole.metrics import Evaluation, bootstrap, interval, iou_matrix, match, summarize

A = [0, 0, 10, 10]
B = [20, 20, 30, 30]
NONE = np.zeros((0, 4))


def build(predictions, truths, groups=None) -> Evaluation:
    pairs = [(np.array(b, float).reshape(-1, 4), np.array(s, float)) for b, s in predictions]
    boxes = [np.array(t, float).reshape(-1, 4) for t in truths]
    return Evaluation.build(pairs, boxes, groups or [str(i) for i in range(len(truths))])


def test_iou() -> None:
    assert iou_matrix([A], [[5, 0, 15, 10], B])[0] == pytest.approx([1 / 3, 0])


def test_one_truth_is_matched_only_once() -> None:
    assert match(np.array([A, A]), np.array([A]))[0].tolist() == [0, -1]


def test_match_handles_missing_boxes() -> None:
    assert match(NONE, np.array([A])).shape == (10, 0)
    assert match(np.array([A]), NONE)[0].tolist() == [-1]


def test_perfect_detector_scores_one() -> None:
    evaluation = build([([A], [0.9]), ([B], [0.8])], [[A], [B]])
    assert evaluation.average_precision() == pytest.approx(np.ones(10))


def test_ap_with_a_confident_false_positive() -> None:
    # Order: wrong (0.9), right (0.8). Precision is 0.5 at every reached recall.
    evaluation = build([([B, A], [0.9, 0.8])], [[A]])
    assert evaluation.average_precision()[0] == pytest.approx(0.5)


def test_ap_when_half_the_potholes_are_missed() -> None:
    evaluation = build([([A], [0.9])], [[A, B]])
    assert evaluation.average_precision()[0] == pytest.approx(51 / 101)


def test_operating_point_counts_false_alarms_only_on_empty_images() -> None:
    evaluation = build([([A], [0.9]), ([A], [0.9]), ([], []), ([A], [0.1])], [[A], [], [], []])
    point = evaluation.operating_point(0.5)
    assert point["precision"] == pytest.approx(0.5)
    assert point["recall"] == 1
    assert point["false_alarm_rate"] == pytest.approx(1 / 3)


def test_best_threshold_excludes_the_false_positive() -> None:
    evaluation = build([([A, B], [0.9, 0.2])], [[A]])
    assert evaluation.best_f1_threshold() == pytest.approx(0.9)


def test_weights_equal_physically_repeating_images() -> None:
    rng = np.random.default_rng(1)
    predictions, truths = [], []
    for _ in range(6):
        truth = rng.uniform(0, 50, (2, 2))
        truth = np.hstack([truth, truth + 20])
        predictions.append((truth + rng.normal(0, 3, truth.shape), rng.random(2)))
        truths.append(truth)
    weights = np.array([2, 0, 1, 3, 0, 1])
    repeated = [i for i, w in enumerate(weights) for _ in range(w)]
    expected = build([predictions[i] for i in repeated], [truths[i] for i in repeated])
    actual = build(predictions, truths)
    np.testing.assert_allclose(
        summarize(actual, 0.5, weights.astype(float)), summarize(expected, 0.5)
    )


def test_bootstrap_resamples_whole_groups_and_is_reproducible() -> None:
    evaluation = build([([A], [0.9])] * 4, [[A]] * 4, ["g", "g", "h", "h"])
    weights = evaluation.bootstrap_weights(50, seed=0)
    assert (weights[:, 0] == weights[:, 1]).all() and (weights[:, 2] == weights[:, 3]).all()
    first = bootstrap(evaluation, lambda e, w: summarize(e, 0.5, w), 20, seed=3)
    second = bootstrap(evaluation, lambda e, w: summarize(e, 0.5, w), 20, seed=3)
    np.testing.assert_array_equal(first, second)
    assert interval(first[:, 0]) == [1.0, 1.0]


def test_threshold_ignores_points_inside_a_tie() -> None:
    box, far = [0, 0, 10, 10], [50, 50, 60, 60]
    predictions = [(np.array([box, far, far], float), np.array([0.8, 0.8, 0.3]))]
    evaluation = Evaluation.build(predictions, [np.array([box], float)], ["a"])
    threshold = evaluation.best_f1_threshold()
    assert evaluation.operating_point(threshold)["f1"] == pytest.approx(2 / 3)


def test_threshold_without_detections_is_an_explicit_error() -> None:
    empty = (np.zeros((0, 4)), np.zeros(0))
    evaluation = Evaluation.build([empty], [np.array([[0, 0, 1, 1]], float)], ["a"])
    with pytest.raises(ValueError, match="no detections"):
        evaluation.best_f1_threshold()
