from __future__ import annotations

import numpy as np

from pothole.detector import PotholeDetector, draw, letterbox


def test_letterbox_keeps_aspect_ratio_and_pads() -> None:
    tensor, scale, left, top = letterbox(np.zeros((360, 720, 3), np.uint8))
    assert tensor.shape == (3, 640, 640)
    assert (left, top) == (0, 160)
    assert np.isclose(scale, 640 / 720)
    assert np.isclose(tensor[0, 0, 0], 114 / 255) and tensor[0, 320, 320] == 0


def test_letterbox_converts_bgr_to_rgb() -> None:
    image = np.zeros((640, 640, 3), np.uint8)
    image[..., 0] = 255  # blue in BGR
    tensor, *_ = letterbox(image)
    assert tensor[2].min() == 1 and tensor[0].max() == 0


def test_boxes_are_mapped_back_to_the_source_image(backend) -> None:
    result = PotholeDetector(backend)(np.zeros((360, 720, 3), np.uint8), conf=0.5)
    assert len(result) == 1  # NMS removed the overlap, the threshold removed the weak box
    np.testing.assert_allclose(result.boxes[0], [303.75, 146.25, 416.25, 213.75], atol=0.01)


def test_threshold_and_empty_result(backend) -> None:
    detector = PotholeDetector(backend)
    image = np.zeros((640, 640, 3), np.uint8)
    assert len(detector(image, conf=0.2)) == 2
    empty = detector(image, conf=0.95)
    assert len(empty) == 0 and empty.boxes.shape == (0, 4)


def test_draw_does_not_change_the_input(backend) -> None:
    image = np.zeros((640, 640, 3), np.uint8)
    drawn = draw(image, PotholeDetector(backend)(image))
    assert image.max() == 0 and drawn.max() > 0


def test_score_equal_to_the_threshold_is_kept(backend) -> None:
    exact = float(np.float32(0.9))
    assert len(PotholeDetector(backend)(np.zeros((640, 640, 3), np.uint8), exact)) == 1
