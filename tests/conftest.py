from __future__ import annotations

import numpy as np
import pytest


class FakeBackend:
    """Reports one confident box in the middle of the 640x640 input."""

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        output = np.zeros((len(batch), 5, 8), np.float32)
        output[:, :, 0] = [320, 320, 100, 60, 0.9]
        output[:, :, 1] = [322, 320, 100, 60, 0.8]  # duplicate that NMS must drop
        output[:, :, 2] = [100, 320, 40, 40, 0.3]
        return output


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()
