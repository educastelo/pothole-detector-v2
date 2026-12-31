"""Single-class YOLO detector: one pre/post-processing path for every backend.

PyTorch and ONNX Runtime go through exactly the same code before and after the
network. Any difference between them therefore comes from the runtime, not from
a different resize or NMS, which is what makes the comparison in ``results/``
meaningful.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
ImageArray = NDArray[np.uint8]

INPUT_SIZE = 640
_PAD_VALUE = 114  # the grey used by Ultralytics during training
_MAX_CANDIDATES = 3000


@dataclass(frozen=True)
class Detections:
    """Boxes in source-image pixels (x1, y1, x2, y2), sorted by descending score."""

    boxes: FloatArray
    scores: FloatArray

    def __len__(self) -> int:
        return len(self.scores)

    def above(self, threshold: float) -> Detections:
        keep = self.scores >= threshold
        return Detections(self.boxes[keep], self.scores[keep])


class Backend(Protocol):
    """Runs the network on an NCHW float32 batch and returns ``(N, 5, anchors)``."""

    def __call__(self, batch: FloatArray) -> FloatArray: ...


class OnnxBackend:
    """ONNX Runtime session."""

    def __init__(
        self,
        path: str | Path,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        threads: int = 0,
    ) -> None:
        import onnxruntime as ort

        if providers[0] == "CUDAExecutionProvider":
            # CUDA libraries installed by pip are not on the loader's search path.
            ort.preload_dlls()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=list(providers))
        # ORT falls back to CPU silently when CUDA cannot be loaded, which would turn a
        # "GPU" benchmark into a CPU one.
        if self.session.get_providers()[0] != providers[0]:
            raise RuntimeError(f"{providers[0]} is not available in this environment")
        self._input = self.session.get_inputs()[0].name

    def __call__(self, batch: FloatArray) -> FloatArray:
        output: FloatArray = self.session.run(None, {self._input: batch})[0]
        return output


class TorchBackend:
    """Ultralytics checkpoint run as a plain fused PyTorch module."""

    def __init__(self, path: str | Path, device: str = "cpu") -> None:
        import torch

        # Ultralytics rewrites a per-user settings file on import; keep it in the project.
        config = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("data/ultralytics"))))
        config.mkdir(parents=True, exist_ok=True)
        from ultralytics import YOLO

        self._torch = torch
        self.device = torch.device(device)
        module: Any = YOLO(str(path)).model
        self.module = module.fuse().float().eval().to(self.device)

    def __call__(self, batch: FloatArray) -> FloatArray:
        with self._torch.inference_mode():
            output = self.module(self._torch.from_numpy(batch).to(self.device))
        if isinstance(output, (tuple, list)):
            output = output[0]
        # ``.cpu()`` also synchronises CUDA, so callers can time this function directly.
        result: FloatArray = output.cpu().numpy()
        return result


def read_image(path: str | Path) -> ImageArray:
    """Read as BGR; ``cv2.imread`` returns None instead of raising."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read {path}")
    return image  # type: ignore[return-value]


def letterbox(image: ImageArray, size: int = INPUT_SIZE) -> tuple[FloatArray, float, int, int]:
    """Resize keeping aspect ratio and pad to a square.

    Returns the CHW RGB tensor in [0, 1] plus what is needed to undo the mapping:
    scale, left padding and top padding.
    """
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    if (new_width, new_height) != (width, height):
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image
    left, top = (size - new_width) // 2, (size - new_height) // 2
    canvas = np.full((size, size, 3), _PAD_VALUE, dtype=np.uint8)
    canvas[top : top + new_height, left : left + new_width] = resized
    tensor = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return tensor, scale, left, top


def decode(
    prediction: FloatArray,
    shape: tuple[int, int],
    scale: float,
    left: int,
    top: int,
    conf: float,
    iou: float,
    max_det: int,
) -> Detections:
    """Turn one raw ``(5, anchors)`` prediction into detections in image pixels."""
    scores = prediction[4]
    # Same rule as the metrics: a score equal to the threshold counts, compared in float64.
    keep = np.flatnonzero(scores.astype(np.float64) >= conf)
    if len(keep) > _MAX_CANDIDATES:
        keep = keep[np.argsort(-scores[keep], kind="stable")[:_MAX_CANDIDATES]]
    if len(keep) == 0:
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    scores = scores[keep]
    cx, cy, w, h = prediction[:4, keep]
    xywh = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
    chosen = np.asarray(
        cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, iou), dtype=np.int64
    ).reshape(-1)
    chosen = chosen[np.argsort(-scores[chosen], kind="stable")][:max_det]
    boxes = xywh[chosen]
    boxes[:, 2:] += boxes[:, :2]
    boxes = (boxes - np.array([left, top, left, top], dtype=np.float32)) / scale
    height, width = shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return Detections(boxes.astype(np.float32), scores[chosen].astype(np.float32))


class PotholeDetector:
    """Detect potholes in BGR images."""

    def __init__(self, backend: Backend, iou: float = 0.7, max_det: int = 300) -> None:
        self.backend = backend
        self.iou = iou
        self.max_det = max_det

    def __call__(self, image: ImageArray, conf: float = 0.25) -> Detections:
        tensor, scale, left, top = letterbox(image)
        prediction = self.backend(tensor[None])[0]
        shape = (image.shape[0], image.shape[1])
        return decode(prediction, shape, scale, left, top, conf, self.iou, self.max_det)


def draw(image: ImageArray, detections: Detections) -> ImageArray:
    """Return a copy of ``image`` with boxes and scores drawn."""
    canvas = image.copy()
    unit = max(1, round(min(image.shape[:2]) / 360))
    for (x1, y1, x2, y2), score in zip(
        detections.boxes.astype(int).tolist(), detections.scores.tolist(), strict=True
    ):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 90, 255), 2 * unit)
        label = f"{score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit, unit)
        y_text = y1 if y1 - th - 6 >= 0 else y1 + th + 6
        cv2.rectangle(canvas, (x1, y_text - th - 6), (x1 + tw + 4, y_text), (0, 90, 255), -1)
        cv2.putText(
            canvas, label, (x1 + 2, y_text - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit,
            (255, 255, 255), unit, cv2.LINE_AA,
        )  # fmt: skip
    return canvas
