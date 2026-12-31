"""Run detectors on a dataset and report metrics with confidence intervals.

``predict`` stores raw low-threshold detections (needs the network); ``report``
turns them into numbers (CPU, seconds). Keeping them apart means that a change in
the statistics never requires touching the models again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pothole.dataset import Sample, read_manifest
from pothole.detector import (
    Backend,
    Detections,
    FloatArray,
    ImageArray,
    OnnxBackend,
    PotholeDetector,
    TorchBackend,
    decode,
    letterbox,
    read_image,
)
from pothole.metrics import SUMMARY_NAMES, Evaluation, bootstrap, interval, summarize

# AP integrates over the whole precision-recall curve, so almost everything is kept.
EVAL_CONFIDENCE = 0.001
BOOTSTRAP_SAMPLES = 1000


def load_legacy(root: Path) -> list[Sample]:
    """The 16 images v1 was validated on, grouped by the photo they were made from."""
    samples = []
    for path in sorted((root / "test" / "images").glob("*.jpg")):
        height, width = read_image(path).shape[:2]
        rows = np.loadtxt(root / "test" / "labels" / f"{path.stem}.txt", ndmin=2).reshape(-1, 5)
        cx, cy, w, h = rows[:, 1:].T * np.array([[width], [height], [width], [height]])
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        samples.append(
            Sample(path.stem, "legacy", path, width, height,
                   tuple((float(a), float(b), float(c), float(d)) for a, b, c, d in boxes),
                   path.name.split("_jpg.rf.")[0], "legacy")
        )  # fmt: skip
    return samples


def load_samples(name: str, manifest: Path, raw: Path, legacy: Path | None) -> list[Sample]:
    if name == "legacy":
        if legacy is None:
            raise ValueError("--legacy is required for the v1 images")
        return load_legacy(legacy)
    return read_manifest(manifest, raw, name)


def make_backend(path: Path, device: str) -> Backend:
    if path.suffix == ".onnx":
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        return OnnxBackend(path, (provider,), threads=4)
    return TorchBackend(path, device)


def predict(
    backend: Backend,
    samples: Sequence[Sample],
    out: Path,
    source: str,
    batch: int = 16,
    workers: int = 4,
) -> None:
    """Store raw detections. ``source`` says which runtime and device produced them."""
    settings = PotholeDetector(backend)
    collected: list[Detections] = []

    def load(sample: Sample) -> tuple[ImageArray, tuple[FloatArray, float, int, int]]:
        image = read_image(sample.path)
        return image, letterbox(image)

    def finish(raw: FloatArray, item: tuple[Any, tuple[Any, float, int, int]]) -> Detections:
        image, (_, scale, left, top) = item
        shape = (image.shape[0], image.shape[1])
        return decode(raw, shape, scale, left, top, EVAL_CONFIDENCE, settings.iou, settings.max_det)

    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(samples), batch):
            loaded = list(pool.map(load, samples[start : start + batch]))
            output = backend(np.stack([tensor for _, (tensor, *_) in loaded]))
            collected += pool.map(finish, output, loaded)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        source=np.array(source),
        names=np.array([s.name for s in samples]),
        counts=np.array([len(d) for d in collected]),
        boxes=np.concatenate([d.boxes for d in collected]),
        scores=np.concatenate([d.scores for d in collected]),
    )


def describe_source(backend: Backend, path: Path) -> str:
    """What actually ran, asked to the runtime instead of repeated from the command line."""
    if isinstance(backend, OnnxBackend):
        runtime = f"onnxruntime {backend.session.get_providers()[0]}"
    elif isinstance(backend, TorchBackend):
        runtime = f"pytorch {next(backend.module.parameters()).device.type}"
    else:
        runtime = type(backend).__name__
    return f"{runtime}, {path.name} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}"


def read_source(path: Path) -> str:
    with np.load(path) as data:
        return str(data["source"])


def load_predictions(
    path: Path, samples: Sequence[Sample]
) -> list[tuple[NDArray[np.float32], NDArray[np.float32]]]:
    with np.load(path) as data:
        if data["names"].tolist() != [s.name for s in samples]:
            raise ValueError(f"{path} was produced from a different image list")
        cuts = np.cumsum(data["counts"])[:-1]
        return list(zip(np.split(data["boxes"], cuts), np.split(data["scores"], cuts), strict=True))


def evaluate(path: Path, samples: Sequence[Sample]) -> Evaluation:
    truths = [np.array(s.boxes, dtype=float).reshape(-1, 4) for s in samples]
    return Evaluation.build(load_predictions(path, samples), truths, [s.group for s in samples])


def describe(
    evaluation: Evaluation, threshold: float, samples: int = BOOTSTRAP_SAMPLES
) -> tuple[dict[str, Any], NDArray[np.float64]]:
    """Point estimates with 95% intervals, plus the resamples for paired comparisons."""
    point = summarize(evaluation, threshold)
    draws = bootstrap(evaluation, lambda e, w: summarize(e, threshold, w), samples)
    metrics = {
        name: {"value": _clean(point[i]), "ci95": [_clean(v) for v in interval(draws[:, i])]}
        if np.isfinite(point[i])
        else None
        for i, name in enumerate(SUMMARY_NAMES)
    }
    return {
        "images": len(evaluation.truths),
        "potholes": int(evaluation.truths.sum()),
        "independent_groups": int(evaluation.group.max()) + 1,
        "groups_with_potholes": len(np.unique(evaluation.group[evaluation.truths > 0])),
        "threshold": threshold,
        **metrics,
    }, draws


def _clean(value: float) -> float:
    return round(float(value), 4)


def compare(new: NDArray[np.float64], old: NDArray[np.float64]) -> dict[str, list[float]]:
    """95% interval of ``new - old``; both saw the same resamples, so it is paired."""
    return {
        name: [_clean(v) for v in interval(new[:, i] - old[:, i])]
        for i, name in enumerate(SUMMARY_NAMES)
        if np.isfinite(new[:, i] - old[:, i]).any()
    }


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=Path("results/split.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--legacy", type=Path, help="folder of the v1 dataset (not public)")
    parser.add_argument("--predictions", type=Path, default=Path("data/predictions"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("predict")
    run.add_argument("--name", required=True, help="label of the model, e.g. v1")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--sets", nargs="+", required=True)
    report = commands.add_parser("report")
    report.add_argument("--sets", nargs="+", default=["test", "ood", "legacy"])
    report.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    for sub in (run, report):
        add_data_arguments(sub)
    args = parser.parse_args()

    def samples_of(name: str) -> list[Sample]:
        return load_samples(name, args.manifest, args.raw, args.legacy)

    def file_of(model: str, name: str) -> Path:
        return Path(args.predictions / f"{model}__{name}.npz")

    if args.command == "predict":
        backend = make_backend(args.model, args.device)
        source = describe_source(backend, args.model)
        for name in args.sets:
            predict(backend, samples_of(name), file_of(args.name, name), source)
        return

    result: dict[str, Any] = {"bootstrap_samples": BOOTSTRAP_SAMPLES, "thresholds": {}}
    validation = samples_of("val")
    thresholds = {
        m: evaluate(file_of(m, "val"), validation).best_f1_threshold() for m in ("v1", "v2")
    }
    result["thresholds"] = {**thresholds, "chosen_on": "val, best F1 at IoU 0.5"}
    for name in args.sets:
        samples = samples_of(name)
        subsets = {name: samples}
        if name == "test":
            subsets |= {
                f"test/{c}": [s for s in samples if s.country == c]
                for c in sorted({s.country for s in samples})
            }
        whole = {m: load_predictions(file_of(m, name), samples) for m in ("v1", "v2")}
        for label, subset in subsets.items():
            chosen = {s.name for s in subset}
            rows, draws = {}, {}
            for model, threshold in thresholds.items():
                kept = [p for p, s in zip(whole[model], samples, strict=True) if s.name in chosen]
                evaluation = Evaluation.build(
                    kept,
                    [np.array(s.boxes, dtype=float).reshape(-1, 4) for s in subset],
                    [s.group for s in subset],
                )
                rows[model], draws[model] = describe(evaluation, threshold)
            shares = [
                (x2 - x1) * (y2 - y1) / (s.width * s.height)
                for s in subset
                for x1, y1, x2, y2 in s.boxes
            ]
            result[label] = {
                "sources": {m: read_source(file_of(m, name)) for m in thresholds},
                **rows,
                "v2_minus_v1_ci95": compare(draws["v2"], draws["v1"]),
                "median_pothole_share_of_image": round(float(np.median(shares)), 4)
                if shares
                else None,
            }
        exported = file_of("v2_onnx", name)
        if name == "test" and exported.exists():
            # Same threshold for both runtimes: the question is what the export changed.
            row, draw = describe(evaluate(exported, samples), thresholds["v2"])
            _, reference = describe(evaluate(file_of("v2", name), samples), thresholds["v2"])
            result["onnx_vs_pytorch_on_test"] = {
                "sources": {m: read_source(file_of(m, name)) for m in ("v2", "v2_onnx")},
                "onnx": row,
                "onnx_minus_pytorch_ci95": compare(draw, reference),
            }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
