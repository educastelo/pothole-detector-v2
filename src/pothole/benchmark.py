"""Latency of PyTorch and ONNX Runtime, p50 and p95, on real images."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from pothole.dataset import read_manifest
from pothole.detector import (
    Backend,
    OnnxBackend,
    PotholeDetector,
    TorchBackend,
    letterbox,
    read_image,
)

BLOCKS = 10


def measure(function: Any, inputs: list[Any], warmup: int, repeats: int) -> list[float]:
    for i in range(warmup):
        function(inputs[i % len(inputs)])
    times = []
    for i in range(repeats):
        start = time.perf_counter()
        function(inputs[i % len(inputs)])
        times.append((time.perf_counter() - start) * 1000)
    return times


def percentiles(times: list[float]) -> dict[str, Any]:
    p50, p95 = np.percentile(times, [50, 95])
    return {"p50_ms": round(float(p50), 2), "p95_ms": round(float(p95), 2), "repeats": len(times)}


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--manifest", type=Path, default=Path("results/split.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    provider = "CUDAExecutionProvider" if args.device == "cuda" else "CPUExecutionProvider"
    paths = [s.path for s in read_manifest(args.manifest, args.raw, "val")][:50]
    images = [read_image(p) for p in paths]
    tensors = [letterbox(image)[0][None] for image in images]
    result: dict[str, Any] = {
        "hardware": torch.cuda.get_device_name() if args.device == "cuda" else cpu_name(),
        "threads": args.threads,
        "batch": 1,
        "input": "640x640",
        "warmup": args.warmup,
        # Other jobs may share the machine; without this the numbers cannot be judged.
        "load_average_before": round(os.getloadavg()[0], 1),
        "logical_cpus": os.cpu_count(),
    }
    backends: dict[str, Backend] = {
        "pytorch": TorchBackend(args.torch, args.device),
        "onnxruntime": OnnxBackend(args.onnx, (provider,), args.threads),
    }
    # Short alternating blocks, so that a change in machine load hits every measurement.
    times: dict[str, dict[str, list[float]]] = {
        name: {"network": [], "end_to_end": []} for name in backends
    }
    detectors = {name: PotholeDetector(backend) for name, backend in backends.items()}
    for block in range(BLOCKS):
        # The first block pays for lazy initialisation; later ones only refill the caches.
        warmup = args.warmup if block == 0 else 2
        for name, backend in backends.items():
            each = args.repeats // BLOCKS
            times[name]["network"] += measure(backend, tensors, warmup, each)
            times[name]["end_to_end"] += measure(detectors[name], images, warmup, each)
    for name, stages in times.items():
        result[name] = {stage: percentiles(values) for stage, values in stages.items()}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
