"""Gradio demo for Hugging Face Spaces (CPU, ONNX Runtime)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gradio as gr

from pothole.detector import OnnxBackend, PotholeDetector, draw

HERE = Path(__file__).parent
THRESHOLD = json.loads((HERE / "config.json").read_text())["threshold"]
detector = PotholeDetector(OnnxBackend(HERE / "pothole-v2.onnx", threads=2))


def detect(image: Any, threshold: float) -> tuple[Any, str]:
    if image is None:
        raise gr.Error("Choose an image first.")
    # Gradio works in RGB, the detector in BGR.
    bgr = image[:, :, ::-1].copy()
    found = detector(bgr, threshold)
    return draw(bgr, found)[:, :, ::-1], f"{len(found)} detection(s)"


demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="numpy", label="Road photo"),
        gr.Slider(0.05, 0.95, value=THRESHOLD, step=0.01, label="Minimum score"),
    ],
    outputs=[gr.Image(label="Result"), gr.Textbox(label="Summary")],
    title="Pothole Detector v2",
    description="Trained on RDD2022. It misses potholes and raises false alarms; "
    "do not use it for safety decisions.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
