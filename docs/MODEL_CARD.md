# Model card: pothole-v2

| | |
|---|---|
| Task | Detect potholes (one class) in road photos and video frames |
| Architecture | YOLO11s, 9.4 M parameters, 21.4 GFLOPs, used at 640 x 640 |
| Files | `pothole-v2.pt` (PyTorch), `pothole-v2.onnx` (float32, opset 17, no NMS inside), `SHA256SUMS` |
| Starting point | YOLO11s COCO weights from Ultralytics |
| Licence | AGPL-3.0 |
| Date | 2026-12-31 |

## Intended use

Studying and demonstrating pothole detection on paved-road photos, or suggesting photos for a
person to review. Not for driving assistance, safety decisions, or ranking which roads to repair:
it misses about six in ten potholes, and its error rate differs a lot between countries.

## Data

RDD2022, class D40, from India, Japan, Czechia and the United States. Training used 4,510 images:
all 2,255 with potholes and the same number without. Validation has 4,364 images, at their
natural frequency of potholes. Photos recognised as the same place were kept on one side of the
split. A later, stronger check still found repeated places, so 1,564 suspect images were removed
from the test, leaving 2,199. This reduces the repetition, it does not eliminate it: an
independent search still found at least 41 test photos (11 with potholes) of places that are also in
training or validation. China
(motorbike) was held out completely. Sources and licences: [SOURCES.md](SOURCES.md).

## Training

100 epochs, batch 16, seed 0, cosine learning rate, Ultralytics default augmentation, one GPU.
The checkpoint with the best validation score was kept.

## Results

Threshold 0.308, chosen on validation by F1. 95% bootstrap intervals over groups of linked photos.

| Set | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| Test (2,199 images, 612 potholes) | 0.421 [0.372, 0.490] | 0.178 [0.154, 0.224] | 0.535 [0.471, 0.586] | 0.412 [0.361, 0.510] |
| Test without the 41 photos found later (2,158 images, 593 potholes) | 0.411 [0.357, 0.477] | 0.174 [0.149, 0.219] | 0.524 [0.454, 0.573] | 0.398 [0.350, 0.487] |
| First evaluation (3,763 images, 937 potholes) | 0.404 [0.366, 0.466] | 0.171 [0.153, 0.212] | 0.521 [0.452, 0.571] | 0.394 [0.354, 0.480] |
| China, held out (1,977 images, 235 potholes in 5 groups) | 0.035 [0.003, 0.168] | 0.009 [0.001, 0.054] | 0.137 [0.000, 0.349] | 0.115 [0.000, 0.306] |

The rows differ in their mix of countries, so they are not directly comparable. We saw no inflation
from repeated places in the total; in India the evidence is inconclusive.

The test was scored again after a review; nothing was chosen with it and the model was not
retrained. One group of photos holds 27% of the test potholes.

All numbers come from `results/metrics.json`; errors by size, light and country are in
`results/errors.json`.

## Known problems

- Fails in the held-out country and on close-up photos, where v1 is better.
- Very weak in Czechia: recall 0.21 on 14 potholes.
- Confuses cracks and manhole covers with potholes in some of the examples examined.
- One training seed; the variation between runs was not measured.

## Privacy

RDD2022 photos show public roads and may include people and vehicles. The model has a single class
and does not identify either.
