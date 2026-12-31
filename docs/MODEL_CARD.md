# Model card: pothole-v2

| | |
|---|---|
| Task | Detect potholes (one class) in road photos and video frames |
| Architecture | YOLO11s, 9.4 M parameters, 21.4 GFLOPs, input 640 x 640 |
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
all 2,255 with potholes and the same number without. Validation has 4,364 images and test 3,763, at their natural
frequency of potholes. Photos of the same place are kept on one side of the split. China
(motorbike) was held out completely. Sources and licences: [SOURCES.md](SOURCES.md).

## Training

100 epochs, batch 16, seed 0, cosine learning rate, Ultralytics default augmentation, one GPU.
The checkpoint with the best validation score was kept.

## Results

Threshold 0.308, chosen on validation by F1. 95% bootstrap intervals over places.

| Set | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| Test (3,763 images, 937 potholes) | 0.404 [0.366, 0.466] | 0.171 [0.153, 0.212] | 0.523 [0.453, 0.572] | 0.394 [0.354, 0.480] |
| China, held out (1,977 images, 235 potholes in 5 places) | 0.035 [0.003, 0.168] | 0.009 [0.001, 0.054] | 0.138 [0.000, 0.351] | 0.115 [0.000, 0.306] |

All numbers come from `results/metrics.json`; errors by size, light and country are in
`results/errors.json`.

## Known problems

- Fails in the held-out country and on close-up photos, where v1 is better.
- Very weak in Czechia: recall 0.16 on 25 potholes.
- Confuses cracks and manhole covers with potholes in some of the examples examined.
- One training seed; the variation between runs was not measured.

## Privacy

RDD2022 photos show public roads and may include people and vehicles. The model has a single class
and does not identify either.
