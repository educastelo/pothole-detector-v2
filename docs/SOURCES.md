# Data, model and library sources

Collected on 2026-12-31. Licences were read at the source, not from third-party lists.

## Dataset: RDD2022

| | |
|---|---|
| Title | RDD2022 - The multi-national Road Damage Dataset released through CRDDC'2022 |
| Record | <https://doi.org/10.6084/m9.figshare.21431547.v1> (version 1, 2022-10-29) |
| Paper | Arya et al., <https://arxiv.org/abs/2209.08538> |
| Authors' repository | <https://github.com/sekilab/RoadDamageDetector> |
| Used here | India, Japan, Czech, United_States (train/val/test); China_MotorBike (held out) |
| Not used | Norway (10.6 GB), China_Drone (aerial view), official test images (no labels) |
| Checksums | `src/pothole/download.py` checks each archive's CRC-32 and prints its SHA-256 |

**The sources disagree about the licence.** The DOI metadata at DataCite says CC BY 4.0; the
authors' README says the images are CC BY-SA 4.0; the Figshare API returns an empty licence
field. Both named licences allow use, modification and redistribution with attribution. This
project follows the stricter one: figures that contain RDD2022 photos (`docs/images/errors.jpg`)
and the derived list `results/split.csv` are shared under CC BY-SA 4.0. No dataset image is
redistributed apart from the crops in that figure.

The United States photos carry a Google watermark. They are used for training and evaluation
as distributed in RDD2022, and are left out of every published figure.

## Demo video

| | |
|---|---|
| File | [Rainwater-Filled Potholes on a Community Road.webm](https://commons.wikimedia.org/wiki/File:Rainwater-Filled_Potholes_on_a_Community_Road.webm) |
| Author | Knowledge and philosophy (Wikimedia Commons user) |
| Licence | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Changes | trimmed, scaled down, detections drawn; `docs/images/demo.gif` is also CC BY-SA 4.0 |

## Models

| Model | Source | Licence | Use |
|---|---|---|---|
| YOLO11s, COCO weights | <https://github.com/ultralytics/assets/releases> | AGPL-3.0 | starting point of v2 |
| ResNet-50 `IMAGENET1K_V2` | torchvision | BSD-3-Clause (code) | proposes similar photos for the split; not distributed |
| Pothole detector v1 (YOLO11m) | this author's previous repository | AGPL-3.0 | baseline only |

The v1 dataset (Roboflow, licence field "Private") and the v1 sample video (unknown origin) are
**not** redistributed. The v2 weights were trained only on RDD2022.

## Main libraries

Ultralytics (AGPL-3.0), PyTorch (BSD-style), torchvision (BSD-3-Clause), ONNX Runtime (MIT),
OpenCV (Apache-2.0; Python packaging MIT), FastAPI (MIT), NumPy (BSD-3-Clause),
Gradio (Apache-2.0, demo only). Versions used for the published results: `results/environment.txt`.
