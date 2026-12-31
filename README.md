# Pothole detector v2

[Português](README.pt-BR.md)

A pothole detector for road photos and short videos, with an evaluation built to be hard to fool:
no place appears in both training and test, every number has a confidence interval, and the
results where the new model fails are published next to the ones where it wins.

![Ten test photos: annotations in green, detections in orange](docs/images/demo.gif)

*Ten photos drawn at random (seed 0) from test photos that contain potholes. They look better than
the average case: over the whole test set the model finds 39% of the potholes. Photos: RDD2022,
CC BY-SA 4.0, boxes added.*

## What v1 said, why it did not hold, what changed

**What v1 said.** The first version of this project presented itself as a complete real-time pothole
detector, with no test result in its README. Its training log recorded a mAP50 of 0.868.

**Why it did not hold.** That number came from 16 validation files, which are variations of only
10 photos with 25 potholes. On the same files:

- the result drops from 0.870 to 0.787 when the grey border added around the image changes;
- the 95% interval goes from 0.63 to 1.00;
- the photos are close-ups: the median pothole fills 6.9% of the image, against 0.6% in the new
  test. In the road photos examined, v1 often marked sky and trees with high confidence.

**What changed.** A public dataset, a test with 3,763 images and 937 potholes, a split by place,
a decision threshold chosen on validation only, and a model small enough for a CPU.

## Results

Same images, same code before and after the network, IoU 0.5. Brackets are 95% bootstrap
intervals (1,000 resamples of whole places, not of single images).

| Test set | Images / potholes | v1 mAP50 | v2 mAP50 | v2 − v1 (95%) |
|---|---|---|---|---|
| **New test** (India, Japan, Czechia, US) | 3,763 / 937 | 0.007 [0.004, 0.016] | **0.404** [0.366, 0.466] | +0.358 to +0.453 |
| **Unseen country** (China, motorbike) | 1,977 / 235 | 0.023 [0.001, 0.105] | 0.035 [0.003, 0.168] | −0.086 to +0.154 |
| **v1's own 16 files** | 16 / 25 | **0.787** [0.629, 1.000] | 0.313 [0.173, 0.600] | −0.687 to −0.256 |

- **New test:** v2 wins clearly. v1 was trained on close-ups, so this measures a change of domain
  more than the quality of its training.
- **Unseen country:** v2 fails, and there is no evidence that it beats v1. The 235 potholes come from only
  5 distinct places, so the interval is wide.
- **v1's own files:** v1 is better on the kind of close-up it was trained for.

At the operating threshold (0.308, best F1 on validation), v2 on the new test:

| | v1 | v2 |
|---|---|---|
| Precision | 0.046 [0.033, 0.060] | 0.523 [0.453, 0.572] |
| Recall | 0.074 [0.047, 0.137] | 0.394 [0.354, 0.480] |
| Pothole-free images with a false alarm | 28.8% [26.5, 31.3] | 4.9% [3.8, 5.9] |
| mAP50-95 | 0.003 [0.002, 0.006] | 0.171 [0.153, 0.212] |

By country, v2 reaches a mAP50 of 0.505 in Japan (335 potholes), 0.375 in India (557), 0.383 in
the US (20) and 0.071 in Czechia (25). The last two have too few potholes for firm conclusions.

### Where it fails

![Largest misses and most confident false positives](docs/images/errors.jpg)

- **Six in ten potholes are missed.** Recall is 0.31 for potholes above 96 px, 0.40 from 32 to
  96 px and 0.48 below 32 px. The largest misses in the figure are mostly boxes drawn over whole
  stretches of damaged road.
- **A third of the 337 false positives touch an annotated pothole** (110), with a box that
  does not overlap enough to count. Others in the figure are a manhole cover and a crack.
- **Light:** recall is similar in dark (0.40) and normal (0.40) photos. Bright photos have only
  15 potholes.

Reading of the figure: an AI assistant's, not a road engineer's. Tables: `results/errors.json`.

### ONNX and speed

The export changes nothing that matters: on the new test, ONNX Runtime on CPU and PyTorch on GPU
give the same mAP50 (0.404; difference between −0.0002 and +0.0002), precision and recall.

Time per image, from decoded photo to final boxes, p50 / p95 in milliseconds:

| | PyTorch | ONNX Runtime |
|---|---|---|
| v2, CPU (Ryzen 7 5800X, 4 threads) | 99.0 / 105.1 | **62.2 / 64.0** |
| v2, GPU (RTX 3060) | 8.2 / 8.4 | 8.7 / 9.1 |
| v1, CPU, for reference | 249.4 / 256.6 | 169.8 / 175.7 |

200 repetitions after warm-up, batch 1, in short alternating blocks. The machine was shared with
other work (load average around 4 on 16 logical CPUs), so an idle one may be faster. ONNX helps on CPU, not
on this GPU. Files: `results/latency_*.json`.

## Run it

Download `pothole-v2.onnx` from the repository's Releases page into `release/`, then:

```bash
docker compose up --build
```

Open <http://127.0.0.1:8000> for the demo page, or call the API:

```bash
curl -F file=@road.jpg http://127.0.0.1:8000/v1/image
curl -F file=@road.mp4 "http://127.0.0.1:8000/v1/video?render=true" -o annotated.webm
```

| | Limit |
|---|---|
| Image | JPEG or PNG, 10 MB, 25 megapixels |
| Video | 50 MB, 30 seconds |
| Work | 2 requests at a time; others wait up to 30 s, then get a 503 |

The container runs without root, with a read-only disk and 1.5 GB of memory. There is no
authentication: put it behind a proxy before exposing it.

## How it works

```mermaid
flowchart LR
  A[RDD2022<br>27,823 images] --> B[Group photos of<br>the same place]
  B --> C[Train]
  B --> D[Validation]
  B --> E[Test]
  A --> F[China: held out]
  C --> G[YOLO11s]
  G --> D
  D -->|threshold| H[Evaluation<br>v1 x v2]
  E --> H
  F --> H
  G --> I[ONNX]
  I --> J[FastAPI + demo page]
  I --> K[Gradio Space folder]
```

**Split by place.** RDD2022 has many photos of the same spot and its file numbers are shuffled, so
splitting by name does not help. Photos are grouped by content: image embeddings suggest
candidates, matching keypoints with a consistent geometry confirm them, and a perceptual hash
catches near-copies. Whole groups go to one side.

| | Test images with a photo of the same place in training |
|---|---|
| Random split | 57% |
| This split | 0% |

The 0% covers the pairs the method can recognise; very different views of one place may remain. In
21,600 pairs from different countries it made no false match. An AI assistant, not a
person, looked at 24 borderline pairs and judged all of them to be the same place.

**Why YOLO11s.** It has 9.4 million parameters against 20 million in v1's YOLO11m, and runs
2.7 times faster on CPU with ONNX Runtime: 16 images per second instead of 6. The smaller YOLO11n would be
faster still, but was not trained, so its accuracy here is unknown.

**Training.** 100 epochs at 640 px, batch 16, seed 0, from COCO weights, on 4,510 images (all
those with potholes plus as many without). It runs in resumable blocks to share a GPU.

## Reproduce

Python 3.12, about 10 GB of disk and a GPU for training.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[api,train,dev]"
python -m pothole.download                      # only the five countries used
python -m pothole.grouping --stage embed && python -m pothole.grouping --stage verify
python -m pothole.dataset
scripts/train.sh
python scripts/export_onnx.py
for set in val test ood; do
  python -m pothole.evaluate predict --name v2 --model release/pothole-v2.pt --sets $set
done
pytest
```

To skip the grouping and reuse the published split (`results/split.csv`), replace the two
`grouping` steps and the `dataset` step with `python -m pothole.dataset --from-manifest`. The comparison with
v1 also needs the v1 weights and its 16 files, which are not redistributed (see below).
Library versions: `results/environment.txt`.

## Limitations

- Not for safety decisions: it misses most potholes and 48% of its detections are wrong.
- It learned from road photos taken in four countries. Expect poor results elsewhere, on close-ups
  and on unpaved roads.
- A single training run: the intervals cover the choice of test images, not the training seed.
- Annotation in RDD2022 is uneven, which limits any score measured on it.
- It draws boxes. It does not measure depth, size or severity.

## Licences

- **Code and weights: AGPL-3.0**, because they build on Ultralytics YOLO11, which is AGPL-3.0. If
  you offer a modified version over a network, you must offer its source to the users.
- **RDD2022:** the sources disagree (CC BY 4.0 or CC BY-SA 4.0). This project follows the stricter
  one for the figures and the image list.
- **Not included:** v1's dataset, marked "Private", its weights and its sample video, of unknown origin.

Details in [docs/SOURCES.md](docs/SOURCES.md) and the [model card](docs/MODEL_CARD.md). Code and
documentation were written with the help of an AI assistant.
