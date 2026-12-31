# Pothole detector v2

[Português](README.pt-BR.md)

A pothole detector for road photos and short videos, evaluated with care: photos of the same place
in training and test were reduced and measured, the main results have confidence intervals, and
the cases where the new model fails are published next to the ones where it wins.

![Ten test photos: annotations in green, detections in orange](docs/images/demo.gif)

*Ten photos drawn at random (seed 0) from the test photos that contain potholes. Over the whole
test, the model finds 41% of the potholes. Photos: RDD2022, CC BY-SA 4.0, boxes added.*

## What v1 said, why it did not hold, what changed

**What v1 said.** The first version of this project presented itself as a complete real-time pothole
detector, with no test result in its README. Its training log recorded a mAP50 of 0.868.

**Why it did not hold.** That number came from 16 validation files, which are variations of only
10 photos with 25 potholes. On the same files:

- the result drops from 0.870 to 0.787 when the grey border added around the image changes;
- the 95% interval goes from 0.63 to 1.00;
- the photos are close-ups: the median pothole fills 6.9% of the image, against 0.7% in the new
  test. In the road photos examined, v1 often marked sky and trees with high confidence.

**What changed.** A public dataset, a test with 2,199 images and 612 potholes, a split that keeps
photos of the same place together as far as they can be recognised, a decision threshold chosen on
validation only, and a model small enough for a CPU.

## Results

Same images, same code before and after the network, IoU 0.5. Brackets are 95% bootstrap
intervals (1,000 resamples of groups of linked photos, not of single images).

| Test set | Images / potholes | v1 mAP50 | v2 mAP50 | v2 − v1 (95%) |
|---|---|---|---|---|
| **New test** (India, Japan, Czechia, US) | 2,199 / 612 | 0.012 [0.007, 0.024] | **0.421** [0.372, 0.490] | +0.362 to +0.471 |
| **Unseen country** (China, motorbike) | 1,977 / 235 | 0.023 [0.001, 0.105] | 0.035 [0.003, 0.168] | −0.086 to +0.154 |
| **v1's own 16 files** | 16 / 25 | **0.787** [0.629, 1.000] | 0.313 [0.173, 0.600] | −0.687 to −0.256 |

- **New test:** v2 wins clearly. v1 was trained on close-ups, so this measures a change of domain
  more than the quality of its training.
- **Unseen country:** v2 fails, and there is no evidence that it beats v1. The 235 potholes come
  from only 5 groups of photos, so the interval is wide.
- **v1's own files:** v1 is better on the kind of close-up it was trained for.

### The test was corrected after a review

The first evaluation, before this page was published, gave 0.404 on 3,763 images and assumed that
no place appeared in both training and test. **That was wrong.** A review found repeated places that
the matcher behind the split had missed.

A stronger matcher then compared each test photo with its closest training and validation photos,
and the suspects it found were removed: 1,564 images (42%), with 325 potholes. The rule was
committed before any score was computed on the smaller test. It is strict on purpose, so it also
removes photos that only look alike.

**This reduces the repetition; it does not eliminate it.** An independent search, along a path the first one did
not follow, still found at least 41 test photos (11 with potholes) of a place that is also in
training or validation (`results/test_residual_matches.csv`). The main result was frozen
before that and keeps them; one row below shows the score without them.

| Version of the test | Images / potholes | Potholes from India / Japan | v2 mAP50 |
|---|---|---|---|
| First evaluation | 3,763 / 937 | 59% / 36% | 0.404 [0.366, 0.466] |
| **Suspects found were removed (main result)** | 2,199 / 612 | 53% / 43% | 0.421 [0.372, 0.490] |
| Also without the 41 found later | 2,158 / 593 | 54% / 42% | 0.411 [0.357, 0.477] |
| Whole groups of the suspects removed | 1,254 / 252 | 8% / 87% | 0.452 [0.360, 0.543] |

- **The rows are not directly comparable.** Each removal also changes the mix of countries, and v2 does better in Japan
  than in India. The last row is almost only Japan.
- **Other photos of a suspect's group can remain** in the main test. Only the last row removes them.
- **Did the repeated places inflate the score?** We saw no inflation in the total; in India the
  evidence is inconclusive.

The model was not retrained, and nothing was chosen with the test, but it has now been scored more
than once.

### At the operating threshold

Each model uses the threshold with its best F1 on validation: 0.167 for v1 and 0.308 for v2.

| New test | v1 | v2 |
|---|---|---|
| Precision | 0.058 [0.040, 0.079] | 0.535 [0.471, 0.586] |
| Recall | 0.090 [0.059, 0.162] | 0.412 [0.361, 0.510] |
| Pothole-free images with a false alarm | 30.2% [26.9, 33.5] | 4.8% [3.6, 5.9] |
| mAP50-95 | 0.004 [0.003, 0.010] | 0.178 [0.154, 0.224] |

| v2 by country | Potholes | mAP50 |
|---|---|---|
| Japan | 263 | 0.508 [0.421, 0.595] |
| India | 326 | 0.367 [0.219, 0.409] |
| US | 9 | 0.348 [0.058, 0.790] |
| Czechia | 14 | 0.168 [0.090, 0.409] |

**The potholes are concentrated.** One group of linked photos in India holds 163 of the 612 (27%),
and two hold 42%. Only 170 of the 1,214 groups contain a pothole. The intervals already account for
this. The US and Czechia have too few potholes for any conclusion.

### Where it fails

![Largest misses and most confident false positives](docs/images/errors.jpg)

These breakdowns are plain counts, without intervals.

- **Six in ten potholes are missed.** Recall is 0.30 for potholes above 96 px, 0.43 from 32 to
  96 px and 0.50 below 32 px. The largest misses in the figure are mostly boxes drawn over whole
  stretches of damaged road.
- **False positives:** of 219, 141 are away from any annotation, 71 touch an annotated pothole with
  a box that is too loose, and 7 repeat a pothole already found. The figure also shows a manhole
  cover and a crack.
- **Light:** recall is 0.45 in dark photos and 0.41 in normal ones. Bright photos have only 8
  potholes, all missed.

Reading of the figure: an AI assistant's, not a road engineer's. Tables: `results/errors.json`.

### ONNX and speed

The export changes nothing that matters: on the new test, ONNX Runtime on CPU and PyTorch on GPU
give the same mAP50 (0.421; difference between −0.0002 and +0.0002), precision and recall.

Time per image, from decoded photo to final boxes, p50 / p95 in milliseconds:

| | PyTorch | ONNX Runtime |
|---|---|---|
| v2, CPU (Ryzen 7 5800X, 4 threads) | 99.0 / 105.1 | **62.2 / 64.0** |
| v2, GPU (RTX 3060) | 8.2 / 8.4 | 8.7 / 9.1 |
| v1, CPU, for reference | 249.4 / 256.6 | 169.8 / 175.7 |

200 repetitions after warm-up, batch 1, in short alternating blocks; no intervals. The machine was shared with
other work (load average around 4 on 16 logical CPUs), so an idle one may be faster. ONNX helps on CPU, not
on this GPU. Files: `results/latency_*.json`. The GPU
row needs `onnxruntime-gpu` in place of `onnxruntime`.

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
| Video | MP4, MOV, WebM, MKV or AVI; 50 MB, 30 seconds, 1,800 frames, 4K |
| Video processing | 60 seconds. Long 4K videos need a larger `stride`; the rendered video is reduced to 1,280 px |
| Upload | 60 seconds; cut off as soon as it passes the size limit |
| Load | 2 requests at a time and 2 more waiting up to 30 seconds; beyond that, a 503. A place is taken only when the whole file has arrived |
| Slow connections | closed after 5 seconds without data; up to 64 uploads and 200 MB in progress |

The container runs without root or extra privileges, with a read-only disk and 1.5 GB of memory.
`scripts/stress_api.py` sends oversized and simultaneous uploads to it; in the last run it stayed
up and the health check always answered in under a second (`results/stress_api.json`). There is no
authentication and no limit per client, so one client can still fill the queue: put it behind a proxy
before exposing it. Uploads without `Content-Length` are accepted and counted as they arrive. The 60-second
limit for videos is checked between frames, and OpenCV may decode an oversized frame before it can be
refused; the memory limit of the container is the last barrier.

## How it works

```mermaid
flowchart LR
  A[RDD2022<br>27,823 images] --> B[Group photos of<br>the same place]
  B --> C[Train]
  B --> D[Validation]
  B --> L[Remove photos that<br>resemble training]
  L --> E[Test]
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
catches near-copies. Whole groups go to one side. With the same matcher, a random split would leave
58% of the test images with a photo of the same place in training.

**Second check.** That matcher missed pairs, so its own result cannot be the proof. The
stronger one uses four times the keypoints and a cut of 14 agreeing points, which 9 of 20,000 pairs
from different countries reached. Before the removal it found 362 test images (10%) with 25 points or
more. Between countries the maximum was 14; among 20,000 random pairs of the same country, 37 reached
the cut and the maximum was 30, and some of those may be the same place. **Leakage was reduced and
measured, not eliminated:** a later search still found at least 41 test photos, listed above.

An AI assistant, not a person, looked at 24 of the pairs found: 14 clearly show the same place, 8 are
unclear and 2 look different (`results/pair_review.csv`). Validation was not cleaned
against training, so the thresholds may be slightly optimistic.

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
python scripts/export_onnx.py                   # writes release/, without local paths
python -m pothole.evaluate predict --name v2 --model release/pothole-v2.pt --sets val test ood
python -m pothole.evaluate predict --name v2_onnx --model release/pothole-v2.onnx --device cpu --sets test
python -m pothole.evaluate report               # writes results/metrics.json
pytest
```

To skip the grouping and reuse the published split (`results/split.csv`), replace the two
`grouping` steps and the `dataset` step with `python -m pothole.dataset --from-manifest`. To skip
training, use the published weights. Grouping again gives a slightly different split, because a
floor that hid 29 pairs between test and the rest was fixed later (`results/floor_effect.json`). `report` leaves out the photos in
`results/test_exclusions.csv`, a list made by `scripts/recheck_leakage.py`. It works without v1,
whose weights and 16 files are not redistributed; the rows about v1 cannot be reproduced.
Library versions: `results/environment.txt`.

## Limitations

- Not for safety decisions: it misses most potholes and 46% of its detections are wrong.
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
