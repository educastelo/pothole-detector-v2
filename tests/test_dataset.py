from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from pothole.dataset import (
    SPLIT_SHARES,
    Sample,
    assign_groups,
    assign_splits,
    leakage,
    near_pairs,
    parse_annotation,
    perceptual_hash,
    read_manifest,
    write_manifest,
    write_yolo,
    yolo_label,
)

XML = """<annotation><size><width>100</width><height>200</height></size>
<object><name>D40</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>60</ymax></bndbox></object>
<object><name>D40</name><bndbox><xmin>90</xmin><ymin>20</ymin><xmax>130</xmax><ymax>60</ymax></bndbox></object>
<object><name>D40</name><bndbox><xmin>50</xmin><ymin>20</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object>
<object><name>D00</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>
</annotation>"""


def make(name: str, boxes: int = 0, country: str = "India") -> Sample:
    return Sample(name, country, Path(name), 100, 100, ((0.0, 0.0, 10.0, 10.0),) * boxes)


def test_annotation_keeps_only_valid_potholes_and_clips(tmp_path: Path) -> None:
    file = tmp_path / "a.xml"
    file.write_text(XML)
    width, height, boxes = parse_annotation(file)
    assert (width, height) == (100, 200)
    assert boxes == ((10, 20, 30, 60), (90, 20, 100, 60))


def test_yolo_label_is_normalised() -> None:
    sample = Sample("a", "India", Path("a"), 100, 200, ((10, 20, 30, 60),))
    assert yolo_label(sample) == "0 0.200000 0.200000 0.200000 0.200000\n"


def test_groups_are_transitive() -> None:
    grouped = assign_groups([make(str(i)) for i in range(5)], [(0, 1), (1, 2)])
    groups = [s.group for s in grouped]
    assert groups[0] == groups[1] == groups[2]
    assert len(set(groups)) == 3


def test_split_never_divides_a_group_and_respects_shares() -> None:
    samples = [make(str(i), boxes=i % 3 == 0) for i in range(600)]
    grouped = assign_groups(samples, [(i, i + 1) for i in range(599) if i % 4 != 3])
    placed = assign_splits(grouped, seed=0)
    by_group: dict[str, set[str]] = {}
    for sample in placed:
        by_group.setdefault(sample.group, set()).add(sample.split)
    assert all(len(splits) == 1 for splits in by_group.values())
    for split, share in SPLIT_SHARES.items():
        assert sum(s.split == split for s in placed) / 600 == pytest.approx(share, abs=0.03)


def test_hash_finds_recompressed_copy_but_not_another_image(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    blocks = [rng.integers(0, 255, (8, 8), np.uint8) for _ in range(2)]
    images = [cv2.resize(b, (320, 320), interpolation=cv2.INTER_CUBIC) for b in blocks]
    cv2.imwrite(str(tmp_path / "a.jpg"), images[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(tmp_path / "b.jpg"), images[0], [cv2.IMWRITE_JPEG_QUALITY, 40])
    cv2.imwrite(str(tmp_path / "c.jpg"), images[1])
    hashes = np.array([perceptual_hash(tmp_path / f"{n}.jpg") for n in "abc"], np.uint64)
    assert near_pairs(hashes[:1], hashes[1:], 6) == [(0, 0)]


def test_manifest_round_trip(tmp_path: Path) -> None:
    samples = assign_splits(assign_groups([make("a", 2), make("b")], []), seed=0)
    write_manifest(samples, tmp_path / "m.csv")
    loaded = read_manifest(tmp_path / "m.csv", Path("raw"))
    assert [(s.name, s.boxes, s.split, s.group) for s in loaded] == [
        (s.name, s.boxes, s.split, s.group) for s in samples
    ]


def test_leakage_counts_images_once_and_only_against_train() -> None:
    splits = np.array(["train", "test", "test", "val", "val"])
    assert leakage(splits, [(0, 1), (1, 0), (2, 3)]) == {"val": 0.0, "test": 0.5}


@pytest.mark.parametrize("corner", ["", "<xmin></xmin>", "<xmin>nan</xmin>"])
def test_incomplete_box_is_dropped(tmp_path: Path, corner: str) -> None:
    path = tmp_path / "a.xml"
    path.write_text(
        "<annotation><size><width>100</width><height>100</height></size><object>"
        f"<name>D40</name><bndbox>{corner}<ymin>1</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>"
        "</object></annotation>"
    )
    assert parse_annotation(path)[2] == ()


def test_foreign_folder_is_not_deleted(tmp_path: Path) -> None:
    (tmp_path / "photo.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="refusing"):
        write_yolo([], tmp_path, 0)
    assert (tmp_path / "photo.jpg").exists()
