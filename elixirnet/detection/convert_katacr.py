"""Convert the KataCR detection dataset to YOLO format.

KataCR rows are `class x y w h side 0 0 0 0 0 0`, where side 0 is the bottom
player. YOLO expects `class x y w h`. With --sides, each unit gets separate
ally/enemy classes (id * 2 + side).

    python -m elixirnet.detection.convert_katacr [--sides]
"""
import argparse
import os
import shutil
from pathlib import Path

from elixirnet.common import DETECTION_DATASET, YOLO_DIR, read_class_names


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_line(line: str, sides: bool) -> str | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    cls = int(float(parts[0]))
    if sides:
        side = int(float(parts[5])) if len(parts) > 5 else 0
        cls = cls * 2 + side
    return " ".join([str(cls), *parts[1:5]])


def convert_split(list_file: Path, split: str, sides: bool) -> tuple[int, int]:
    img_dir = YOLO_DIR / "images" / split
    lbl_dir = YOLO_DIR / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    src_root = DETECTION_DATASET.resolve()
    images = boxes = 0
    for entry in list_file.read_text().split():
        img = (DETECTION_DATASET / entry).resolve()
        txt = img.with_suffix(".txt")
        if not img.exists() or not txt.exists():
            continue

        # Flatten the episode path into the filename to keep names unique.
        name = "_".join(img.relative_to(src_root).with_suffix("").parts)

        lines = [convert_line(l, sides) for l in txt.read_text().splitlines()]
        lines = [l for l in lines if l]
        (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + "\n")

        dst = img_dir / f"{name}{img.suffix}"
        if not dst.exists():
            link_or_copy(img, dst)

        images += 1
        boxes += len(lines)
    return images, boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert KataCR labels to YOLO format.")
    parser.add_argument("--sides", action="store_true",
                        help="separate classes for ally and enemy units")
    args = parser.parse_args()

    if not DETECTION_DATASET.exists():
        print(f"Dataset not found at {DETECTION_DATASET}")
        print("Clone it first: git clone https://github.com/wty-yy/Clash-Royale-Detection-Dataset data/Clash-Royale-Detection-Dataset")
        return

    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)

    names = read_class_names(DETECTION_DATASET / "ClashRoyale_detection.yaml")
    if args.sides:
        names = {i * 2 + s: f"{n}-{'ally' if s == 0 else 'enemy'}"
                 for i, n in names.items() for s in (0, 1)}

    for split in ("train", "val"):
        n_img, n_box = convert_split(DETECTION_DATASET / f"{split}_annotation.txt", split, args.sides)
        print(f"{split}: {n_img} images, {n_box} boxes")

    config = [f"path: {YOLO_DIR}", "train: images/train", "val: images/val", "names:"]
    config += [f"  {i}: {n}" for i, n in sorted(names.items())]
    (YOLO_DIR / "cr.yaml").write_text("\n".join(config) + "\n")
    print(f"{len(names)} classes written to {YOLO_DIR / 'cr.yaml'}")


if __name__ == "__main__":
    main()
