"""Convert the KataCR detection dataset into the standard YOLO format.

KataCR label line (12 columns):
    class  x  y  w  h  side  0 0 0 0 0 0
    side: 0 = bottom player (you), 1 = top player (enemy)

Standard YOLO label line (5 columns):
    class  x  y  w  h

Usage (run from the ElixirNet folder):
    python src/convert_katacr.py           # one class per unit, e.g. "knight"
    python src/convert_katacr.py --sides   # two classes per unit, e.g. "knight-ally" and "knight-enemy"

Result:
    data/yolo/images/train/*.jpg   data/yolo/labels/train/*.txt
    data/yolo/images/val/*.jpg     data/yolo/labels/val/*.txt
    data/yolo/cr.yaml              <- pass this to YOLO for training
"""
import argparse
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the ElixirNet folder
SRC = ROOT / "data" / "Clash-Royale-Detection-Dataset" / "images" / "part2"
OUT = ROOT / "data" / "yolo"


def read_names(yaml_file: Path) -> dict[int, str]:
    """Read the '  37: knight' lines from KataCR's config (no extra library needed)."""
    names = {}
    for line in yaml_file.read_text().splitlines():
        m = re.match(r"\s+(\d+):\s*(\S+)", line)
        if m and not m.group(2).startswith("pad"):  # pad_0, pad_1, ... are empty placeholders
            names[int(m.group(1))] = m.group(2)
    return names


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard link = same file under a second name, so no extra disk space is used."""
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
        cls = cls * 2 + side  # knight (37) -> 74 = knight-ally, 75 = knight-enemy
    return " ".join([str(cls), *parts[1:5]])


def convert_split(list_file: Path, split: str, sides: bool) -> tuple[int, int]:
    img_dir = OUT / "images" / split
    lbl_dir = OUT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    images = boxes = 0
    for entry in list_file.read_text().split():
        img = (SRC / entry).resolve()
        txt = img.with_suffix(".txt")
        if not img.exists() or not txt.exists():
            continue

        # ./WTY_20240301/1/02835.jpg -> WTY_20240301_1_02835 (avoids name clashes)
        name = "_".join(img.relative_to(SRC.resolve()).with_suffix("").parts)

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
                        help="separate classes for your units and enemy units")
    args = parser.parse_args()

    if not SRC.exists():
        print(f"Dataset not found at {SRC}")
        print("Clone it into data/ first: git clone https://github.com/wty-yy/Clash-Royale-Detection-Dataset")
        return

    if OUT.exists():
        shutil.rmtree(OUT)  # start clean so old labels never mix with new ones

    names = read_names(SRC / "ClashRoyale_detection.yaml")
    if args.sides:
        names = {i * 2 + s: f"{n}-{'ally' if s == 0 else 'enemy'}"
                 for i, n in names.items() for s in (0, 1)}

    for split in ("train", "val"):
        n_img, n_box = convert_split(SRC / f"{split}_annotation.txt", split, args.sides)
        print(f"{split}: {n_img} images, {n_box} boxes")

    config = [f"path: {OUT}", "train: images/train", "val: images/val", "names:"]
    config += [f"  {i}: {n}" for i, n in sorted(names.items())]
    (OUT / "cr.yaml").write_text("\n".join(config) + "\n")
    print(f"Done. {len(names)} classes. Config: data/yolo/cr.yaml")


if __name__ == "__main__":
    main()
