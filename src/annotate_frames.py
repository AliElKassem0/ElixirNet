"""Make the demo from a folder of phone-style frames, using YOUR detector.

This is the in-distribution demo: point it at a KataCR episode folder (or your own
extracted frames) and it runs the trained detector on each frame and writes an
annotated video. Green = your side (bottom), red = enemy (top).

Usage (from the ElixirNet folder):
    python src/annotate_frames.py \
        --frames data/Clash-Royale-Detection-Dataset/images/part2/OYASSU_20210528_episodes/1 \
        --weights runs/detect/cr_v1/weights/best.pt --out demo.mp4
"""
import argparse
import re
from pathlib import Path

import cv2
from ultralytics import YOLO

SKIP = {"clock", "emote", "text", "elixir", "selected", "evolution-symbol",
        "bar", "bar-level", "dirt"}


def keep(name: str) -> bool:
    return not (name in SKIP or "tower" in name or "-bar" in name)


def frame_idx(p: Path) -> int:
    m = re.search(r"\d+", p.stem)
    return int(m.group()) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--weights", default="runs/detect/cr_v1/weights/best.pt")
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=896)
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names
    folder = Path(args.frames)
    frames = sorted([p for p in folder.glob("*.jpg") if frame_idx(p) >= 0], key=frame_idx)
    if not frames:
        print(f"No frames in {folder}")
        return

    h, w = cv2.imread(str(frames[0])).shape[:2]
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))

    for fp in frames:
        img = cv2.imread(str(fp))
        res = model(img, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        for b in res.boxes:
            name = names[int(b.cls)]
            if not keep(name):
                continue
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            mid_y = (y1 + y2) / 2 / h
            col = (80, 220, 80) if mid_y > 0.5 else (80, 80, 240)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, name, (x1, max(11, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
            cv2.putText(img, name, (x1, max(11, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        writer.write(img)

    writer.release()
    print(f"{len(frames)} frames -> {args.out} at {args.fps} fps")


if __name__ == "__main__":
    main()
