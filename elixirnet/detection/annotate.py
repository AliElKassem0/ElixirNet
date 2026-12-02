"""Render detector output onto a folder of frames or a match video.

Boxes are green for the bottom player and red for the top player.

    python -m elixirnet.detection.annotate --frames <dir> --out demo.mp4
    python -m elixirnet.detection.annotate --video match.mp4 --crop 258,86,560,452 --out demo.mp4
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from elixirnet.common import DEFAULT_WEIGHTS, frame_index, is_unit

ALLY_COLOR = (80, 220, 80)
ENEMY_COLOR = (80, 80, 240)


def draw_detections(img, result, names) -> None:
    h = img.shape[0]
    for box in result.boxes:
        name = names[int(box.cls)]
        if not is_unit(name):
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = ALLY_COLOR if (y1 + y2) / 2 / h > 0.5 else ENEMY_COLOR
        org = (x1, max(12, y1 - 3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, name, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
        cv2.putText(img, name, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


def annotate_frames(model, args) -> None:
    folder = Path(args.frames)
    frames = sorted((p for p in folder.glob("*.jpg") if frame_index(p) >= 0), key=frame_index)
    if not frames:
        print(f"No frames in {folder}")
        return

    h, w = cv2.imread(str(frames[0])).shape[:2]
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for path in frames:
        img = cv2.imread(str(path))
        result = model(img, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        draw_detections(img, result, model.names)
        writer.write(img)
    writer.release()
    print(f"{len(frames)} frames -> {args.out} at {args.fps} fps")


def annotate_video(model, args) -> None:
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    x1, y1, x2, y2 = map(int, args.crop.split(",")) if args.crop else (0, 0, 0, 0)
    if x2 == 0 and y2 == 0:
        x1 = y1 = 0
        x2 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        y2 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w, out_h = int((x2 - x1) * args.scale), int((y2 - y1) * args.scale)
    out_fps = fps / args.every
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))

    if args.start_seconds:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start_seconds * fps))
    max_frames = int(args.max_seconds * fps) if args.max_seconds else float("inf")

    read = written = 0
    while read < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if read % args.every == 0:
            img = cv2.resize(frame[y1:y2, x1:x2], (out_w, out_h))
            result = model(img, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            draw_detections(img, result, model.names)
            writer.write(img)
            written += 1
        read += 1

    cap.release()
    writer.release()
    print(f"read {read} frames, wrote {written} to {args.out} at {out_fps:.0f} fps")


def main() -> None:
    ap = argparse.ArgumentParser(description="Annotate frames or a video with detections.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", help="folder of numbered .jpg frames")
    src.add_argument("--video", help="video file")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--fps", type=int, default=12, help="output fps for --frames")
    ap.add_argument("--crop", default="", help="x1,y1,x2,y2 arena crop for --video (default: full frame)")
    ap.add_argument("--every", type=int, default=2, help="process every Nth video frame")
    ap.add_argument("--scale", type=float, default=2.0, help="output upscale factor for --video")
    ap.add_argument("--start-seconds", type=float, default=0)
    ap.add_argument("--max-seconds", type=float, default=0, help="0 = whole video")
    args = ap.parse_args()

    model = YOLO(args.weights)
    if args.frames:
        annotate_frames(model, args)
    else:
        annotate_video(model, args)


if __name__ == "__main__":
    main()
