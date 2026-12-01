"""Make the demo: run the detector over a match video and draw what it sees.

Crops the arena out of a broadcast/recording, runs the trained detector on each
frame, and writes an annotated video with labeled boxes (green = your side,
red = enemy). This is the step-5 portfolio clip.

Usage (from the ElixirNet folder):
    python src/annotate_video.py --video data/CRL_final.mp4 \
        --weights runs/detect/cr_v1/weights/best.pt --out demo.mp4

The default --crop matches a 854x480 CRL broadcast. For your own phone recordings
(already just the arena) pass --crop 0,0,0,0 to use the whole frame.
"""
import argparse

import cv2
from ultralytics import YOLO

# HUD / tower things we don't want cluttering the demo
SKIP = {"clock", "emote", "text", "elixir", "selected", "evolution-symbol",
        "bar", "bar-level", "dirt"}


def keep(name: str) -> bool:
    return not (name in SKIP or "tower" in name or "-bar" in name)


def main():
    ap = argparse.ArgumentParser(description="Annotate a match video with detections.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", default="runs/detect/cr_v1/weights/best.pt")
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--crop", default="258,86,560,452", help="x1,y1,x2,y2 (0,0,0,0 = whole frame)")
    ap.add_argument("--start-seconds", type=float, default=0, help="skip ahead to here (past the intro)")
    ap.add_argument("--every", type=int, default=2, help="process every Nth frame")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--scale", type=float, default=2.0, help="upscale output for visibility")
    ap.add_argument("--max-seconds", type=float, default=0, help="0 = whole video")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names
    x1, y1, x2, y2 = map(int, args.crop.split(","))

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if x2 == 0 and y2 == 0:                      # whole frame
        x1 = y1 = 0
        x2 = int(cap.get(3)); y2 = int(cap.get(4))
    cw, ch = int((x2 - x1) * args.scale), int((y2 - y1) * args.scale)
    out_fps = fps / args.every
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (cw, ch))

    if args.start_seconds:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start_seconds * fps))

    max_frames = int(args.max_seconds * fps) if args.max_seconds else 1 << 30
    i = written = 0
    while i < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            crop = frame[y1:y2, x1:x2]
            crop = cv2.resize(crop, (cw, ch))
            res = model(crop, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            for b in res.boxes:
                name = names[int(b.cls)]
                if not keep(name):
                    continue
                bx1, by1, bx2, by2 = map(int, b.xyxy[0])
                mid_y = (by1 + by2) / 2 / ch
                color = (80, 220, 80) if mid_y > 0.5 else (80, 80, 240)  # BGR
                cv2.rectangle(crop, (bx1, by1), (bx2, by2), color, 2)
                cv2.putText(crop, name, (bx1, max(12, by1 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
                cv2.putText(crop, name, (bx1, max(12, by1 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            writer.write(crop)
            written += 1
        i += 1

    cap.release()
    writer.release()
    print(f"read {i} frames, wrote {written} to {args.out} at {out_fps:.0f} fps")


if __name__ == "__main__":
    main()
