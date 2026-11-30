"""Cut match recordings into single frames for labeling.

Usage (run from the ElixirNet folder):
    python src/extract_frames.py            # keep 2 frames per second (default)
    python src/extract_frames.py --fps 5    # keep 5 frames per second
"""
import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent  # the ElixirNet folder
VIDEO_DIR = ROOT / "data" / "raw_videos"
FRAME_DIR = ROOT / "data" / "frames"
VIDEO_TYPES = {".mp4", ".mov", ".m4v"}


def extract(video_path: Path, out_dir: Path, fps: float) -> int:
    """Save every n-th frame of one video as a JPG. Returns how many were saved."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  could not open {video_path.name}, skipping")
        return 0

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    # Example: 60 fps video, 2 fps wanted -> keep every 30th frame
    step = max(1, round(video_fps / fps))

    out_dir.mkdir(parents=True, exist_ok=True)
    index = saved = 0
    while cap.grab():  # grab() skips decoding, so unused frames are cheap
        if index % step == 0:
            ok, frame = cap.retrieve()  # only decode the frames we keep
            if ok:
                cv2.imwrite(str(out_dir / f"frame_{saved:05d}.jpg"), frame)
                saved += 1
        index += 1

    cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut match recordings into frames.")
    parser.add_argument("--fps", type=float, default=2,
                        help="frames to keep per second of video (default: 2)")
    args = parser.parse_args()

    if not VIDEO_DIR.exists():
        print(f"Folder {VIDEO_DIR} does not exist.")
        return

    videos = sorted(p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in VIDEO_TYPES)
    if not videos:
        print(f"No videos in {VIDEO_DIR}. Put some recordings there first.")
        return

    total = 0
    for video in videos:
        out_dir = FRAME_DIR / video.stem  # one folder per match
        if out_dir.exists() and any(out_dir.iterdir()):
            print(f"{video.name}: already done, skipping")
            continue
        count = extract(video, out_dir, args.fps)
        print(f"{video.name}: {count} frames -> data/frames/{video.stem}/")
        total += count

    print(f"Done. {total} new frames.")


if __name__ == "__main__":
    main()
