"""Sample frames from the recordings in data/raw_videos.

    python -m elixirnet.moves.extract_frames [--fps 2]
"""
import argparse
from pathlib import Path

import cv2

from elixirnet.common import DATA_DIR

VIDEO_DIR = DATA_DIR / "raw_videos"
FRAME_DIR = DATA_DIR / "frames"
VIDEO_TYPES = {".mp4", ".mov", ".m4v"}


def extract(video_path: Path, out_dir: Path, fps: float) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  could not open {video_path.name}, skipping")
        return 0

    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / fps))
    out_dir.mkdir(parents=True, exist_ok=True)
    index = saved = 0
    while cap.grab():
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                cv2.imwrite(str(out_dir / f"frame_{saved:05d}.jpg"), frame)
                saved += 1
        index += 1

    cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample frames from match recordings.")
    parser.add_argument("--fps", type=float, default=2, help="frames per second to keep")
    args = parser.parse_args()

    videos = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in VIDEO_TYPES)
    if not videos:
        print(f"No videos found in {VIDEO_DIR}")
        return

    total = 0
    for video in videos:
        out_dir = FRAME_DIR / video.stem
        if out_dir.exists() and any(out_dir.iterdir()):
            print(f"{video.name}: already extracted")
            continue
        count = extract(video, out_dir, args.fps)
        print(f"{video.name}: {count} frames -> {out_dir}")
        total += count

    print(f"{total} new frames")


if __name__ == "__main__":
    main()
