"""Recover card placements from a sequence of frames.

A placement is a unit that appears where no unit of the same class was seen in
the last few frames. Repeat appearances of a class within a short window are
merged, which handles group spawns (Skeletons, Barbarians) and multi-frame spells.

Detections come either from ground-truth label files or from the trained detector:

    python -m elixirnet.moves.extract_moves --frames <dir> --source labels
    python -m elixirnet.moves.extract_moves --frames <dir> --source model

Writes moves.csv (frame, time_s, card, side, tile_x, tile_y).
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from elixirnet.common import (DEFAULT_WEIGHTS, GRID_H, GRID_W, frame_index, is_unit,
                              load_class_names)


def detections_from_labels(frame_dir: Path, names: dict[int, str]):
    """Yield (frame_idx, [(name, x, y), ...]) from YOLO-style label files."""
    for txt in sorted(frame_dir.glob("*.txt"), key=frame_index):
        dets = []
        for line in txt.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            name = names.get(int(float(p[0])))
            if name and is_unit(name):
                dets.append((name, float(p[1]), float(p[2])))
        yield frame_index(txt), dets


def detections_from_model(frame_dir: Path, weights: str, imgsz: int):
    """Yield (frame_idx, [(name, x, y), ...]) by running the detector on each frame."""
    from ultralytics import YOLO

    model = YOLO(weights)
    imgs = sorted((p for p in frame_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"}),
                  key=frame_index)
    for img in imgs:
        res = model(str(img), imgsz=imgsz, verbose=False)[0]
        h, w = res.orig_shape
        dets = []
        for b in res.boxes:
            name = model.names.get(int(b.cls))
            if name and is_unit(name):
                dets.append((name, float(b.xywh[0][0]) / w, float(b.xywh[0][1]) / h))
        yield frame_index(img), dets


def dist(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def extract_moves(frames, lookback=3, radius=0.10, merge_frames=6):
    """frames: iterable of (frame_idx, [(name, x, y), ...]) in time order."""
    history = []
    recent = []
    moves = []

    for seq, (idx, dets) in enumerate(frames):
        for name, x, y in dets:
            if any(n == name and dist((x, y), (hx, hy)) < radius
                   for frame in history for (n, hx, hy) in frame):
                continue
            if any(n == name and seq - s <= merge_frames for (n, s) in recent):
                continue

            moves.append({
                "frame": idx,
                "card": name,
                "side": "ally" if y > 0.5 else "enemy",
                "tile_x": round(x * GRID_W),
                "tile_y": round(y * GRID_H),
            })
            recent.append((name, seq))

        history = (history + [list(dets)])[-lookback:]
        recent = [e for e in recent if seq - e[1] <= merge_frames]

    return moves


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract card placements from match frames.")
    ap.add_argument("--frames", required=True, help="folder of ordered frames (and labels)")
    ap.add_argument("--source", choices=["labels", "model"], default="labels")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--fps", type=float, default=2.0, help="saved frames per second")
    ap.add_argument("--sample-step", type=int, default=15, help="game frames between saved frames")
    ap.add_argument("--out", help="output CSV (default: <frames>/moves.csv)")
    args = ap.parse_args()

    frame_dir = Path(args.frames)
    if args.source == "labels":
        frames = list(detections_from_labels(frame_dir, load_class_names(frame_dir.parent)))
    else:
        frames = list(detections_from_model(frame_dir, args.weights, args.imgsz))

    moves = extract_moves(frames)
    game_fps = args.fps * args.sample_step
    for m in moves:
        m["time_s"] = round(m["frame"] / game_fps, 1)

    out = Path(args.out) if args.out else frame_dir / "moves.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "time_s", "card", "side", "tile_x", "tile_y"])
        writer.writeheader()
        writer.writerows(moves)

    print(f"{len(frames)} frames -> {len(moves)} placements, saved {out}\n")
    for m in moves[:12]:
        print(f"  {m['time_s']:>5}s  {m['side']:>5}  {m['card']:<16} @ ({m['tile_x']},{m['tile_y']})")

    for side in ("ally", "enemy"):
        deck = Counter(m["card"] for m in moves if m["side"] == side).most_common(8)
        print(f"\n  {side} deck: " + ", ".join(c for c, _ in deck))


if __name__ == "__main__":
    main()
