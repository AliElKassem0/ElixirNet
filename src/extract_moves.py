"""Watch a sequence of match frames and write down every card placement.

A "move" = a card a player dropped on the field. We spot it by watching for a
unit that newly APPEARS where its kind wasn't a moment ago. Troops that spawn in
groups (Skeletons, Barbarians) are merged into one placement.

The detections can come from two places:
  --source labels   read the ground-truth .txt files (for testing the logic)
  --source model    run your trained YOLO detector on each frame (real use)

Usage (run from the ElixirNet folder):
    # test on a KataCR episode folder using its labels
    python src/extract_moves.py --frames data/Clash-Royale-Detection-Dataset/images/part2/OYASSU_20210528_episodes/1 --source labels

    # real use on your own frames with the trained detector
    python src/extract_moves.py --frames data/frames/my_replay --source model --weights runs/detect/cr_v1/weights/best.pt

Output: a moves.csv next to the frames, one row per placement:
    frame, time_s, card, side, tile_x, tile_y
"""
import argparse
import csv
import re
from pathlib import Path

# --- the arena grid -------------------------------------------------------
# Clash Royale's field is 18 tiles wide and 32 tall. The frames are already
# cropped to the arena, so we map the normalized box center straight onto it.
GRID_W, GRID_H = 18, 32

# --- which detections are NOT playable units (towers + on-screen HUD) ------
SKIP_EXACT = {"clock", "emote", "text", "elixir", "selected",
              "evolution-symbol", "bar", "bar-level", "dirt"}


def is_unit(name: str) -> bool:
    if name in SKIP_EXACT:
        return False
    if "tower" in name or "-bar" in name:  # king-tower, tower-bar, skeleton-king-bar...
        return False
    return True


# --- reading detections per frame -----------------------------------------
def frame_index(path: Path) -> int:
    """00345.jpg -> 345, so frames sort in real time order."""
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else 0


def load_names(root: Path) -> dict[int, str]:
    """Read '  37: knight' lines from whichever yaml we can find."""
    for cand in [root / "cr.yaml",
                 root / "ClashRoyale_detection.yaml",
                 Path(__file__).resolve().parent.parent / "data" / "yolo" / "cr.yaml"]:
        if cand.exists():
            names = {}
            for line in cand.read_text().splitlines():
                m = re.match(r"\s+(\d+):\s*(\S+)", line)
                if m and not m.group(2).startswith("pad"):
                    names[int(m.group(1))] = m.group(2)
            if names:
                return names
    raise FileNotFoundError("No class-name yaml found (cr.yaml).")


def detections_from_labels(frame_dir: Path, names: dict[int, str]):
    """Yield (frame_idx, [(name, x, y), ...]) from the .txt label files."""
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


def detections_from_model(frame_dir: Path, names: dict[int, str], weights: str, imgsz: int):
    """Yield (frame_idx, [(name, x, y), ...]) by running YOLO on each frame."""
    from ultralytics import YOLO  # imported here so testing with labels needs no torch
    model = YOLO(weights)
    imgs = sorted([p for p in frame_dir.iterdir()
                   if p.suffix.lower() in {".jpg", ".png"}], key=frame_index)
    for img in imgs:
        res = model(str(img), imgsz=imgsz, verbose=False)[0]
        W, H = res.orig_shape[1], res.orig_shape[0]
        dets = []
        for b in res.boxes:
            name = names.get(int(b.cls))
            if name and is_unit(name):
                x = float(b.xywh[0][0]) / W
                y = float(b.xywh[0][1]) / H
                dets.append((name, x, y))
        yield frame_index(img), dets


# --- turning appearances into moves ---------------------------------------
def dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def extract_moves(frames, lookback=3, radius=0.10, merge_frames=6):
    """frames: iterable of (frame_idx, [(name, x, y), ...]) in time order.

    A detection is a NEW appearance if the same class wasn't seen within `radius`
    in the last `lookback` frames. New appearances of one class close together in
    space and time are merged into a single placement (group spawns, spawn jitter).
    """
    history = []          # recent frames (sampled): list of [(name, x, y), ...]
    recent_events = []    # (name, seq) of cards logged in the last few sampled frames
    moves = []

    # seq counts sampled frames (0,1,2,...); idx is the game-frame number for output.
    for seq, (idx, dets) in enumerate(frames):
        for name, x, y in dets:
            # seen recently nearby? then it's the same unit continuing, not a move
            seen = any(n == name and dist((x, y), (hx, hy)) < radius
                       for frame in history for (n, hx, hy) in frame)
            if seen:
                continue
            # one card can spawn a group (Skeletons x4, Royal Recruits x6) or a
            # spell can streak across several frames, so the same class reappearing
            # within the merge window counts as the same placement, wherever it lands
            if any(n == name and seq - s <= merge_frames for (n, s) in recent_events):
                continue

            side = "ally" if y > 0.5 else "enemy"   # bottom half = you
            moves.append({
                "frame": idx,
                "card": name,
                "side": side,
                "tile_x": round(x * GRID_W),
                "tile_y": round(y * GRID_H),
            })
            recent_events.append((name, seq))

        history.append(list(dets))
        history = history[-lookback:]
        recent_events = [e for e in recent_events if seq - e[1] <= merge_frames]

    return moves


def main():
    ap = argparse.ArgumentParser(description="Extract card placements from match frames.")
    ap.add_argument("--frames", required=True, help="folder of ordered frames (and labels)")
    ap.add_argument("--source", choices=["labels", "model"], default="labels")
    ap.add_argument("--weights", default="runs/detect/cr_v1/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--fps", type=float, default=2.0, help="frames kept per second (for time_s)")
    ap.add_argument("--sample-step", type=int, default=15, help="game-frames between saved frames")
    args = ap.parse_args()

    frame_dir = Path(args.frames)
    names = load_names(frame_dir.parent)  # yaml often sits one level up

    if args.source == "labels":
        frames = list(detections_from_labels(frame_dir, names))
    else:
        frames = list(detections_from_model(frame_dir, names, args.weights, args.imgsz))

    moves = extract_moves(frames)

    # frame_idx counts game-frames; divide by (sample_step * fps) ... simpler:
    # time = frame_idx / game_fps, and game_fps = fps * sample_step
    game_fps = args.fps * args.sample_step
    for m in moves:
        m["time_s"] = round(m["frame"] / game_fps, 1)

    out = frame_dir / "moves.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "time_s", "card", "side", "tile_x", "tile_y"])
        w.writeheader()
        w.writerows(moves)

    print(f"{len(frames)} frames -> {len(moves)} placements")
    print(f"Saved {out}\n")
    for m in moves[:12]:
        print(f"  {m['time_s']:>5}s  {m['side']:>5}  {m['card']:<16} @ ({m['tile_x']},{m['tile_y']})")

    # the ~8 most-played cards per side ≈ that player's deck (a nice sanity check)
    from collections import Counter
    for side in ("ally", "enemy"):
        deck = Counter(m["card"] for m in moves if m["side"] == side).most_common(8)
        print(f"\n  {side} deck (guessed): " + ", ".join(c for c, _ in deck))


if __name__ == "__main__":
    main()
