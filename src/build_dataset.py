"""Turn extracted moves into (board state -> card played) training pairs.

For every card the bottom player (you) places, we record what the board looked
like just before: how many of each unit type were on your side and the enemy's.
That pair is one training example for the decision model.

State vector (per example):
    [ ally_count[class0..N], enemy_count[class0..N], time_norm, enemy_cx, enemy_cy ]
Label:
    the card that was played (index into a deck vocabulary we build here)

Usage (run from the ElixirNet folder):
    python src/build_dataset.py
Writes:
    data/decision/dataset.npz   (X, y, feature_dim, card vocabulary)
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from extract_moves import (detections_from_labels, extract_moves, frame_index,
                           load_names, is_unit)

ROOT = SRC.parent
DATA = ROOT / "data" / "Clash-Royale-Detection-Dataset" / "images" / "part2"
OUT = ROOT / "data" / "decision"


def match_folders():
    """Every folder that holds an ordered run of labelled frames."""
    for d in sorted(DATA.rglob("*")):
        if d.is_dir() and list(d.glob("*.txt")):
            yield d


def state_vector(dets, n_classes, cls_index, t_norm):
    """dets: [(name, x, y), ...] -> one fixed-length feature vector."""
    ally = np.zeros(n_classes)
    enemy = np.zeros(n_classes)
    ex, ey, en = 0.0, 0.0, 0
    for name, x, y in dets:
        ci = cls_index[name]
        if y > 0.5:            # bottom half = your side
            ally[ci] += 1
        else:
            enemy[ci] += 1
            ex += x; ey += y; en += 1
    enemy_cx = ex / en if en else 0.5
    enemy_cy = ey / en if en else 0.5
    return np.concatenate([ally, enemy, [t_norm, enemy_cx, enemy_cy]])


def main():
    names = load_names(DATA)                       # id -> name
    unit_names = sorted({n for n in names.values() if is_unit(n)})
    cls_index = {n: i for i, n in enumerate(unit_names)}
    n_classes = len(unit_names)

    X, y_card = [], []
    match_count = 0
    for folder in match_folders():
        frames = list(detections_from_labels(folder, names))
        if len(frames) < 10:
            continue
        match_count += 1
        # map each frame index to its detections, and keep order
        by_idx = {idx: dets for idx, dets in frames}
        order = [idx for idx, _ in frames]
        pos = {idx: i for i, idx in enumerate(order)}
        last_idx = order[-1]

        moves = extract_moves(frames)
        for m in moves:
            if m["side"] != "ally":                # imitate the bottom player only
                continue
            i = pos[m["frame"]]
            if i == 0:
                continue
            prev_idx = order[i - 1]                 # board state just before the move
            t_norm = m["frame"] / last_idx if last_idx else 0.0
            X.append(state_vector(by_idx[prev_idx], n_classes, cls_index, t_norm))
            y_card.append(m["card"])

    # build the deck vocabulary from cards actually played, and drop ultra-rare ones
    counts = Counter(y_card)
    vocab = [c for c, n in counts.most_common() if n >= 5]
    vidx = {c: i for i, c in enumerate(vocab)}
    keep = [i for i, c in enumerate(y_card) if c in vidx]

    X = np.array(X)[keep]
    y = np.array([vidx[y_card[i]] for i in keep])

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "dataset.npz", X=X, y=y, vocab=np.array(vocab),
             unit_names=np.array(unit_names))

    print(f"{match_count} matches -> {len(X)} training pairs")
    print(f"feature dim: {X.shape[1]}, cards to predict: {len(vocab)}")
    print("most-played cards:", ", ".join(vocab[:10]))
    print(f"Saved {OUT / 'dataset.npz'}")


if __name__ == "__main__":
    main()
