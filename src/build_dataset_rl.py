"""Build decision-model training data from the KataCR expert replay dataset.

Each replay is a full trajectory: per-timestep board state (units with position +
side, elixir, and the current hand) plus the action the bottom player took
(card_id + xy). This is the real data source: ~347 matches, and it carries the two
features the label-based version was missing — elixir and hand.

State features per placement:
    ally_count[0..U], enemy_count[0..U],         # units on each side
    elixir / 10,                                 # current elixir
    hand multi-hot[0..C],                        # which cards are in hand
    time_norm, enemy_cx, enemy_cy
Labels:
    card  = card_id played   (classification)
    pos   = (x/18, y/32)      (regression)

Usage (from the ElixirNet folder, after cloning the replay dataset into data/):
    python src/build_dataset_rl.py
Writes:
    data/decision/rl_dataset.npz
"""
import lzma
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPLAY = ROOT / "data" / "Clash-Royale-Replay-Dataset"
OUT = ROOT / "data" / "decision"

N_UNIT = 155      # unit class ids 0..154 (from the detection label list)
GRID_W, GRID_H = 18, 32


def load_trajectory(path: Path):
    """Load one .npy or .npy.xz replay into its dict."""
    if path.suffix == ".xz":
        with lzma.open(path) as fh:
            return np.load(BytesIO(fh.read()), allow_pickle=True).item()
    return np.load(path, allow_pickle=True).item()


def build_sample(step, n_card):
    """One board state -> fixed-length feature vector."""
    ally = np.zeros(N_UNIT)
    enemy = np.zeros(N_UNIT)
    ex = ey = en = 0.0
    for u in step["unit_infos"]:
        if u.get("cls") is None or u.get("xy") is None:
            continue
        c = int(u["cls"])
        if c >= N_UNIT:
            continue
        x, y = float(u["xy"][0]), float(u["xy"][1])
        if int(u["bel"]) == 0:          # bel 0 = bottom = you
            ally[c] += 1
        else:
            enemy[c] += 1
            ex += x; ey += y; en += 1
    hand = np.zeros(n_card)
    for cid in step.get("cards", []):
        if 0 <= int(cid) < n_card:
            hand[int(cid)] = 1.0
    elixir = float(step.get("elixir") or 0) / 10.0
    enemy_cx = (ex / en) / GRID_W if en else 0.5
    enemy_cy = (ey / en) / GRID_H if en else 0.5
    return ally, enemy, hand, elixir, enemy_cx, enemy_cy


def main():
    files = sorted(REPLAY.rglob("*.npy.xz")) + sorted(REPLAY.rglob("*.npy"))
    if not files:
        print(f"No replays under {REPLAY}. Clone the replay dataset into data/ first.")
        return

    n_card = 200   # card id space; hand/card_id ids fit well under this
    rows = []      # (ally, enemy, hand, elixir, ecx, ecy, time_norm, card_id, x, y)
    for f in files:
        try:
            traj = load_trajectory(f)
        except Exception as e:
            print(f"skip {f.name}: {e}")
            continue
        state, action = traj["state"], traj["action"]
        tmax = max((s.get("time", 0) for s in state), default=1) or 1
        for i, act in enumerate(action):
            cid = int(act.get("card_id", 0))   # 1..4 = which hand slot was played
            xy = act.get("xy")
            if cid == 0 or xy is None or i >= len(state):
                continue
            # the real card = the identity sitting in that hand slot
            hand_list = state[i].get("cards", [])
            if not (1 <= cid <= len(hand_list)) or hand_list[cid - 1] is None:
                continue
            card = int(hand_list[cid - 1])
            if card == 0:                       # 0 = empty/placeholder, skip
                continue
            ally, enemy, hand, elixir, ecx, ecy = build_sample(state[i], n_card)
            t_norm = state[i].get("time", 0) / tmax
            rows.append((ally, enemy, hand, elixir, ecx, ecy, t_norm,
                         card, float(xy[0]) / GRID_W, float(xy[1]) / GRID_H))

    # assemble arrays
    X = np.array([np.concatenate([a, e, h, [el, cx, cy, tn]])
                  for (a, e, h, el, cx, cy, tn, _, _, _) in rows], dtype=np.float32)
    card_ids = np.array([r[7] for r in rows])
    Y = np.array([[r[8], r[9]] for r in rows], dtype=np.float32)

    # card vocabulary: card_ids that occur enough to learn
    uniq, counts = np.unique(card_ids, return_counts=True)
    vocab = uniq[counts >= 20]
    vidx = {c: i for i, c in enumerate(vocab)}
    keep = np.array([c in vidx for c in card_ids])
    X, Y = X[keep], Y[keep]
    y_card = np.array([vidx[c] for c in card_ids[keep]])

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "rl_dataset.npz", X=X, y_card=y_card, Y_pos=Y,
             vocab=vocab, n_card=n_card, n_unit=N_UNIT)
    print(f"{len(files)} replays -> {len(X)} placements")
    print(f"feature dim {X.shape[1]}, cards to predict {len(vocab)}")
    print(f"Saved {OUT / 'rl_dataset.npz'}")


if __name__ == "__main__":
    main()
