"""Build the decision dataset from the KataCR expert replays.

Each replay stores, per timestep, the units on the board (class, position,
side), current elixir and hand, plus the bottom player's action (hand slot and
target tile).

Features: ally unit counts, enemy unit counts, hand multi-hot, elixir / 10,
enemy centroid, normalized time.
Targets: card id (classification) and placement (x / 18, y / 32).

    python -m elixirnet.policy.build_replay_dataset
"""
import lzma
from io import BytesIO
from pathlib import Path

import numpy as np

from elixirnet.common import DECISION_DIR, GRID_H, GRID_W, REPLAY_DATASET

N_UNIT = 155
N_CARD = 200
MIN_CARD_COUNT = 20


def load_trajectory(path: Path) -> dict:
    if path.suffix == ".xz":
        with lzma.open(path) as fh:
            return np.load(BytesIO(fh.read()), allow_pickle=True).item()
    return np.load(path, allow_pickle=True).item()


def state_features(step: dict, t_norm: float) -> np.ndarray:
    ally, enemy = np.zeros(N_UNIT), np.zeros(N_UNIT)
    ex = ey = en = 0.0
    for u in step["unit_infos"]:
        if u.get("cls") is None or u.get("xy") is None:
            continue
        c = int(u["cls"])
        if c >= N_UNIT:
            continue
        if int(u["bel"]) == 0:
            ally[c] += 1
        else:
            enemy[c] += 1
            ex += float(u["xy"][0])
            ey += float(u["xy"][1])
            en += 1

    hand = np.zeros(N_CARD)
    for cid in step.get("cards", []):
        if 0 <= int(cid) < N_CARD:
            hand[int(cid)] = 1.0

    elixir = float(step.get("elixir") or 0) / 10.0
    enemy_cx = (ex / en) / GRID_W if en else 0.5
    enemy_cy = (ey / en) / GRID_H if en else 0.5
    return np.concatenate([ally, enemy, hand, [elixir, enemy_cx, enemy_cy, t_norm]])


def placements(traj: dict):
    """Yield (features, card_id, x, y) for every card the bottom player played."""
    state, action = traj["state"], traj["action"]
    tmax = max((s.get("time", 0) for s in state), default=1) or 1
    for i, act in enumerate(action):
        slot = int(act.get("card_id", 0))
        xy = act.get("xy")
        if slot == 0 or xy is None or i >= len(state):
            continue
        hand = state[i].get("cards", [])
        if not (1 <= slot <= len(hand)) or hand[slot - 1] is None:
            continue
        card = int(hand[slot - 1])
        if card == 0:
            continue
        t_norm = state[i].get("time", 0) / tmax
        yield state_features(state[i], t_norm), card, float(xy[0]) / GRID_W, float(xy[1]) / GRID_H


def main() -> None:
    files = sorted(REPLAY_DATASET.rglob("*.npy.xz")) + sorted(REPLAY_DATASET.rglob("*.npy"))
    if not files:
        print(f"No replays under {REPLAY_DATASET}")
        return

    feats, card_ids, pos = [], [], []
    for f in files:
        try:
            traj = load_trajectory(f)
        except Exception as e:
            print(f"skipping {f.name}: {e}")
            continue
        for x, card, px, py in placements(traj):
            feats.append(x)
            card_ids.append(card)
            pos.append((px, py))

    X = np.array(feats, dtype=np.float32)
    card_ids = np.array(card_ids)
    Y = np.array(pos, dtype=np.float32)

    uniq, counts = np.unique(card_ids, return_counts=True)
    vocab = uniq[counts >= MIN_CARD_COUNT]
    vidx = {c: i for i, c in enumerate(vocab)}
    keep = np.array([c in vidx for c in card_ids])
    X, Y = X[keep], Y[keep]
    y_card = np.array([vidx[c] for c in card_ids[keep]])

    DECISION_DIR.mkdir(parents=True, exist_ok=True)
    out = DECISION_DIR / "replay_dataset.npz"
    np.savez(out, X=X, y_card=y_card, Y_pos=Y, vocab=vocab, n_card=N_CARD, n_unit=N_UNIT)
    print(f"{len(files)} replays -> {len(X)} placements")
    print(f"feature dim {X.shape[1]}, {len(vocab)} cards")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
