"""Train the decision models on the expert-replay dataset (with elixir + hand).

Two heads, trained separately:
  card head     : board+elixir+hand -> which card to play   (top-1 / top-3)
  position head : board+elixir+hand -> where to place (x,y)  (mean tile error)

Compare against the same baselines as before so the gain from real data + the
elixir/hand features is visible.

Usage (from the ElixirNet folder, after build_dataset_rl.py):
    python src/train_rl.py
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DEC = ROOT / "data" / "decision"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
GRID_W, GRID_H = 18, 32


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def split(X, *ys, frac=0.8, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n = int(len(X) * frac)
    tr, te = idx[:n], idx[n:]
    out = [(X[tr], X[te])]
    for y in ys:
        out.append((y[tr], y[te]))
    return out


def main():
    d = np.load(DEC / "rl_dataset.npz", allow_pickle=True)
    X, y_card, Y_pos, vocab = (d["X"].astype(np.float32), d["y_card"],
                               d["Y_pos"].astype(np.float32), d["vocab"])
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mean) / std
    (Xtr, Xte), (ctr, cte), (ptr, pte) = split(Xs, y_card, Y_pos)

    tX = lambda a: torch.tensor(a).to(DEV)
    Xtr_t, Xte_t = tX(Xtr), tX(Xte)

    # --- card head -----------------------------------------------------------
    print(f"=== card head ({len(vocab)} cards, {len(X)} samples) ===")
    model = MLP(X.shape[1], len(vocab)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    ytr_t, yte_t = torch.tensor(ctr).long().to(DEV), torch.tensor(cte).long().to(DEV)
    bs = 256
    for epoch in range(1, 61):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for j in range(0, len(Xtr_t), bs):
            b = perm[j:j + bs]
            opt.zero_grad()
            lossf(model(Xtr_t[b]), ytr_t[b]).backward()
            opt.step()
        if epoch % 15 == 0:
            model.eval()
            with torch.no_grad():
                lg = model(Xte_t)
                top1 = (lg.argmax(1) == yte_t).float().mean().item()
                top3 = (lg.topk(3, 1).indices == yte_t[:, None]).any(1).float().mean().item()
            print(f"  epoch {epoch:2d}  top1 {top1:.2f}  top3 {top3:.2f}")
    print(f"  random top1 = {1/len(vocab):.2f}")

    # --- position head -------------------------------------------------------
    print("\n=== position head (mean tile error, lower=better) ===")
    # baseline: per-card average position from the training split
    cmean = {}
    for c in np.unique(ctr):
        cmean[c] = ptr[ctr == c].mean(0)
    glob = ptr.mean(0)
    baseP = np.array([cmean.get(c, glob) for c in cte])
    def tile_err(pred, true):
        dx = (pred[:, 0] - true[:, 0]) * GRID_W
        dy = (pred[:, 1] - true[:, 1]) * GRID_H
        return float(np.sqrt(dx ** 2 + dy ** 2).mean())
    print(f"  per-card-mean baseline: {tile_err(baseP, pte):.2f} tiles")

    posm = MLP(X.shape[1], 2).to(DEV)
    opt = torch.optim.Adam(posm.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    ptr_t, pte_t = tX(ptr), tX(pte)
    for epoch in range(1, 61):
        posm.train()
        perm = torch.randperm(len(Xtr_t))
        for j in range(0, len(Xtr_t), bs):
            b = perm[j:j + bs]
            opt.zero_grad()
            lossf(posm(Xtr_t[b]), ptr_t[b]).backward()
            opt.step()
        if epoch % 15 == 0:
            posm.eval()
            with torch.no_grad():
                pred = posm(Xte_t).cpu().numpy()
            print(f"  epoch {epoch:2d}  model: {tile_err(pred, pte):.2f} tiles")

    torch.save({"card": model.state_dict(), "pos": posm.state_dict(),
                "mean": mean, "std": std, "vocab": vocab, "in_dim": X.shape[1]},
               DEC / "decision_rl.pt")
    print(f"\nSaved {DEC / 'decision_rl.pt'}")


if __name__ == "__main__":
    main()
