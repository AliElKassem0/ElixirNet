"""Train the decision model: board state -> card a pro would play.

A small neural net (multi-layer perceptron) over the state vectors built by
build_dataset.py. This is imitation learning: it copies the bottom player's card
choices. Runs in seconds on the Mac GPU.

Usage (run from the ElixirNet folder, after build_dataset.py):
    python src/train_decision.py
Saves:
    data/decision/decision.pt   (model weights + feature scaler + card vocab)
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DEC = ROOT / "data" / "decision"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class MLP(nn.Module):
    def __init__(self, in_dim, n_cards):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, n_cards),
        )

    def forward(self, x):
        return self.net(x)


def main():
    d = np.load(DEC / "dataset.npz", allow_pickle=True)
    X, y, vocab = d["X"].astype(np.float32), d["y"], d["vocab"]

    # standardize features (mean 0, std 1) so training is stable
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mean) / std

    # shuffle and split 80/20
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Xs))
    Xs, y = Xs[idx], y[idx]
    n = int(len(Xs) * 0.8)
    Xtr = torch.tensor(Xs[:n]).to(DEVICE)
    ytr = torch.tensor(y[:n]).long().to(DEVICE)
    Xte = torch.tensor(Xs[n:]).to(DEVICE)
    yte = torch.tensor(y[n:]).long().to(DEVICE)

    model = MLP(X.shape[1], len(vocab)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_top3 = 0.0
    for epoch in range(1, 201):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xtr), ytr)
        loss.backward()
        opt.step()

        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                logits = model(Xte)
                top1 = (logits.argmax(1) == yte).float().mean().item()
                top3i = logits.topk(3, 1).indices
                top3 = (top3i == yte[:, None]).any(1).float().mean().item()
            best_top3 = max(best_top3, top3)
            print(f"epoch {epoch:3d}  loss {loss.item():.3f}  "
                  f"top1 {top1:.2f}  top3 {top3:.2f}")

    torch.save({"state": model.state_dict(), "mean": mean, "std": std,
                "vocab": vocab, "in_dim": X.shape[1]}, DEC / "decision.pt")
    print(f"\nbest top3 {best_top3:.2f}  (random {1/len(vocab):.2f})")
    print(f"Saved {DEC / 'decision.pt'}")


if __name__ == "__main__":
    main()
