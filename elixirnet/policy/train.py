"""Train the card and placement models on the replay dataset.

The card head is evaluated with top-1/top-3 accuracy; the placement head with
mean tile error against a per-card average-position baseline.

    python -m elixirnet.policy.train
"""
import numpy as np
import torch
import torch.nn as nn

from elixirnet.common import DECISION_DIR, GRID_H, GRID_W
from elixirnet.policy.model import (DEVICE, MLP, standardize, to_tensor, topk_accuracy,
                                    train_test_split)

EPOCHS = 60
BATCH_SIZE = 256


def tile_error(pred: np.ndarray, true: np.ndarray) -> float:
    dx = (pred[:, 0] - true[:, 0]) * GRID_W
    dy = (pred[:, 1] - true[:, 1]) * GRID_H
    return float(np.sqrt(dx ** 2 + dy ** 2).mean())


def fit(model, loss_fn, X, y, evaluate) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(X))
        for j in range(0, len(X), BATCH_SIZE):
            b = perm[j:j + BATCH_SIZE]
            opt.zero_grad()
            loss_fn(model(X[b]), y[b]).backward()
            opt.step()
        if epoch % 15 == 0:
            model.eval()
            with torch.no_grad():
                print(f"  epoch {epoch:2d}  {evaluate(model)}")


def main() -> None:
    d = np.load(DECISION_DIR / "replay_dataset.npz", allow_pickle=True)
    X, y_card, Y_pos, vocab = (d["X"].astype(np.float32), d["y_card"],
                               d["Y_pos"].astype(np.float32), d["vocab"])
    Xs, mean, std = standardize(X)
    (Xtr, Xte), (ctr, cte), (ptr, pte) = train_test_split(Xs, y_card, Y_pos)
    Xtr_t, Xte_t = to_tensor(Xtr), to_tensor(Xte)

    print(f"card head: {len(vocab)} cards, {len(X)} samples")
    card_model = MLP(X.shape[1], len(vocab)).to(DEVICE)
    cte_t = to_tensor(cte, long=True)

    def eval_card(m):
        logits = m(Xte_t)
        return f"top1 {topk_accuracy(logits, cte_t, 1):.2f}  top3 {topk_accuracy(logits, cte_t, 3):.2f}"

    fit(card_model, nn.CrossEntropyLoss(), Xtr_t, to_tensor(ctr, long=True), eval_card)
    print(f"  chance top1 {1 / len(vocab):.2f}")

    print("\nplacement head: mean tile error")
    card_mean = {c: ptr[ctr == c].mean(0) for c in np.unique(ctr)}
    baseline = np.array([card_mean.get(c, ptr.mean(0)) for c in cte])
    print(f"  per-card mean baseline {tile_error(baseline, pte):.2f}")

    pos_model = MLP(X.shape[1], 2).to(DEVICE)
    fit(pos_model, nn.MSELoss(), Xtr_t, to_tensor(ptr),
        lambda m: f"{tile_error(m(Xte_t).cpu().numpy(), pte):.2f}")

    out = DECISION_DIR / "policy.pt"
    torch.save({"card": card_model.state_dict(), "pos": pos_model.state_dict(),
                "mean": mean, "std": std, "vocab": vocab, "in_dim": X.shape[1]}, out)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
