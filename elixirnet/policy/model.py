import numpy as np
import torch
import torch.nn as nn

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden=(256, 128), dropout: float = 0.3):
        super().__init__()
        layers, prev = [], in_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def standardize(X: np.ndarray):
    mean, std = X.mean(0), X.std(0) + 1e-6
    return (X - mean) / std, mean, std


def train_test_split(X, *ys, frac: float = 0.8, seed: int = 0):
    """Shuffle once and split X and every array in ys with the same indices."""
    idx = np.random.default_rng(seed).permutation(len(X))
    n = int(len(X) * frac)
    tr, te = idx[:n], idx[n:]
    return [(a[tr], a[te]) for a in (X, *ys)]


def topk_accuracy(logits: torch.Tensor, target: torch.Tensor, k: int) -> float:
    return (logits.topk(k, 1).indices == target[:, None]).any(1).float().mean().item()


def to_tensor(a: np.ndarray, long: bool = False) -> torch.Tensor:
    t = torch.tensor(a)
    return (t.long() if long else t).to(DEVICE)
