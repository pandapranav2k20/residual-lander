"""Training loop for the residual MLP (PyTorch, CPU is plenty)."""

from __future__ import annotations

import numpy as np
import torch

from .model import ResidualMLP


def split_by_group(group: np.ndarray, val_frac: float = 0.2, seed: int = 0):
    """Train/validation split by flight, never by sample (near-identical samples leak)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(group)
    rng.shuffle(ids)
    n_val = max(1, int(round(val_frac * len(ids))))
    val_ids = set(ids[:n_val].tolist())
    val = np.array([g in val_ids for g in group])
    return ~val, val


def train_residual(
    X: np.ndarray,
    Y: np.ndarray,
    group: np.ndarray,
    hidden: int = 32,
    layers: int = 4,
    gamma: float = 8.0,
    use_sn: bool = True,
    epochs: int = 120,
    batch: int = 1024,
    lr: float = 3e-3,
    weight_decay: float = 1e-5,
    seed: int = 0,
    verbose: bool = True,
):
    torch.manual_seed(seed)
    tr, va = split_by_group(group, seed=seed)
    model = ResidualMLP(X.shape[1], Y.shape[1], hidden, layers, gamma, use_sn)
    model.set_normalization(X[tr], Y[tr])

    Xt = torch.as_tensor(X[tr])
    Yt = torch.as_tensor(Y[tr])
    Xv = torch.as_tensor(X[va])
    Yv = torch.as_tensor(Y[va])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ys = model.y_scale
    hist = {"train": [], "val": []}
    best = (np.inf, None)
    n = len(Xt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            pred = model(Xt[idx])
            loss = torch.mean(((pred - Yt[idx]) / ys) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xv)
            vl = torch.mean(((pv - Yv) / ys) ** 2).item()
            vz = torch.sqrt(torch.mean((pv[:, 2] - Yv[:, 2]) ** 2)).item()
        hist["train"].append(tot / n)
        hist["val"].append(vl)
        hist.setdefault("val_z_rmse", []).append(vz)
        # Select on the vertical force: x/y labels are dominated by per-flight accelerometer
        # bias that no input can predict, so the full loss has a floor that hides progress.
        if vz < best[0]:
            best = (vz, {k: v.clone() for k, v in model.state_dict().items()})
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"epoch {ep:4d}  train {tot / n:.4f}  val {vl:.4f}  val f_z RMSE {vz:.3f} N")
    model.load_state_dict(best[1])
    model.eval()
    return model, hist, (tr, va)
