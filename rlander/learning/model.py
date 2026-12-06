"""Spectrally normalised residual MLP (Neural-Lander style), in PyTorch.

Each Linear layer's weight is divided by its largest singular value (power iteration
while training, exact SVD at evaluation/export), then scaled by c = gamma^(1/L). ReLU is 1-Lipschitz,
so the whole network (in normalised units) satisfies

    || f(x1) - f(x2) || <= gamma || x1 - x2 ||.

In physical units the bound becomes gamma * max(y_scale) / min(x_scale), which
`lipschitz_bound_physical()` reports. That number is what a stability argument
(e.g. Neural-Lander's) needs, and it also bounds how fast the prediction can drift
when the input leaves the training distribution.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class SNLinear(nn.Module):
    """Linear layer whose weight is divided by its spectral norm.

    Training: one power iteration per step (as in torch's spectral_norm / SN-GAN).
    Eval:     exact largest singular value (SVD of a 32x32 matrix is free), so the
              exported weights satisfy ||W||_2 = 1 exactly and the bound is exact.
    """

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        lin = nn.Linear(n_in, n_out)
        self.weight = nn.Parameter(lin.weight.detach().clone())
        self.bias = nn.Parameter(lin.bias.detach().clone())
        u = torch.randn(n_out)
        self.register_buffer("u", u / u.norm())

    def sigma(self) -> torch.Tensor:
        W = self.weight
        if self.training:
            with torch.no_grad():
                v = W.t() @ self.u
                v = v / (v.norm() + 1e-12)
                u = W @ v
                u = u / (u.norm() + 1e-12)
                self.u.copy_(u)
            return (self.u @ W @ v).clamp(min=1e-6)
        return torch.linalg.matrix_norm(W, ord=2).clamp(min=1e-6)

    def normalized_weight(self) -> torch.Tensor:
        return self.weight / self.sigma()

    def forward(self, x):
        return x @ self.normalized_weight().t() + self.bias


class ResidualMLP(nn.Module):
    def __init__(self, n_in: int = 11, n_out: int = 3, hidden: int = 32, layers: int = 4, gamma: float = 8.0, use_sn: bool = True):
        super().__init__()
        dims = [n_in] + [hidden] * (layers - 1) + [n_out]
        self.layers = nn.ModuleList()
        for i in range(layers):
            self.layers.append(SNLinear(dims[i], dims[i + 1]) if use_sn else nn.Linear(dims[i], dims[i + 1]))
        self.gamma = gamma
        self.use_sn = use_sn
        self.c = gamma ** (1.0 / layers) if use_sn else 1.0
        self.register_buffer("x_mean", torch.zeros(n_in))
        self.register_buffer("x_scale", torch.ones(n_in))
        self.register_buffer("y_mean", torch.zeros(n_out))
        self.register_buffer("y_scale", torch.ones(n_out))

    def set_normalization(self, X: np.ndarray, Y: np.ndarray):
        xs = X.std(0)
        xs[xs < 1e-6] = 1.0
        ys = Y.std(0)
        ys[ys < 1e-6] = 1.0
        self.x_mean.copy_(torch.as_tensor(X.mean(0)))
        self.x_scale.copy_(torch.as_tensor(xs))
        self.y_mean.copy_(torch.zeros(Y.shape[1]))  # zero-mean output keeps f(0-effect) honest
        self.y_scale.copy_(torch.as_tensor(ys))

    def forward_normalized(self, xn: torch.Tensor) -> torch.Tensor:
        h = xn
        for i, layer in enumerate(self.layers):
            h = self.c * layer(h)
            if i < len(self.layers) - 1:
                h = torch.relu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.x_mean) / self.x_scale
        return self.forward_normalized(xn) * self.y_scale + self.y_mean

    def _w(self, layer):
        return layer.normalized_weight() if isinstance(layer, SNLinear) else layer.weight

    @torch.no_grad()
    def lipschitz_bound_normalized(self) -> float:
        """Product of the exact per-layer spectral norms (x c). Equals gamma with SN."""
        was = self.training
        self.eval()
        L = 1.0
        for layer in self.layers:
            L *= self.c * torch.linalg.matrix_norm(self._w(layer), ord=2).item()
        self.train(was)
        return L

    @torch.no_grad()
    def lipschitz_bound_height(self) -> float:
        """Bound on |d f / d h| in N per metre of height (input 0)."""
        return self.lipschitz_bound_normalized() * float(self.y_scale.max()) / float(self.x_scale[0])

    @torch.no_grad()
    def lipschitz_bound_physical(self) -> float:
        """Worst case over all inputs, in N per unit of the most tightly scaled input."""
        return self.lipschitz_bound_normalized() * float(self.y_scale.max()) / float(self.x_scale.min())

    @torch.no_grad()
    def effective_weights(self):
        """(W, b) per layer with spectral normalisation and c folded in (for numpy / C export)."""
        was = self.training
        self.eval()
        out = []
        for layer in self.layers:
            out.append(((self.c * self._w(layer)).cpu().numpy().astype(np.float32), (self.c * layer.bias).cpu().numpy().astype(np.float32)))
        self.train(was)
        return out
