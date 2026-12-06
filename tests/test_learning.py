import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from rlander.learning import NumpyResidual, ResidualMLP, export_c_header
from rlander.learning.train import split_by_group, train_residual

ROOT = Path(__file__).resolve().parents[1]


def _toy_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 11)).astype(np.float32)
    X[:, 0] = rng.uniform(0.1, 2.0, n)
    Y = np.zeros((n, 3), np.float32)
    Y[:, 2] = 2.0 / (1 + 10 * X[:, 0]) - 0.3 * X[:, 3]
    group = np.repeat(np.arange(20), n // 20)
    return X, Y, group


def test_spectral_norm_bounds_lipschitz():
    X, Y, g = _toy_data()
    model, _, _ = train_residual(X, Y, g, epochs=15, gamma=4.0, verbose=False)
    assert model.lipschitz_bound_normalized() <= 4.0 * 1.05
    # empirical check on random pairs (normalised units)
    with torch.no_grad():
        a = torch.randn(2000, 11)
        b = a + 0.05 * torch.randn(2000, 11)
        fa, fb = model.forward_normalized(a), model.forward_normalized(b)
        ratio = (fa - fb).norm(dim=1) / (a - b).norm(dim=1)
    assert ratio.max().item() <= model.lipschitz_bound_normalized() + 1e-4


def test_split_is_by_flight():
    g = np.repeat(np.arange(10), 50)
    tr, va = split_by_group(g)
    assert set(g[tr]).isdisjoint(set(g[va]))


def test_numpy_matches_torch():
    X, Y, g = _toy_data(1000)
    model = ResidualMLP(gamma=6.0)
    model.set_normalization(X, Y)
    model.eval()
    with torch.no_grad():
        ref = model(torch.as_tensor(X)).numpy()
    np_model = NumpyResidual.from_torch(model)
    assert np.allclose(np_model(X), ref, atol=1e-5)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not available")
def test_c_firmware_matches_numpy(tmp_path):
    X, Y, g = _toy_data(500)
    model = ResidualMLP(gamma=6.0)
    model.set_normalization(X, Y)
    model.eval()
    np_model = NumpyResidual.from_torch(model)
    hdr = tmp_path / "residual_mlp_weights.h"
    export_c_header(np_model, hdr)
    exe = tmp_path / "mlp"
    fw = ROOT / "firmware"
    # copy the sources next to the test header: #include "..." searches the source's own dir first
    for f in ("residual_mlp.c", "residual_mlp.h", "test_residual_mlp.c"):
        shutil.copy(fw / f, tmp_path / f)
    subprocess.run(["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", str(tmp_path / "residual_mlp.c"), str(tmp_path / "test_residual_mlp.c"), "-lm", "-o", str(exe)], check=True)
    inp = "\n".join(" ".join(f"{v:.8e}" for v in row) for row in X[:200])
    out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout
    c_out = np.array([[float(v) for v in line.split()] for line in out.strip().splitlines()])
    assert np.allclose(c_out, np_model(X[:200]), atol=1e-4)
