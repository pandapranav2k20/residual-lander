#!/usr/bin/env python3
"""Train the spectrally normalised residual MLP in PyTorch and export it.

    python scripts/train_residual.py --data data/ge_dataset.npz --out models/residual

Writes:
    models/residual.pt            PyTorch state dict (+ normalisation buffers)
    models/residual.npz           float32 weights for the simulator / numpy inference
    firmware/residual_mlp_weights.h   C header for the STM32 (Cortex-M55, float32)
    docs/img/residual_fit.png     prediction vs truth by height
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rlander.learning import NumpyResidual, export_c_header, save_numpy_residual
from rlander.learning.train import train_residual
from rlander.params import load_config


def band_rmse(pred, Y, clr, edges=(0.0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 2.0)):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (clr >= lo) & (clr < hi)
        if m.sum() < 10:
            continue
        rows.append(
            dict(
                band=f"{lo:.2f}-{hi:.2f}",
                n=int(m.sum()),
                rmse_zero=float(np.sqrt(np.mean(Y[m, 2] ** 2))),
                rmse_model=float(np.sqrt(np.mean((pred[m, 2] - Y[m, 2]) ** 2))),
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ge_dataset.npz")
    ap.add_argument("--out", default="models/residual")
    ap.add_argument("--gamma", type=float, default=8.0)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no-sn", action="store_true")
    ap.add_argument("--header", default="firmware/residual_mlp_weights.h")
    ap.add_argument("--plot", default="docs/img/residual_fit.png", help="empty string to skip")
    a = ap.parse_args()

    d = np.load(a.data)
    X, Y, group, clr = d["X"], d["Y"], d["group"], d["clearance"]
    print(f"{len(X)} samples from {len(np.unique(group))} flights")
    model, hist, (tr, va) = train_residual(X, Y, group, a.hidden, a.layers, a.gamma, not a.no_sn, a.epochs)

    with torch.no_grad():
        pred = model(torch.as_tensor(X)).numpy()
    rows = band_rmse(pred[va], Y[va], clr[va])
    print("\nValidation (held-out flights), vertical residual force [N]:")
    print(f"{'clearance m':>12} {'n':>7} {'RMSE no model':>14} {'RMSE MLP':>9}")
    for r in rows:
        print(f"{r['band']:>12} {r['n']:>7} {r['rmse_zero']:>14.3f} {r['rmse_model']:>9.3f}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    np_model = NumpyResidual.from_torch(model)
    err = np.abs(np_model(X[:2000]) - pred[:2000]).max()
    print(f"\nnumpy vs torch max abs diff: {err:.2e} N ; parameters: {np_model.n_params}")
    lip = model.lipschitz_bound_physical()
    save_numpy_residual(np_model, out.with_suffix(".npz"), gamma=a.gamma, lipschitz_physical=lip)
    export_c_header(np_model, a.header)
    summary = dict(
        samples=int(len(X)),
        flights=int(len(np.unique(group))),
        gamma=a.gamma,
        spectral_norm=not a.no_sn,
        lipschitz_bound_normalized=model.lipschitz_bound_normalized(),
        lipschitz_bound_physical=lip,
        lipschitz_bound_height_N_per_m=model.lipschitz_bound_height(),
        val_z_rmse=float(min(hist["val_z_rmse"])),
        params=np_model.n_params,
        val_bands=rows,
        final_val_loss=float(min(hist["val"])),
    )
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"Lipschitz bound: {summary['lipschitz_bound_normalized']:.3f} (normalised units, = gamma); |df/dh| <= {summary['lipschitz_bound_height_N_per_m']:.1f} N/m")
    print(f"saved {out}.pt/.npz/.json and {a.header}")

    if not a.plot:
        return
    try:
        from rlander.viz.plots import plot_residual_fit

        cfg = load_config()
        plot_residual_fit(X[va], Y[va], pred[va], d["Y_true"][va], clr[va], hist, cfg, a.plot)
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)


if __name__ == "__main__":
    main()
