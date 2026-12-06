#!/usr/bin/env python3
"""Generate synthetic 64x64 pad views and train the two-head MarkerNet (PyTorch).

    python scripts/train_vision.py --n 24000 --epochs 10 --out models/marker_net.pt

Also exports ONNX (input uint8 [1,1,64,64]) for ST Edge AI Core if the `onnx` package
is installed; quantise to int8 there (or via onnx2tf -> TFLite) for the Neural-ART NPU.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rlander.vision import CameraModel, MarkerNet, render_view, sample_training_pose


def _gen(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    cam = CameraModel()
    X = np.empty((n, 64, 64), np.uint8)
    Y = np.empty((n, 4), np.float32)
    for i in range(n):
        p, q = sample_training_pose(rng)
        img, lab = render_view(p, q, cam, rng)
        X[i] = img
        Y[i] = [lab["present"], lab["u"], lab["v"], lab["s"]]
    return X, Y


def make_dataset(n, seed, workers=2):
    chunks = [(seed + i, n // workers) for i in range(workers)]
    with Pool(workers) as pool:
        parts = pool.map(_gen, chunks)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def evaluate(model, X, Y):
    model.eval()
    with torch.no_grad():
        logits, pos = model(torch.as_tensor(X)[:, None])
    prob = torch.softmax(logits, 1)[:, 1].numpy()
    pred = prob > 0.8
    pos = pos.numpy()
    present = Y[:, 0] > 0.5
    tp = (pred & present).sum()
    precision = tp / max(pred.sum(), 1)
    recall = tp / max(present.sum(), 1)
    m = pred & present
    px_err = np.abs(pos[m, :2] - Y[m, 1:3]) * 32  # in 64-px image pixels
    return dict(precision=float(precision), recall=float(recall), center_err_px_median=float(np.median(px_err)), center_err_px_p95=float(np.percentile(px_err, 95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default="models/marker_net.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    X, Y = make_dataset(a.n, 0)
    Xv, Yv = make_dataset(a.n_val, 10_000)  # different seeds = different scenes
    print(f"rendered {len(X) + len(Xv)} images in {time.time() - t0:.0f}s ({Y[:, 0].mean():.0%} with marker)")

    model = MarkerNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.epochs * (len(X) // 128 + 1))
    Xt, Yt = torch.as_tensor(X)[:, None], torch.as_tensor(Y)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), 128):
            idx = perm[i : i + 128]
            xb, yb = Xt[idx], Yt[idx]
            if torch.rand(1).item() < 0.5:  # flip augmentation (labels flip with it)
                xb = torch.flip(xb, dims=[3])
                yb = yb.clone()
                yb[:, 1] = -yb[:, 1]
            logits, pos = model(xb)
            present = yb[:, 0]
            loss_cls = F.cross_entropy(logits, present.long())
            loss_pos = (F.smooth_l1_loss(pos, yb[:, 1:], reduction="none").sum(1) * present).sum() / present.sum().clamp(min=1)
            loss = loss_cls + 4.0 * loss_pos
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        print(f"epoch {ep}  loss {tot / len(Xt):.4f}  val {evaluate(model, Xv, Yv)}")

    res = evaluate(model, Xv, Yv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out)
    n_params = sum(p.numel() for p in model.parameters())
    res.update(params=int(n_params), train_images=int(len(X)), val_images=int(len(Xv)))
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=2))
    print(f"held-out: {res}")
    try:
        import onnx  # noqa: F401

        model.eval()
        torch.onnx.export(model, torch.zeros(1, 1, 64, 64, dtype=torch.uint8), str(Path(a.out).with_suffix(".onnx")), input_names=["image_u8"], output_names=["presence_logits", "uvs"], opset_version=17, dynamo=False)
        print("exported", Path(a.out).with_suffix(".onnx"))
    except Exception as exc:
        print("ONNX export skipped:", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
