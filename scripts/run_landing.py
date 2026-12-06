#!/usr/bin/env python3
"""Fly one landing and print/plot what happened.

    python scripts/run_landing.py                                  # PID only
    python scripts/run_landing.py --residual models/residual.npz   # + learned residual
    python scripts/run_landing.py --vision cnn                     # CNN marker sensor in the loop
    python scripts/run_landing.py --backend mujoco                 # MuJoCo dynamics
"""

from __future__ import annotations

import argparse

import numpy as np

from rlander.learning import load_numpy_residual
from rlander.params import load_config
from rlander.sim import run_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--residual", default=None, help="path to models/residual.npz")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--vision", choices=["geometric", "cnn"], default="geometric")
    ap.add_argument("--vision-model", default="models/marker_net.pt")
    ap.add_argument("--backend", choices=["numpy", "mujoco"], default="numpy")
    ap.add_argument("--plot", default=None, help="save a summary figure here")
    a = ap.parse_args()

    cfg = load_config(a.config, {"sim": {"backend": a.backend}})
    fn = load_numpy_residual(a.residual) if a.residual else None
    marker_source = None
    if a.vision == "cnn":
        import torch

        from rlander.vision.net import MarkerNet
        from rlander.vision.sensor import CNNMarkerSensor

        net = MarkerNet()
        net.load_state_dict(torch.load(a.vision_model))
        marker_source = CNNMarkerSensor(net, cfg, np.random.default_rng(a.seed + 99))

    ep = run_episode(cfg, "landing", residual_fn=fn, alpha=a.alpha if fn else 0.0, seed=a.seed, max_time=60.0, marker_source=marker_source)
    print("events:", ", ".join(f"{t:.2f}s {s}" for t, s in ep.events))
    for k, v in ep.metrics.items():
        print(f"  {k:22s} {v}")
    if marker_source is not None:
        print(f"  CNN detections: {marker_source.n_detect}/{marker_source.n_frames} frames")
    if a.plot:
        from rlander.viz.plots import plot_landing_comparison

        plot_landing_comparison({"MLP residual" if fn else "No residual": ep}, a.plot)
        print("saved", a.plot)


if __name__ == "__main__":
    main()
