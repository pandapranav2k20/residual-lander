#!/usr/bin/env python3
"""Fly scripted near-ground flights (alpha = 0) and save a residual-learning dataset.

    python scripts/collect_data.py --episodes 40 --out data/ge_dataset.npz
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from rlander.learning import build_dataset
from rlander.params import load_config
from rlander.sim import run_episode


def _run(args):
    cfg_path, seed, backend = args
    cfg = load_config(cfg_path, {"sim": {"backend": backend}})
    return run_episode(cfg, mission="scripted", seed=seed, max_time=60.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--out", default="data/ge_dataset.npz")
    a = ap.parse_args()

    t0 = time.time()
    jobs = [(a.config, a.seed0 + i, a.backend) for i in range(a.episodes)]
    with Pool(a.workers) as pool:
        episodes = pool.map(_run, jobs)
    crashed = sum(ep.crashed for ep in episodes)
    cfg = load_config(a.config)
    ds = build_dataset(episodes, cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **ds)
    hrs = len(ds["X"]) / cfg.control.velocity_hz / 3600
    print(f"{a.episodes} flights ({crashed} crashed) -> {len(ds['X'])} samples ({hrs * 60:.1f} min of flight) in {time.time() - t0:.0f}s")
    print(f"clearance range {ds['clearance'].min():.3f}..{ds['clearance'].max():.2f} m, saved {a.out}")


if __name__ == "__main__":
    main()
