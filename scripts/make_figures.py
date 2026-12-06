#!/usr/bin/env python3
"""Regenerate the README figures that do not need a full evaluation run.

    python scripts/make_figures.py --model models/residual.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rlander.learning import load_numpy_residual
from rlander.learning.baselines import cheeseman_bennett_fn
from rlander.params import load_config
from rlander.sim import run_episode
from rlander.viz.plots import plot_ground_effect_model, plot_landing_comparison


def vision_samples(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rlander.vision import CameraModel, render_view, sample_training_pose

    rng = np.random.default_rng(3)
    cam = CameraModel()
    fig, axes = plt.subplots(2, 8, figsize=(13, 3.9))
    for ax in axes.ravel():
        p, q = sample_training_pose(rng)
        img, lab = render_view(p, q, cam, rng)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        if lab["present"]:
            ax.plot((lab["u"] + 1) * 32 - 0.5, (lab["v"] + 1) * 32 - 0.5, "+", color="#f47230", ms=9, mew=2)
        ax.set_title(f"h={p[2]:.1f} m", fontsize=8, color="#666666")
        ax.axis("off")
    fig.suptitle("Synthetic 64x64 training views (orange + = labelled marker centre)", x=0.01, y=0.99, ha="left", fontsize=11, fontweight="bold", color="#191919")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01, wspace=0.06, hspace=0.22)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/residual.npz")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Path("docs/img").mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    plot_ground_effect_model(cfg, "docs/img/ground_effect_model.png")
    vision_samples("docs/img/vision_samples.png")
    runs = {
        "No residual": run_episode(cfg, "landing", seed=a.seed, max_time=40),
        "Cheeseman-Bennett FF": run_episode(cfg, "landing", residual_fn=cheeseman_bennett_fn(cfg), alpha=1.0, seed=a.seed, max_time=40),
        "MLP residual": run_episode(cfg, "landing", residual_fn=load_numpy_residual(a.model), alpha=1.0, seed=a.seed, max_time=40),
    }
    plot_landing_comparison(runs, "docs/img/landing_comparison.png")
    print("wrote docs/img/{ground_effect_model,vision_samples,landing_comparison}.png")


if __name__ == "__main__":
    main()
