#!/usr/bin/env python3
"""A/B landing evaluation: no residual vs analytic Cheeseman-Bennett FF vs learned MLP.

Every controller flies the same seeds (same start pose, sensor noise and biases), so
differences are due to the feedforward term alone.

    python scripts/evaluate.py --model models/residual.npz --episodes 20
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from rlander.learning import load_numpy_residual
from rlander.learning.baselines import cheeseman_bennett_fn
from rlander.params import load_config

METRICS = ["vz_rmse_band", "vz_mean_err_band", "time_band_to_contact", "touchdown_vz", "xy_error", "bounces"]


def _run(job):
    name, seed, model_path, backend, cfg_path = job
    from rlander.sim import run_episode

    cfg = load_config(cfg_path, {"sim": {"backend": backend}})
    fn, alpha = None, 0.0
    if name == "MLP residual":
        fn, alpha = load_numpy_residual(model_path), 1.0
    elif name == "Cheeseman-Bennett FF":
        fn, alpha = cheeseman_bennett_fn(cfg), 1.0
    ep = run_episode(cfg, "landing", residual_fn=fn, alpha=alpha, seed=seed, max_time=40.0)
    return name, seed, ep.metrics, (ep if seed == 0 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/residual.npz")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    names = ["No residual", "Cheeseman-Bennett FF", "MLP residual"]
    jobs = [(n, s, a.model, a.backend, a.config) for s in range(a.episodes) for n in names]
    with Pool(a.workers) as pool:
        res = pool.map(_run, jobs)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = {n: {k: [] for k in METRICS + ["landed", "crashed"]} for n in names}
    examples = {}
    for name, seed, m, ep in res:
        for k in table[name]:
            table[name][k].append(m.get(k, np.nan))
        if ep is not None:
            examples[name] = ep
    summary = {n: {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in table[n].items()} for n in names}
    tag = a.backend + (f"_{Path(a.config).stem}" if a.config else "")
    (out / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{a.episodes} landings per controller, backend={a.backend}  (mean +- std)")
    hdr = f"{'':24}" + "".join(f"{k:>22}" for k in METRICS + ["landed"])
    print(hdr)
    for n in names:
        row = f"{n:24}" + "".join(f"{summary[n][k][0]:>13.3f} +-{summary[n][k][1]:>6.3f}" for k in METRICS + ["landed"])
        print(row)

    base = summary["No residual"]["vz_rmse_band"][0]
    for n in names[1:]:
        print(f"{n}: descent-speed RMSE in ground effect {100 * (summary[n]['vz_rmse_band'][0] / base - 1):+.0f}% vs no residual")

    if a.backend == "numpy" and a.config is None:  # README figures come from the nominal setup only
        from rlander.viz.plots import plot_landing_comparison, plot_metric_bars

        Path("docs/img").mkdir(parents=True, exist_ok=True)
        plot_landing_comparison({n: examples[n] for n in ["No residual", "Cheeseman-Bennett FF", "MLP residual"] if n in examples}, "docs/img/landing_comparison.png")
        plot_metric_bars(summary, "docs/img/landing_metrics.png")
        print("figures -> docs/img/landing_comparison.png, docs/img/landing_metrics.png")


if __name__ == "__main__":
    main()
