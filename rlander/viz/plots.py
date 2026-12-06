"""Figures for the README / docs (matplotlib, light theme).

Colour roles (validated categorical slots 1-3, fixed order, never cycled):
    learned residual (MLP)  -> blue   #257de0
    no residual (PID only)  -> orange #f47230
    Cheeseman-Bennett FF    -> aqua   #00b894
    data / truth            -> neutral grey
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"MLP residual": BLUE, "No residual": ORANGE, "Cheeseman-Bennett FF": AQUA}


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_ground_effect_model(cfg, path):
    from ..dynamics.ground_effect import GroundEffectModel
    from ..params import GroundEffectParams

    vp = cfg.vehicle
    R = vp.prop_radius
    z = np.linspace(0.5 * R, 6 * R, 300)
    sc = GroundEffectModel(vp, GroundEffectParams(model="sanchez_cuevas")).ratio(z)
    cb = GroundEffectModel(vp, GroundEffectParams(model="cheeseman_bennett")).ratio(z)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(z / R, sc, color=INK, lw=2)
    ax.plot(z / R, cb, color=AQUA, lw=2)
    landed = (vp.gear_height + vp.rotor_z_offset) / R
    ax.axvline(landed, color=INK2, lw=1, ls="--")
    ax.text(landed + 0.08, sc.max() * 0.98, "rotors when landed", color=INK2, fontsize=8, va="top")
    ax.text(1.7, 1.125, "Multirotor model (simulator truth)", color=INK, fontsize=9)
    ax.set_ylim(0.95, 1.46)
    ax.text(2.2, 0.968, "Single-rotor Cheeseman-Bennett", color=AQUA, fontsize=9)
    r_td = float(GroundEffectModel(vp, GroundEffectParams(model="sanchez_cuevas")).ratio(vp.gear_height + vp.rotor_z_offset))
    _style(ax, f"Ground effect adds {100 * (r_td - 1):.0f}% thrust at touchdown", "rotor height z / R", "thrust ratio  T_IGE / T_OGE")
    _save(fig, path)


def plot_residual_fit(X, Y, pred, Y_true, clr, hist, cfg, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(clr), size=min(4000, len(clr)), replace=False)
    ax.scatter(clr[idx], Y[idx, 2], s=4, color="#bdbdbd", lw=0, label="label from IMU + RPM")
    order = np.argsort(clr)
    win = 151
    def smooth(a):
        k = np.ones(win) / win
        return np.convolve(a[order], k, mode="valid")
    cs = smooth(clr)
    # Truth holds ground effect + drag only; the label also carries the controller's
    # calibration error (k_T, mass), which is ~constant at hover. Shift by its median.
    far = clr > 1.0
    off = float(np.median(Y[far, 2] - Y_true[far, 2])) if far.any() else 0.0
    ax.plot(cs, smooth(Y_true[:, 2]) + off, color=INK, lw=2, label=f"truth: ground effect + drag (+{off:.2f} N calibration offset)")
    ax.plot(cs, smooth(pred[:, 2]), color=BLUE, lw=2, label="MLP prediction")
    ax.set_xlim(0, 1.2)
    ax.set_ylim(-0.5, 4.0)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax, "Residual MLP recovers the ground-effect force", "clearance (m)", "vertical residual force (N)")
    ax2 = axes[1]
    ax2.plot(hist["val_z_rmse"], color=BLUE, lw=2)
    _style(ax2, "Held-out flights: vertical force error", "epoch", "RMSE f_z (N)")
    fig.tight_layout()
    _save(fig, path)


def plot_landing_comparison(runs: dict, path, band=0.6):
    """runs: name -> Episode (same seed). Clearance vs time and vz vs clearance."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, ep in runs.items():
        c = COLORS.get(name, INK)
        t = ep.array("t")
        clr = ep.array("clearance")
        v = ep.array("v")
        st = np.array([r["state"] for r in ep.log])
        m = np.isin(st, ["DESCEND", "FINAL", "TOUCHDOWN"])
        t0 = t[m][0]
        axes[0].plot(t[m] - t0, clr[m], color=c, lw=2, label=name)
        mm = m & (clr < band) & (clr > 0.002)
        axes[1].plot(clr[mm], v[mm, 2], color=c, lw=2, label=name)
    any_ep = next(iter(runs.values()))
    vff = any_ep.array("v_ff")
    clr = any_ep.array("clearance")
    st = np.array([r["state"] for r in any_ep.log])
    mm = np.isin(st, ["DESCEND", "FINAL"]) & (clr < band)
    axes[1].plot(clr[mm], vff[mm, 2], color=INK, lw=1.2, ls="--", label="commanded profile")
    axes[1].invert_xaxis()
    axes[0].set_ylim(-0.05, 2.7)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.62))
    _style(axes[0], "Descent from 2.5 m", "time since descent start (s)", "clearance (m)")
    _style(axes[1], "Last 0.6 m: the MLP removes the ground-effect float", "clearance (m)", "vertical speed (m/s)")
    fig.tight_layout()
    _save(fig, path)


def plot_metric_bars(summary: dict, path):
    """summary: name -> dict(metric -> (mean, std))."""
    metrics = [("vz_rmse_band", "Descent-speed RMSE below 0.6 m (m/s)"), ("time_band_to_contact", "Time from 0.6 m to touchdown (s)")]
    names = list(summary.keys())
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.2))
    for ax, (key, label) in zip(axes, metrics):
        means = [summary[n][key][0] for n in names]
        stds = [summary[n][key][1] for n in names]
        y = np.arange(len(names))
        ax.barh(y, means, xerr=stds, color=[COLORS.get(n, INK2) for n in names], height=0.55, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        ax.set_yticks(y, names, color=INK, fontsize=9)
        ax.invert_yaxis()
        for yi, m in zip(y, means):
            ax.text(m, yi - 0.36, f"{m:.3f}" if m < 1 else f"{m:.2f}", color=INK, fontsize=8, ha="left")
        _style(ax, label)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path)
