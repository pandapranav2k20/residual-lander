"""Landing metrics, all computed from simulator truth (what a motion-capture system would give)."""

from __future__ import annotations

import numpy as np


def landing_metrics(ep, cfg, band: float = 0.6) -> dict:
    if not ep.log:
        return {"landed": False}
    t = ep.array("t")
    v = ep.array("v")
    p = ep.array("p")
    clr = ep.array("clearance")
    contact = ep.array("contact")
    v_ff = ep.array("v_ff")
    states = np.array([r["state"] for r in ep.log])

    landed = bool(np.any(states == "DISARMED"))
    first = int(np.argmax(contact)) if contact.any() else None

    # Descent-profile tracking inside the ground-effect band (before first contact)
    end = first if first is not None else len(t)
    in_band = (clr[:end] < band) & np.isin(states[:end], ["DESCEND", "FINAL"])
    vz_err = v[:end, 2][in_band] - v_ff[:end, 2][in_band]
    rmse_vz = float(np.sqrt(np.mean(vz_err**2))) if vz_err.size else np.nan
    mean_vz_err = float(np.mean(vz_err)) if vz_err.size else np.nan

    # Time to go from `band` clearance to first contact
    t_band = None
    idx_band = np.where((clr < band) & np.isin(states, ["DESCEND", "FINAL"]))[0]
    if idx_band.size and first is not None:
        t_band = float(t[first] - t[idx_band[0]])

    bounces = 0
    if first is not None:
        c = contact[first:].astype(int)
        lift = np.where((np.diff(c) == -1))[0]
        # count lift-offs that clear more than 5 mm
        for i in lift:
            j = first + i + 1
            if clr[j : j + 40].max(initial=0) > 0.005:
                bounces += 1

    return dict(
        landed=landed,
        touchdown_vz=float(v[first, 2]) if first is not None else np.nan,
        xy_error=float(np.linalg.norm(p[-1, :2])),
        vz_rmse_band=rmse_vz,
        vz_mean_err_band=mean_vz_err,
        time_band_to_contact=t_band if t_band is not None else np.nan,
        bounces=bounces,
        flight_time=float(t[-1]),
    )
