"""Non-learned comparison: analytic Cheeseman-Bennett feedforward.

This is what you would do without learning: assume single-rotor ground effect and
predict the extra thrust from the estimated height. It knows nothing about rotor-rotor
interaction, body lift, drag, or calibration errors.
"""

from __future__ import annotations

import numpy as np

from ..params import Config


def cheeseman_bennett_fn(cfg: Config):
    R = cfg.vehicle.prop_radius
    k_est = cfg.vehicle.k_thrust * cfg.control.k_thrust_est_scale
    z_off = cfg.vehicle.rotor_z_offset
    z_min = 0.5 * R

    def fn(x: np.ndarray) -> np.ndarray:
        h = max(float(x[0]) + z_off, z_min)
        b3 = np.asarray(x[4:7], dtype=float)
        omega = np.asarray(x[7:11], dtype=float)
        ratio = 1.0 / (1.0 - (R / (4.0 * h)) ** 2)
        return k_est * np.sum(omega**2) * (ratio - 1.0) * b3

    return fn
