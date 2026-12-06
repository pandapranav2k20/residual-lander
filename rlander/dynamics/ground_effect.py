"""Multirotor ground-effect model (the "truth" the residual network must learn).

Two models are available:

* ``cheeseman_bennett`` - single rotor, method of images (1955):

      T_IGE / T_OGE = 1 / (1 - (R / 4z)^2)

* ``sanchez_cuevas`` - full multirotor, adds rotor-rotor and body-lift terms
  (Sanchez-Cuevas, Heredia & Ollero, Int. J. Aerospace Eng., 2017, Eq. 4):

      T_IGE / T_OGE = 1 / (1 - (R/4z)^2
                            - R^2 z / (d^2 + 4 z^2)^(3/2)
                            - (R^2 z / 2) / (2 d^2 + 4 z^2)^(3/2)
                            - 2 R^2 z K_b / (b^2 + 4 z^2)^(3/2))

  with R the rotor radius, z the rotor height above ground, d the distance between
  adjacent rotor axes, b the distance between opposite rotor axes and K_b ~ 2 an
  empirical body-lift coefficient. This implementation evaluates it per rotor at
  that rotor's own height, so tilt near the ground produces a restoring/upsetting
  torque (partial ground effect), and attenuates the excess thrust with horizontal
  speed because the ground cushion is blown away in forward flight.

The model is evaluated only inside the simulator. The controller never sees it:
it is what the learned residual has to discover from flight data.
"""

from __future__ import annotations

import numpy as np

from ..params import GroundEffectParams, VehicleParams


class GroundEffectModel:
    def __init__(self, vp: VehicleParams, gp: GroundEffectParams):
        self.R = vp.prop_radius
        self.d = np.sqrt(2.0) * vp.arm_length  # adjacent rotor axes (X frame)
        self.b = 2.0 * vp.arm_length  # opposite rotor axes
        self.gp = gp
        self.z_min = gp.z_min_ratio * self.R

    def ratio(self, z: np.ndarray | float) -> np.ndarray:
        """Static thrust ratio T_IGE / T_OGE at rotor height(s) z (m)."""
        z = np.maximum(np.asarray(z, dtype=float), self.z_min)
        R, d, b = self.R, self.d, self.b
        den = 1.0 - (R / (4.0 * z)) ** 2
        if self.gp.model == "sanchez_cuevas":
            den = (
                den
                - R**2 * z / (d**2 + 4 * z**2) ** 1.5
                - 0.5 * R**2 * z / (2 * d**2 + 4 * z**2) ** 1.5
                - 2.0 * R**2 * z * self.gp.k_body / (b**2 + 4 * z**2) ** 1.5
            )
        den = np.maximum(den, 0.5)  # keep the model finite well inside its validity limit
        return 1.0 / den

    def factors(self, rotor_heights: np.ndarray, v_world: np.ndarray) -> np.ndarray:
        """Per-rotor thrust multipliers including speed washout."""
        if not self.gp.enabled:
            return np.ones_like(rotor_heights)
        r = self.ratio(rotor_heights)
        v_xy = float(np.hypot(v_world[0], v_world[1]))
        washout = np.exp(-((v_xy / self.gp.v_ref) ** 2))
        return 1.0 + (r - 1.0) * washout
