"""Control allocation and the thrust model (thrust -> ESC command).

Allocation for an X quad:  [T, tau_x, tau_y, tau_z]^T = A f,  f = per-rotor thrust.
Saturation priority: roll/pitch torque > collective > yaw torque.

Thrust model: Omega_cmd = sqrt(f / k_T_est). k_T_est comes from the thrust stand and is
deliberately a few percent off in simulation (see ControlParams.k_thrust_est_scale).
This is the "RPM-commanded ESC" path from the design doc; with plain duty-cycle ESCs
the same block would invert a measured throttle-vs-thrust-vs-voltage curve instead.
"""

from __future__ import annotations

import numpy as np

from ..dynamics.quadrotor import rotor_geometry
from ..params import ControlParams, VehicleParams


class Mixer:
    def __init__(self, vp: VehicleParams, cp: ControlParams):
        pos, spin = rotor_geometry(vp)
        self.A = np.vstack([np.ones(4), pos[:, 1], -pos[:, 0], -spin * vp.k_torque_ratio])
        self.A_inv = np.linalg.inv(self.A)
        self.k_t_est = vp.k_thrust * cp.k_thrust_est_scale
        self.f_min = self.k_t_est * vp.omega_min**2
        self.f_max = self.k_t_est * vp.omega_max**2
        self.max_collective = 4 * vp.k_thrust * vp.omega_max**2
        self.saturated = np.zeros(3, dtype=bool)

    def allocate(self, T: float, tau: np.ndarray) -> np.ndarray:
        f_rp = self.A_inv @ np.array([0.0, tau[0], tau[1], 0.0])
        f_yaw = self.A_inv @ np.array([0.0, 0.0, 0.0, tau[2]])
        f_T = np.full(4, T / 4.0)
        self.saturated[:] = False

        # 1) roll/pitch must fit inside the thrust range on their own
        span = f_rp.max() - f_rp.min()
        if span > self.f_max - self.f_min:
            f_rp *= (self.f_max - self.f_min) / span
            self.saturated[:2] = True
        # 2) shift collective to make room (airmode-like)
        f = f_T + f_rp
        if f.max() > self.f_max:
            f -= f.max() - self.f_max
        if f.min() < self.f_min:
            f += self.f_min - f.min()
        # 3) add as much yaw as still fits
        room_up = self.f_max - f
        room_dn = f - self.f_min
        scale = 1.0
        for i in range(4):
            if f_yaw[i] > 1e-12:
                scale = min(scale, room_up[i] / f_yaw[i])
            elif f_yaw[i] < -1e-12:
                scale = min(scale, room_dn[i] / -f_yaw[i])
        if scale < 1.0:
            self.saturated[2] = True
        f = f + max(scale, 0.0) * f_yaw
        return np.clip(f, self.f_min, self.f_max)

    def thrust_to_omega(self, f: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(f, 0.0) / self.k_t_est)
