"""6-DoF quadrotor truth model (numpy backend).

State: position p (world), velocity v (world), attitude q (body->world),
body rates w, rotor speeds Omega (rad/s).

Forces:  rotor thrust k_T Omega_i^2 x ground-effect factor_i (along body z),
         linear rotor drag, gravity, and four spring-damper landing feet.
Torques: rotor thrust moments, rotor drag (yaw) torques, gyroscopic coupling,
         and foot contact moments.

Integration is semi-implicit Euler at the physics rate (1 kHz default); rotor
speeds follow a first-order lag with the exact discrete update.
"""

from __future__ import annotations

import numpy as np

from ..math3d import E3, GRAVITY, quat_integrate, quat_to_rot
from ..params import GroundEffectParams, VehicleParams, vec
from .ground_effect import GroundEffectModel


def rotor_geometry(vp: VehicleParams):
    """X configuration. Rotor 0 front-left, then counter-clockwise (viewed from above).

    Returns (positions [4x3] body frame, spin directions [4]).
    Spin +1 = rotor turns CCW seen from above, so its reaction torque is -z.
    """
    angles = np.deg2rad([45.0, 135.0, 225.0, 315.0])
    pos = np.stack([vp.arm_length * np.cos(angles), vp.arm_length * np.sin(angles), np.full(4, vp.rotor_z_offset)], axis=1)
    spin = np.array([1.0, -1.0, 1.0, -1.0])
    return pos, spin


class QuadrotorDynamics:
    def __init__(self, vp: VehicleParams, gp: GroundEffectParams, rng: np.random.Generator | None = None):
        self.vp = vp
        self.ge = GroundEffectModel(vp, gp)
        self.J = np.diag(vec(vp.inertia))
        self.J_inv = np.linalg.inv(self.J)
        self.rotor_pos, self.spin = rotor_geometry(vp)
        a = vp.foot_offset
        self.feet = np.array([[a, a, -vp.gear_height], [-a, a, -vp.gear_height], [-a, -a, -vp.gear_height], [a, -a, -vp.gear_height]])
        self.drag = vec(vp.drag_coeff)
        self.rng = rng or np.random.default_rng(0)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, p=(0.0, 0.0, 0.12), v=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), omega=None):
        self.t = 0.0
        self.p = vec(p).copy()
        self.v = vec(v).copy()
        self.q = vec(q).copy()
        self.w = vec(w).copy()
        hover = np.sqrt(self.vp.mass * GRAVITY / (4 * self.vp.k_thrust))
        self.omega = np.full(4, hover if omega is None else omega, dtype=float)
        self.spec_force_body = np.array([0.0, 0.0, GRAVITY])
        self.contact_force = np.zeros(3)
        self.in_contact = False
        self.ge_factors = np.ones(4)
        self.true_residual = np.zeros(3)  # world-frame force the nominal model misses
        self.ge_force = np.zeros(3)

    def rotor_heights(self, p=None, R=None) -> np.ndarray:
        p = self.p if p is None else p
        R = quat_to_rot(self.q) if R is None else R
        return p[2] + (self.rotor_pos @ R.T)[:, 2]

    # ------------------------------------------------------------------ step
    def step(self, omega_cmd: np.ndarray, dt: float) -> None:
        vp = self.vp
        omega_cmd = np.clip(omega_cmd, 0.0, vp.omega_max)
        self.omega += (omega_cmd - self.omega) * (1.0 - np.exp(-dt / vp.motor_tau))

        R = quat_to_rot(self.q)
        f_nom = vp.k_thrust * self.omega**2
        self.ge_factors = self.ge.factors(self.rotor_heights(R=R), self.v)
        f_rot = f_nom * self.ge_factors

        thrust_body = np.array([0.0, 0.0, f_rot.sum()])
        tau = np.zeros(3)
        for i in range(4):
            tau += np.cross(self.rotor_pos[i], np.array([0.0, 0.0, f_rot[i]]))
        tau[2] += np.sum(-self.spin * vp.k_torque_ratio * f_rot)

        v_body = R.T @ self.v
        drag_world = R @ (-self.drag * v_body)

        F_contact, tau_contact = self._contact(R)
        self.contact_force = F_contact
        tau += tau_contact

        F_aero = R @ thrust_body + drag_world
        F_total = F_aero + F_contact
        a = F_total / vp.mass - GRAVITY * E3

        # Accelerometer measures specific force (everything except gravity), body frame.
        self.spec_force_body = R.T @ (F_total / vp.mass)
        # What a nominal thrust model (k_T * sum Omega^2 along body z) would miss.
        self.ge_force = R @ np.array([0.0, 0.0, (f_rot - f_nom).sum()])
        self.true_residual = self.ge_force + drag_world

        w_dot = self.J_inv @ (tau - np.cross(self.w, self.J @ self.w))
        self.v = self.v + a * dt
        self.p = self.p + self.v * dt
        self.w = self.w + w_dot * dt
        self.q = quat_integrate(self.q, self.w, dt)
        self.t += dt

    def _contact(self, R: np.ndarray):
        vp = self.vp
        F = np.zeros(3)
        tau = np.zeros(3)
        self.in_contact = False
        for r_b in self.feet:
            r_w = R @ r_b
            z = self.p[2] + r_w[2]
            if z >= 0.0:
                continue
            self.in_contact = True
            v_pt = self.v + R @ np.cross(self.w, r_b)
            fn = max(0.0, -vp.contact_k * z - vp.contact_c * v_pt[2])
            ft = -vp.contact_visc * v_pt[:2]
            ft_norm = np.linalg.norm(ft)
            if ft_norm > vp.contact_mu * fn and ft_norm > 0:
                ft *= vp.contact_mu * fn / ft_norm
            f = np.array([ft[0], ft[1], fn])
            F += f
            tau += np.cross(r_b, R.T @ f)
        return F, tau

    # ------------------------------------------------------------------ helpers
    def hover_omega(self) -> float:
        return float(np.sqrt(self.vp.mass * GRAVITY / (4 * self.vp.k_thrust)))

    def clearance(self) -> float:
        """Height of the feet above ground (0 when resting on the pad)."""
        return float(self.p[2] - self.vp.gear_height)
