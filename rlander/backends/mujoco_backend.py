"""MuJoCo dynamics backend (drop-in replacement for QuadrotorDynamics).

MuJoCo integrates the rigid body and resolves landing-gear contact with its own
soft-contact model; rotor thrust, rotor drag, yaw torque and ground effect are applied
each step through ``xfrc_applied``. The accelerometer and gyro come from MuJoCo sensors.

Why it exists: the controller and the residual are trained/tuned against the numpy
model, so flying them on a second, independently integrated simulator with a different
contact model is a cheap robustness check (a "sim-to-sim" gap).

    python scripts/run_landing.py --backend mujoco
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..dynamics.ground_effect import GroundEffectModel
from ..dynamics.quadrotor import rotor_geometry
from ..math3d import GRAVITY, quat_to_rot
from ..params import GroundEffectParams, VehicleParams, vec

FOOT_R = 0.01


def build_mjcf(vp: VehicleParams, dt: float = 0.001) -> str:
    a = vp.foot_offset
    zc = -vp.gear_height + FOOT_R
    ix, iy, iz = vp.inertia
    feet = "\n".join(
        f'      <geom name="foot{i}" type="sphere" size="{FOOT_R}" pos="{x} {y} {zc}" friction="{vp.contact_mu} 0.005 0.0001" solref="0.004 1" rgba="0.2 0.2 0.2 1"/>'
        for i, (x, y) in enumerate([(a, a), (-a, a), (-a, -a), (a, -a)])
    )
    arms = "\n".join(
        f'      <geom type="capsule" fromto="0 0 0 {vp.arm_length * np.cos(t):.4f} {vp.arm_length * np.sin(t):.4f} {vp.rotor_z_offset}" size="0.008" contype="0" conaffinity="0" rgba="0.3 0.3 0.3 1"/>'
        for t in np.deg2rad([45, 135, 225, 315])
    )
    return f"""
<mujoco model="residual_lander_quad">
  <option timestep="{dt}" gravity="0 0 {-GRAVITY}" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1"/>
    <geom name="ground" type="plane" size="30 30 0.1" rgba="0.6 0.6 0.6 1"/>
    <geom name="pad" type="box" size="0.25 0.25 0.0005" pos="0 0 0" contype="0" conaffinity="0" rgba="0.05 0.05 0.05 1"/>
    <body name="quad" pos="0 0 {vp.gear_height}">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{vp.mass}" diaginertia="{ix} {iy} {iz}"/>
      <geom type="box" size="0.07 0.07 0.025" contype="0" conaffinity="0" rgba="0.15 0.35 0.8 1"/>
{arms}
{feet}
      <site name="imu" pos="0 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="acc" site="imu"/>
    <gyro name="gyro" site="imu"/>
  </sensor>
</mujoco>
"""


class MujocoQuadrotor:
    def __init__(self, vp: VehicleParams, gp: GroundEffectParams, rng: np.random.Generator | None = None, dt: float = 0.001):
        self.vp = vp
        self.ge = GroundEffectModel(vp, gp)
        self.rotor_pos, self.spin = rotor_geometry(vp)
        self.drag = vec(vp.drag_coeff)
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(vp, dt))
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body("quad").id
        self.ground = self.model.geom("ground").id
        self.dt = dt
        self.reset()

    def reset(self, p=(0.0, 0.0, 0.12), v=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), omega=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = p
        self.data.qpos[3:7] = q
        self.data.qvel[0:3] = v
        self.data.qvel[3:6] = w
        mujoco.mj_forward(self.model, self.data)
        hover = np.sqrt(self.vp.mass * GRAVITY / (4 * self.vp.k_thrust))
        self.omega = np.full(4, hover if omega is None else omega, dtype=float)
        self.t = 0.0
        self.ge_factors = np.ones(4)
        self.true_residual = np.zeros(3)
        self.ge_force = np.zeros(3)
        self.in_contact = False
        self.spec_force_body = np.array([0.0, 0.0, GRAVITY])

    # state views (same names as the numpy backend)
    @property
    def p(self):
        return self.data.qpos[0:3].copy()

    @property
    def q(self):
        return self.data.qpos[3:7].copy()

    @property
    def v(self):
        return self.data.qvel[0:3].copy()

    @property
    def w(self):
        return self.data.qvel[3:6].copy()  # free-joint angular velocity is in the body frame

    def clearance(self) -> float:
        return float(self.data.qpos[2] - self.vp.gear_height)

    def step(self, omega_cmd: np.ndarray, dt: float) -> None:
        vp = self.vp
        omega_cmd = np.clip(omega_cmd, 0.0, vp.omega_max)
        self.omega += (omega_cmd - self.omega) * (1.0 - np.exp(-dt / vp.motor_tau))
        q = self.q
        R = quat_to_rot(q)
        p, v = self.p, self.v
        heights = p[2] + (self.rotor_pos @ R.T)[:, 2]
        f_nom = vp.k_thrust * self.omega**2
        self.ge_factors = self.ge.factors(heights, v)
        f_rot = f_nom * self.ge_factors
        tau_b = np.zeros(3)
        for i in range(4):
            tau_b += np.cross(self.rotor_pos[i], np.array([0.0, 0.0, f_rot[i]]))
        tau_b[2] += np.sum(-self.spin * vp.k_torque_ratio * f_rot)
        drag_w = R @ (-self.drag * (R.T @ v))
        F_w = R @ np.array([0.0, 0.0, f_rot.sum()]) + drag_w
        self.data.xfrc_applied[self.body, 0:3] = F_w
        self.data.xfrc_applied[self.body, 3:6] = R @ tau_b
        self.ge_force = R @ np.array([0.0, 0.0, (f_rot - f_nom).sum()])
        self.true_residual = self.ge_force + drag_w
        mujoco.mj_step(self.model, self.data)
        self.spec_force_body = self.data.sensor("acc").data.copy()
        self.in_contact = any(self.ground in (c.geom1, c.geom2) for c in self.data.contact[: self.data.ncon])
        self.t += dt
