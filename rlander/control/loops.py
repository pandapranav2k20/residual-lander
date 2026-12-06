"""The four cascaded loops. Each is feedforward + feedback.

    position (50 Hz)  -> v_des
    velocity (200 Hz) -> collective thrust T + attitude setpoint q_des   <- learned residual enters here
    attitude (500 Hz) -> body-rate setpoint w_des
    rate     (1 kHz)  -> body torques tau -> mixer -> rotor speed commands

See docs/control.md for the derivation of every term.
"""

from __future__ import annotations

import numpy as np

from ..math3d import E3, GRAVITY, quat_conj, quat_mul, quat_to_rot, rot_to_quat, shortest_rotation
from ..params import ControlParams, VehicleParams, vec
from .filters import PT1, Biquad
from .pid import PID


# ---------------------------------------------------------------------------- rate
class RateController:
    """tau = J w_dot_ff + w x J w + PID(w_des - w), D on (filtered) measurement.

    Gyro pipeline: RPM-tracking notch (motor fundamental from ESC telemetry)
    -> 2nd-order low-pass. The D term gets an extra PT1.
    """

    def __init__(self, cp: ControlParams, vp: VehicleParams):
        self.cp = cp
        self.fs = cp.rate_hz
        self.dt = 1.0 / cp.rate_hz
        self.J = np.diag(vec(vp.inertia))
        self.pid = PID(cp.rate_kp, cp.rate_ki, cp.rate_kd, cp.rate_i_limit, self.dt)
        self.lpf = Biquad().set_lowpass(cp.gyro_lpf_hz, self.fs)
        self.notch = Biquad()
        self.dterm_lpf = PT1(cp.dterm_lpf_hz, self.fs)
        self.w_filt = np.zeros(3)
        self._prev_w = np.zeros(3)

    def filter_gyro(self, gyro: np.ndarray, rotor_omega: np.ndarray | None) -> np.ndarray:
        x = gyro
        if self.cp.rpm_notch and rotor_omega is not None:
            f0 = float(np.mean(rotor_omega)) / (2 * np.pi)
            if f0 > 20.0:
                self.notch.set_notch(f0, self.fs, self.cp.notch_q)
                x = self.notch(x)
        self.w_filt = self.lpf(x)
        return self.w_filt

    def update(self, w_des: np.ndarray, w_dot_ff: np.ndarray, saturated: np.ndarray | None = None) -> np.ndarray:
        w = self.w_filt
        d_meas = self.dterm_lpf((w - self._prev_w) / self.dt)
        self._prev_w = w.copy()
        fb = self.pid(w_des, w, d_measurement=d_meas, saturated=saturated)
        ff = self.J @ w_dot_ff + np.cross(w, self.J @ w)
        return ff + fb


# ---------------------------------------------------------------------------- attitude
class AttitudeController:
    """Quaternion P controller with tilt prioritised over yaw (reduced-attitude split).

    w_des = w_ff + K .* e,   e = 2 sign(q_e,w) q_e,xyz,   q_e = q^-1 (x) q_des_mixed
    """

    def __init__(self, cp: ControlParams):
        self.kp = vec(cp.att_kp)
        self.max_rate = vec(cp.max_rate)
        self.yaw_w = float(np.clip(cp.yaw_weight, 0.0, 1.0))

    def update(self, q: np.ndarray, q_des: np.ndarray, w_ff: np.ndarray) -> np.ndarray:
        R = quat_to_rot(q)
        Rd = quat_to_rot(q_des)
        e_z, e_z_d = R[:, 2], Rd[:, 2]
        # Reduced attitude: rotate the current thrust axis onto the desired one (world frame).
        q_red = quat_mul(shortest_rotation(e_z, e_z_d), q)
        # Mix in yaw with a reduced weight.
        q_mix = quat_mul(quat_conj(q_red), q_des)
        q_mix = q_mix if q_mix[0] >= 0 else -q_mix
        w_c = np.clip(q_mix[0], -1.0, 1.0)
        z_c = np.clip(q_mix[3], -1.0, 1.0)
        q_yaw = np.array([np.cos(self.yaw_w * np.arccos(w_c)), 0.0, 0.0, np.sin(self.yaw_w * np.arcsin(z_c))])
        q_cmd = quat_mul(q_red, q_yaw)
        q_e = quat_mul(quat_conj(q), q_cmd)
        e = 2.0 * np.sign(q_e[0] if q_e[0] != 0 else 1.0) * q_e[1:]
        w_des = w_ff + self.kp * e
        return np.clip(w_des, -self.max_rate, self.max_rate)


# ---------------------------------------------------------------------------- velocity / thrust
class VelocityController:
    """F_des = m (a_ff + g) + m PID(v_des - v) - alpha * f_residual

    Then: thrust axis b3 = F_des/|F_des| (tilt-limited), collective T = F_des . b3_actual,
    attitude setpoint from b3 and yaw.
    """

    def __init__(self, cp: ControlParams, vp: VehicleParams, max_collective: float):
        self.cp = cp
        self.dt = 1.0 / cp.velocity_hz
        self.m_est = vp.mass * cp.mass_est_scale
        self.pid = PID(cp.vel_kp, cp.vel_ki, cp.vel_kd, cp.vel_i_limit, self.dt)
        self.max_tilt = np.deg2rad(cp.max_tilt_deg)
        self.T_min = cp.thrust_min_frac * max_collective
        self.T_max = cp.thrust_max_frac * max_collective
        self.last = {}

    def update(self, v_des, a_ff, v, q, yaw_des: float, f_residual: np.ndarray, alpha: float):
        m = self.m_est
        R = quat_to_rot(q)
        fb = self.pid(v_des, v, saturated=getattr(self, "_sat", None))
        F = m * (a_ff + GRAVITY * E3) + m * fb - alpha * f_residual

        # Tilt limit: keep the vertical component, shorten the horizontal one.
        Fz = max(F[2], 0.1 * m * GRAVITY)
        F_xy = F[:2]
        max_xy = Fz * np.tan(self.max_tilt)
        n_xy = np.linalg.norm(F_xy)
        sat_xy = n_xy > max_xy
        if sat_xy:
            F_xy = F_xy * max_xy / n_xy
        F_lim = np.array([F_xy[0], F_xy[1], Fz])
        b3 = F_lim / np.linalg.norm(F_lim)

        T = float(np.dot(F_lim, R[:, 2]))
        sat_T = T > self.T_max or T < self.T_min
        T = float(np.clip(T, self.T_min, self.T_max))

        # Attitude from thrust axis + yaw (b1 from heading, re-orthogonalised).
        c = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0])
        b2 = np.cross(b3, c)
        b2 /= np.linalg.norm(b2)
        b1 = np.cross(b2, b3)
        q_des = rot_to_quat(np.column_stack([b1, b2, b3]))

        # Anti-windup: next step, don't integrate further into a saturated axis.
        self._sat = np.array([sat_xy, sat_xy, sat_T])
        self.last = dict(F_des=F, T=T, b3=b3, fb=fb, residual=alpha * f_residual)
        return T, q_des


# ---------------------------------------------------------------------------- position
class PositionController:
    """v_des = v_ff + Kp (p_des - p), with separate horizontal / vertical speed limits.

    Vertical can be switched to velocity-only (kp_z = 0) during descent so the
    descent profile, not a noisy height setpoint, drives the vehicle.
    """

    def __init__(self, cp: ControlParams):
        self.kp = vec(cp.pos_kp)
        self.cp = cp

    def update(self, p_des, v_ff, p, vertical_velocity_only: bool = False) -> np.ndarray:
        kp = self.kp.copy()
        if vertical_velocity_only:
            kp[2] = 0.0
        v = v_ff + kp * (p_des - p)
        n = np.linalg.norm(v[:2])
        if n > self.cp.max_vel_xy:
            v[:2] *= self.cp.max_vel_xy / n
        v[2] = np.clip(v[2], -self.cp.max_vel_down, self.cp.max_vel_up)
        return v
