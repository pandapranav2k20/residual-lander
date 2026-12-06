"""Multi-rate flight controller: the firmware's task structure in one class.

    on_imu()     1 kHz   attitude filter, gyro filtering, rate loop, mixer   (priority 1-2)
                 500 Hz  attitude loop                                      (every 2nd tick)
                 200 Hz  EKF predict, velocity loop + residual              (every 5th tick)
                 50 Hz   mission / position loop                           (every 20th tick)
    on_range(), on_flow(), on_marker()   asynchronous measurement updates

Each loop reads the latest setpoint written by the slower loop (double-buffer semantics),
never waits on it, exactly as the RTOS tasks do on the STM32N6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..math3d import GRAVITY, quat_to_rot
from ..params import Config
from ..estimation import MahonyFilter, TranslationalEKF
from .filters import PT1
from .loops import AttitudeController, PositionController, RateController, VelocityController
from .mixer import Mixer


@dataclass
class Setpoint:
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_ff: np.ndarray = field(default_factory=lambda: np.zeros(3))
    a_ff: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0
    vertical_velocity_only: bool = False
    armed: bool = True
    spool: float = 1.0  # 1 = normal, ramps to 0 during touchdown
    freeze_integrators: bool = False


ResidualFn = Callable[[np.ndarray], np.ndarray]


def residual_features(height: float, v: np.ndarray, q: np.ndarray, rotor_omega: np.ndarray) -> np.ndarray:
    """Network input: [h, v_x, v_y, v_z, b3_x, b3_y, b3_z, Omega_1..4]. Same order as the firmware."""
    b3 = quat_to_rot(q)[:, 2]
    return np.concatenate([[height], v, b3, rotor_omega]).astype(np.float32)


class FlightController:
    def __init__(self, cfg: Config, p0=(0.0, 0.0, 0.0), q0=(1.0, 0.0, 0.0, 0.0), residual_fn: ResidualFn | None = None, alpha: float = 0.0, truth_attitude: Callable | None = None):
        cp, vp = cfg.control, cfg.vehicle
        self.cfg = cfg
        self.mixer = Mixer(vp, cp)
        self.rate = RateController(cp, vp)
        self.att = AttitudeController(cp)
        self.vel = VelocityController(cp, vp, self.mixer.max_collective)
        self.pos = PositionController(cp)
        self.mahony = MahonyFilter(cfg.estimator.mahony_kp, cfg.estimator.mahony_ki, q0)
        self.ekf = TranslationalEKF(cfg.estimator, p0=p0)
        self.truth_attitude = truth_attitude if cfg.estimator.attitude == "truth" else None
        self.residual_fn = residual_fn
        self.alpha = alpha

        self.div_att = int(round(cp.rate_hz / cp.attitude_hz))
        self.div_vel = int(round(cp.rate_hz / cp.velocity_hz))
        self.div_pos = int(round(cp.rate_hz / cp.position_hz))
        self.tick = 0

        self.q = np.asarray(q0, dtype=float)
        self.w_des = np.zeros(3)
        self.w_des_prev = np.zeros(3)
        self.w_dot_ff = np.zeros(3)
        self.w_dot_lpf = PT1(20.0, cp.attitude_hz)
        self.q_des = np.asarray(q0, dtype=float)
        self.T = vp.mass * GRAVITY
        self.v_des = np.zeros(3)
        self.sp = Setpoint(p=np.asarray(p0, dtype=float))
        self.mission = None  # object with .update(fc, t) -> Setpoint
        self.rotor_omega = np.zeros(4)
        self._acc_sum = np.zeros(3)
        self._acc_n = 0
        self.f_res = np.zeros(3)
        self.log: list[dict] = []
        self.omega_cmd = np.zeros(4)

    # ------------------------------------------------------------------ sensors
    def on_range(self, r: float | None):
        if r is not None:
            self.ekf.update_range(r, self.q, self.cfg.sensors.range_noise * 2.0)

    def on_flow(self, v_xy: np.ndarray | None):
        if v_xy is not None:
            sigma = self.cfg.sensors.flow_noise * max(self.ekf.p[2], 0.2) * 1.5
            self.ekf.update_flow(v_xy, sigma)

    def on_marker(self, m) -> bool:
        ok = self.ekf.update_marker(m.p_xy, m.t_capture, m.sigma * 1.5)
        if self.mission is not None and ok:
            self.mission.marker_seen(m.t_available)
        return ok

    # ------------------------------------------------------------------ main tick
    def on_imu(self, imu, rotor_omega: np.ndarray, t: float, truth_q: np.ndarray | None = None) -> np.ndarray:
        cfg = self.cfg
        dt = 1.0 / cfg.control.rate_hz
        self.rotor_omega = rotor_omega
        self.q = truth_q if (self.truth_attitude is not None and truth_q is not None) else self.mahony.update(imu.gyro, imu.accel, dt, imu.mag)
        self._acc_sum += imu.accel
        self._acc_n += 1
        self.rate.filter_gyro(imu.gyro - (self.mahony.bias if self.truth_attitude is None else 0.0), rotor_omega)

        if self.tick % self.div_pos == 0:
            self._position_step(t)
        if self.tick % self.div_vel == 0:
            self._velocity_step(t)
        if self.tick % self.div_att == 0:
            self.w_des = self.att.update(self.q, self.q_des, np.zeros(3))
            self.w_dot_ff = self.w_dot_lpf((self.w_des - self.w_des_prev) * cfg.control.attitude_hz) * 0.5
            self.w_des_prev = self.w_des.copy()

        self.rate.pid.frozen = self.sp.freeze_integrators
        tau = self.rate.update(self.w_des, self.w_dot_ff, saturated=self.mixer.saturated)
        f = self.mixer.allocate(self.T * self.sp.spool, tau)
        self.omega_cmd = self.mixer.thrust_to_omega(f) if self.sp.armed else np.zeros(4)
        self.tick += 1
        return self.omega_cmd

    def _velocity_step(self, t: float):
        cfg = self.cfg
        dtv = 1.0 / cfg.control.velocity_hz
        acc = self._acc_sum / max(self._acc_n, 1)
        self._acc_sum[:] = 0.0
        self._acc_n = 0
        self.ekf.predict(acc, self.q, dtv, t)

        feats = residual_features(self.ekf.p[2], self.ekf.v, self.q, self.rotor_omega)
        self.f_res = np.zeros(3)
        if self.residual_fn is not None and self.alpha > 0.0:
            self.f_res = np.asarray(self.residual_fn(feats), dtype=float)
            lim = 0.3 * cfg.vehicle.mass * GRAVITY  # safety clamp from the design doc
            n = np.linalg.norm(self.f_res)
            if n > lim:
                self.f_res *= lim / n
        self.vel.pid.frozen = self.sp.freeze_integrators
        self.T, self.q_des = self.vel.update(self.v_des, self.sp.a_ff, self.ekf.v, self.q, self.sp.yaw, self.f_res, self.alpha)
        self.log.append(
            dict(
                t=t,
                p_est=self.ekf.p.copy(),
                v_est=self.ekf.v.copy(),
                q_est=self.q.copy(),
                acc_body=acc.copy(),
                rotor_omega=self.rotor_omega.copy(),
                features=feats,
                T_cmd=self.T,
                f_res=self.f_res.copy(),
                v_des=self.v_des.copy(),
                v_ff=self.sp.v_ff.copy(),
                vel_integral=self.vel.pid.integral.copy(),
                state=str(getattr(getattr(self.mission, "state", ""), "value", getattr(self.mission, "state", ""))),
            )
        )

    def _position_step(self, t: float):
        if self.mission is not None:
            self.sp = self.mission.update(self, t)
        self.v_des = self.pos.update(self.sp.p, self.sp.v_ff, self.ekf.p, self.sp.vertical_velocity_only)

    # ------------------------------------------------------------------ helpers
    @property
    def clearance(self) -> float:
        return float(self.ekf.p[2] - self.cfg.vehicle.gear_height)
