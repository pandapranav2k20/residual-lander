"""Translational EKF in the landing-marker frame (marker at the origin).

State x = [p (3), v (3), b_a (3)]   (position, velocity, accelerometer bias in body frame)

Predict (200 Hz, IMU averaged since the last step):
    a_w = R (f_imu - b_a) - g e3
    p += v dt + 1/2 a_w dt^2,  v += a_w dt,  b_a random walk

Updates:
    rangefinder   h = r cos(roll) cos(pitch)          -> p_z
    optical flow  v_xy
    marker        p_xy at the capture time (delayed measurement, see below)

Delayed marker updates: the filter keeps a short history of past states. The innovation
is formed against the state at the frame's capture time, and the correction is applied
to the current state (the standard "innovation from the past" approximation used by
many flight stacks). Without it, 40 ms of camera latency causes oscillation over the pad.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..math3d import E3, GRAVITY, quat_to_rot
from ..params import EstimatorParams


class TranslationalEKF:
    def __init__(self, ep: EstimatorParams, p0=(0.0, 0.0, 0.0), v0=(0.0, 0.0, 0.0)):
        self.ep = ep
        self.x = np.zeros(9)
        self.x[0:3] = p0
        self.x[3:6] = v0
        self.P = np.diag([4.0, 4.0, 0.25, 0.25, 0.25, 0.25, 0.04, 0.04, 0.04])
        self.history: deque = deque(maxlen=int(ep.history_s * ep.ekf_rate) + 2)
        self.t = 0.0
        self.innovations = {"range": 0.0, "flow": 0.0, "marker": 0.0}

    @property
    def p(self):
        return self.x[0:3]

    @property
    def v(self):
        return self.x[3:6]

    def predict(self, accel_body_mean: np.ndarray, q: np.ndarray, dt: float, t: float):
        R = quat_to_rot(q)
        a_w = R @ (accel_body_mean - self.x[6:9]) - GRAVITY * E3
        x = self.x
        x[0:3] += x[3:6] * dt + 0.5 * a_w * dt * dt
        x[3:6] += a_w * dt
        F = np.eye(9)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R * dt
        F[0:3, 6:9] = -0.5 * R * dt * dt
        qa = self.ep.accel_psd**2 * dt
        qb = self.ep.bias_psd**2 * dt
        Q = np.zeros((9, 9))
        Q[0:3, 0:3] = np.eye(3) * qa * dt * dt / 3.0
        Q[0:3, 3:6] = Q[3:6, 0:3] = np.eye(3) * qa * dt / 2.0
        Q[3:6, 3:6] = np.eye(3) * qa
        Q[6:9, 6:9] = np.eye(3) * qb
        self.P = F @ self.P @ F.T + Q
        self.t = t
        self.history.append((t, x.copy()))

    def _update(self, z, H, Rm, x_ref=None, gate: float = 5.0, name: str = ""):
        x_ref = self.x if x_ref is None else x_ref
        y = z - H @ x_ref
        S = H @ self.P @ H.T + Rm
        d2 = float(y @ np.linalg.solve(S, y))
        self.innovations[name] = d2
        if d2 > gate**2 * len(y):  # chi-square style gate
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(9) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ Rm @ K.T
        return True

    def update_range(self, r: float, q: np.ndarray, sigma: float):
        R = quat_to_rot(q)
        if R[2, 2] < np.cos(np.deg2rad(25.0)):
            return False
        H = np.zeros((1, 9))
        H[0, 2] = 1.0
        return self._update(np.array([r * R[2, 2]]), H, np.array([[sigma**2]]), name="range")

    def update_flow(self, v_xy: np.ndarray, sigma: float):
        H = np.zeros((2, 9))
        H[0, 3] = H[1, 4] = 1.0
        return self._update(v_xy, H, np.eye(2) * sigma**2, name="flow")

    def update_marker(self, p_xy: np.ndarray, t_capture: float, sigma: float):
        x_past = self.x
        if self.history:
            ts = np.array([h[0] for h in self.history])
            x_past = self.history[int(np.argmin(np.abs(ts - t_capture)))][1]
        H = np.zeros((2, 9))
        H[0, 0] = H[1, 1] = 1.0
        return self._update(p_xy, H, np.eye(2) * sigma**2, x_ref=x_past, gate=8.0, name="marker")
