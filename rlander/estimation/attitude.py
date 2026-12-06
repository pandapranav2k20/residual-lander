"""Mahony complementary filter with gyro-bias estimation and magnetometer heading.

* Tilt correction from the accelerometer is gated: it is only trusted when the measured
  specific force is close to 1 g, since on a multirotor the accelerometer mostly
  measures thrust, not gravity, during manoeuvres.
* Heading correction uses the horizontal projection of the magnetometer, applied only
  about world z, so a disturbed field cannot tilt the attitude estimate.

Without a heading reference the yaw estimate drifts with gyro bias. The horizontal
velocity loop then works in a rotated frame and, once the error approaches 90 degrees,
spirals out. (The simulator reproduces this; it is why every flight stack fuses a
magnetometer, GNSS heading, or vision heading.)
"""

from __future__ import annotations

import numpy as np

from ..math3d import GRAVITY, quat_integrate, quat_to_rot


class MahonyFilter:
    def __init__(self, kp: float = 0.3, ki: float = 0.01, q0=(1.0, 0.0, 0.0, 0.0), k_mag: float = 0.5):
        self.kp = kp
        self.ki = ki
        self.k_mag = k_mag
        self.q = np.asarray(q0, dtype=float)
        self.bias = np.zeros(3)

    def update(self, gyro: np.ndarray, accel: np.ndarray, dt: float, mag: np.ndarray | None = None) -> np.ndarray:
        R = quat_to_rot(self.q)
        corr = np.zeros(3)
        a_norm = np.linalg.norm(accel)
        if 0.85 * GRAVITY < a_norm < 1.15 * GRAVITY:
            v_est = R.T @ np.array([0.0, 0.0, 1.0])  # predicted "up" in body frame
            corr += self.kp / max(self.kp, 1e-9) * np.cross(accel / a_norm, v_est)
        if mag is not None:
            m_w = R @ mag
            yaw_err = np.arctan2(m_w[1], m_w[0])  # field points along world +x by convention
            corr += (self.k_mag / max(self.kp, 1e-9)) * (R.T @ np.array([0.0, 0.0, -yaw_err]))
        self.bias -= self.ki * corr * dt
        w = gyro - self.bias + self.kp * corr
        self.q = quat_integrate(self.q, w, dt)
        return self.q
