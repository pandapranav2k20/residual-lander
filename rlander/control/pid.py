"""Vector PID with integrator clamping, conditional integration and D-on-measurement."""

from __future__ import annotations

import numpy as np


class PID:
    def __init__(self, kp, ki, kd, i_limit: float, dt: float):
        self.kp = np.asarray(kp, dtype=float)
        self.ki = np.asarray(ki, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.i_limit = i_limit
        self.dt = dt
        self.integral = np.zeros_like(self.kp)
        self.prev_meas = None
        self.frozen = False

    def reset(self):
        self.integral[:] = 0.0
        self.prev_meas = None

    def __call__(self, setpoint: np.ndarray, measurement: np.ndarray, d_measurement: np.ndarray | None = None, saturated: np.ndarray | None = None) -> np.ndarray:
        err = setpoint - measurement
        if not self.frozen:
            inc = self.ki * err * self.dt
            if saturated is not None:  # conditional integration (anti-windup)
                inc = np.where(saturated & (np.sign(inc) == np.sign(self.integral)), 0.0, inc)
            self.integral = np.clip(self.integral + inc, -self.i_limit, self.i_limit)
        if d_measurement is None:
            d_measurement = np.zeros_like(err) if self.prev_meas is None else (measurement - self.prev_meas) / self.dt
        self.prev_meas = np.array(measurement, dtype=float)
        return self.kp * err + self.integral - self.kd * d_measurement
