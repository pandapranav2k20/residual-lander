"""Scripted flights for collecting ground-effect training data.

The flight plan mirrors phase 8 of the build plan: hovers and slow climbs/descents
from a few centimetres up to ~3 rotor diameters, with some horizontal motion so the
network also sees the speed washout. The controller runs with alpha = 0 (no residual),
exactly as it would on the real vehicle before the network exists.
"""

from __future__ import annotations

import numpy as np

from ..control.flight_controller import Setpoint


def random_plan(rng: np.random.Generator, gear: float, n_segments: int = 10):
    plan = []
    xy = np.zeros(2)
    for _ in range(n_segments):
        if rng.random() < 0.65:
            clearance = rng.uniform(0.015, 0.5)
        else:
            clearance = rng.uniform(0.5, 1.8)
        if rng.random() < 0.4:
            xy = np.clip(xy + rng.uniform(-1.5, 1.5, 2), -2.5, 2.5)
        v_xy = rng.uniform(0.2, 1.2)
        v_z = rng.uniform(0.1, 0.5)
        hold = rng.uniform(1.0, 3.0)
        plan.append((np.array([xy[0], xy[1], clearance + gear]), np.array([v_xy, v_xy, v_z]), hold))
    return plan


class ScriptedMission:
    A_MAX = 0.8
    state = "SCRIPTED"

    def __init__(self, plan, p_start: np.ndarray, yaw: float = 0.0):
        self.plan = plan
        self.idx = 0
        self.t_arrive = None
        self.sp = Setpoint(p=np.array(p_start, dtype=float), yaw=yaw)
        self.p_ref = np.array(p_start, dtype=float)
        self.v_ref = np.zeros(3)
        self.done = False

    def marker_seen(self, t: float):
        pass

    def update(self, fc, t: float) -> Setpoint:
        dt = 1.0 / fc.cfg.control.position_hz
        target, vmax, hold = self.plan[min(self.idx, len(self.plan) - 1)]
        err = target - self.p_ref
        v_target = np.clip(err * 1.0, -vmax, vmax)
        dv = np.clip(v_target - self.v_ref, -self.A_MAX * dt, self.A_MAX * dt)
        self.v_ref += dv
        self.p_ref += self.v_ref * dt
        if np.linalg.norm(err) < 0.02 and np.linalg.norm(self.v_ref) < 0.05:
            self.t_arrive = self.t_arrive or t
            if t - self.t_arrive > hold:
                self.idx += 1
                self.t_arrive = None
                self.done = self.idx >= len(self.plan)
        self.sp.p = self.p_ref.copy()
        self.sp.v_ff = self.v_ref.copy()
        self.sp.a_ff = dv / dt
        return self.sp
