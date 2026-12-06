"""Landing state machine (50 Hz), as specified in the design doc.

SEARCH -> CENTER -> DESCEND -> FINAL -> TOUCHDOWN -> DISARMED
              ^         |
              +- ABORT -+   (marker lost / large error: stop, climb, re-center)

Setpoints are shaped with a jerk-free-ish rate limiter: the velocity feedforward ramps
with a bounded acceleration and that acceleration is passed down as a_ff.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from ..control.flight_controller import Setpoint
from ..params import LandingParams


class State(str, Enum):
    SEARCH = "SEARCH"
    CENTER = "CENTER"
    DESCEND = "DESCEND"
    FINAL = "FINAL"
    ABORT = "ABORT"
    TOUCHDOWN = "TOUCHDOWN"
    DISARMED = "DISARMED"


class LandingMission:
    A_MAX = 0.6  # m/s^2 setpoint acceleration limit

    def __init__(self, lp: LandingParams, gear_height: float, p_start: np.ndarray, yaw: float = 0.0):
        self.lp = lp
        self.gear = gear_height
        self.state = State.SEARCH
        self.t_state = 0.0
        self.sp = Setpoint(p=np.array(p_start, dtype=float), yaw=yaw)
        self.p_ref = np.array(p_start, dtype=float)
        self.v_ref = np.zeros(3)
        self.seen_count = 0
        self.last_seen = -1e9
        self.center_ok_since = None
        self.td_since = None
        self.td_start = None
        self.events: list[tuple[float, str]] = [(0.0, State.SEARCH.value)]
        self.search_wps = [np.array(p_start[:2]) + d for d in ([0, 0], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1])]
        self.search_idx = 0
        self.v_filt = np.zeros(3)

    # ------------------------------------------------------------------ hooks
    def marker_seen(self, t: float):
        self.seen_count = self.seen_count + 1 if t - self.last_seen < 0.2 else 1
        self.last_seen = t

    def _go(self, s: State, t: float):
        self.state = s
        self.t_state = t
        self.events.append((t, s.value))

    # ------------------------------------------------------------------ shaping
    def _track(self, target_p: np.ndarray, max_v: np.ndarray, dt: float, skip_z: bool = False):
        """Move p_ref toward target with speed and acceleration limits; feed v and a forward."""
        err = target_p - self.p_ref
        v_target = np.clip(err * 1.2, -max_v, max_v)
        dv = np.clip(v_target - self.v_ref, -self.A_MAX * dt, self.A_MAX * dt)
        if skip_z:
            dv[2] = 0.0
        a = dv / dt
        self.v_ref = self.v_ref + dv
        self.p_ref = self.p_ref + self.v_ref * dt
        return a

    def _vz_profile(self, vz_target: float, dt: float) -> float:
        dv = np.clip(vz_target - self.v_ref[2], -self.A_MAX * dt, self.A_MAX * dt)
        self.v_ref[2] += dv
        return dv / dt

    # ------------------------------------------------------------------ main
    def update(self, fc, t: float) -> Setpoint:
        lp = self.lp
        dt = 1.0 / fc.cfg.control.position_hz
        p = fc.ekf.p
        v = fc.ekf.v
        self.v_filt += 0.15 * (v - self.v_filt)  # ~1.2 Hz low-pass for the "settled" checks
        h = fc.clearance
        sp = self.sp
        sp.vertical_velocity_only = False
        sp.freeze_integrators = False
        marker_fresh = (t - self.last_seen) < lp.lost_timeout

        if self.state == State.SEARCH:
            target = np.array([*self.search_wps[self.search_idx], lp.search_height + self.gear])
            if np.linalg.norm(self.p_ref[:2] - target[:2]) < 0.1 and t - self.t_state > 1.0:
                self.search_idx = (self.search_idx + 1) % len(self.search_wps)
            a = self._track(target, np.array([0.5, 0.5, 0.5]), dt)
            if self.seen_count >= lp.acquire_frames:
                self.p_ref = p.copy()
                self.v_ref = v.copy() * 0.0
                self._go(State.CENTER, t)

        elif self.state == State.CENTER:
            target = np.array([0.0, 0.0, self.p_ref[2]])
            a = self._track(target, np.array([0.6, 0.6, 0.3]), dt)
            ok = np.linalg.norm(p[:2]) < lp.center_tol and np.linalg.norm(self.v_filt[:2]) < lp.center_speed_tol
            self.center_ok_since = (self.center_ok_since or t) if ok else None
            if not marker_fresh and t - self.t_state > 0.5:
                self._abort(t)
            elif self.center_ok_since is not None and t - self.center_ok_since > lp.center_hold_s:
                self._go(State.DESCEND, t)

        elif self.state == State.DESCEND:
            vz = -lp.descend_fast if h > lp.slow_height else -lp.descend_slow
            a = self._track(np.array([0.0, 0.0, self.p_ref[2]]), np.array([0.3, 0.3, 1.0]), dt, skip_z=True)
            a[2] = self._vz_profile(vz, dt)
            self.p_ref[2] = p[2]
            sp.vertical_velocity_only = True
            if not marker_fresh:
                self._abort(t)
            elif np.linalg.norm(p[:2]) > 0.3:
                self._abort(t)
            elif h < lp.final_height:
                self._go(State.FINAL, t)

        elif self.state == State.FINAL:
            a = self._track(np.array([0.0, 0.0, self.p_ref[2]]), np.array([0.2, 0.2, 1.0]), dt, skip_z=True)
            a[2] = self._vz_profile(-lp.final_speed, dt)
            self.p_ref[2] = p[2]
            sp.vertical_velocity_only = True
            touching = h < lp.touchdown_clearance and abs(v[2]) < 0.15
            self.td_since = (self.td_since or t) if touching else None
            if self.td_since is not None and t - self.td_since > lp.touchdown_hold_s:
                self.td_start = t
                self._go(State.TOUCHDOWN, t)

        elif self.state == State.ABORT:
            target = np.array([self.p_ref[0], self.p_ref[1], self.abort_alt])
            a = self._track(target, np.array([0.3, 0.3, 0.5]), dt)
            if abs(p[2] - self.abort_alt) < 0.1:
                self._go(State.CENTER if marker_fresh else State.SEARCH, t)
                self.seen_count = 0 if not marker_fresh else self.seen_count

        elif self.state == State.TOUCHDOWN:
            a = np.zeros(3)
            self.v_ref[:] = 0.0
            sp.vertical_velocity_only = True
            sp.freeze_integrators = True
            sp.spool = max(0.0, 1.0 - (t - self.td_start) / lp.spool_down_s)
            if sp.spool <= 0.0:
                sp.armed = False
                self._go(State.DISARMED, t)
        else:  # DISARMED
            a = np.zeros(3)
            sp.armed = False
            sp.spool = 0.0

        sp.p = self.p_ref.copy()
        sp.v_ff = self.v_ref.copy()
        sp.a_ff = a
        return sp

    def _abort(self, t: float):
        self.abort_alt = self.p_ref[2] + self.lp.abort_climb if self.state != State.SEARCH else self.p_ref[2]
        self.abort_alt = max(self.abort_alt, self.gear + 0.8)
        self._go(State.ABORT, t)
