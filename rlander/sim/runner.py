"""Closed-loop episode runner: truth dynamics + sensors + flight controller + mission."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..control.flight_controller import FlightController, ResidualFn
from ..dynamics import QuadrotorDynamics
from ..math3d import quat_from_euler, tilt_angle
from ..mission import LandingMission, ScriptedMission
from ..mission.scripted import random_plan
from ..params import Config
from .metrics import landing_metrics
from .sensors import SensorSuite


def make_dynamics(cfg: Config, rng: np.random.Generator):
    if cfg.sim.backend == "mujoco":
        from ..backends.mujoco_backend import MujocoQuadrotor

        return MujocoQuadrotor(cfg.vehicle, cfg.ground_effect, rng)
    return QuadrotorDynamics(cfg.vehicle, cfg.ground_effect, rng)


@dataclass
class Episode:
    cfg: Config
    log: list[dict] = field(default_factory=list)  # 200 Hz, controller + truth
    events: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    crashed: bool = False

    def array(self, key: str) -> np.ndarray:
        return np.array([r[key] for r in self.log])


def run_episode(
    cfg: Config,
    mission: str = "landing",
    residual_fn: ResidualFn | None = None,
    alpha: float = 0.0,
    seed: int = 0,
    start: np.ndarray | None = None,
    yaw: float | None = None,
    max_time: float | None = None,
    marker_source=None,
) -> Episode:
    rng = np.random.default_rng(seed)
    vp = cfg.vehicle
    dt = cfg.sim.dt
    max_time = max_time or cfg.sim.duration

    dyn = make_dynamics(cfg, rng)
    sensors = SensorSuite(cfg.sensors, vp, rng)
    if marker_source is not None:
        sensors.marker_source = marker_source

    yaw = rng.uniform(-np.pi, np.pi) if yaw is None else yaw
    if start is None:
        if mission == "landing":
            start = np.array([*rng.uniform(-1.0, 1.0, 2), cfg.landing.search_height + vp.gear_height])
        else:
            start = np.array([0.0, 0.0, 0.6 + vp.gear_height])
    q0 = quat_from_euler(0.0, 0.0, yaw)
    dyn.reset(p=start, q=q0)

    p0_est = start + np.array([*rng.normal(0, 0.3, 2), rng.normal(0, 0.05)])
    fc = FlightController(cfg, p0=p0_est, q0=q0, residual_fn=residual_fn, alpha=alpha, truth_attitude=True)
    if mission == "landing":
        fc.mission = LandingMission(cfg.landing, vp.gear_height, p0_est, yaw=yaw)
    else:
        fc.mission = ScriptedMission(random_plan(rng, vp.gear_height), p0_est, yaw=yaw)

    ep = Episode(cfg)
    div_range = int(round(1.0 / (cfg.sensors.range_rate * dt)))
    div_flow = int(round(1.0 / (cfg.sensors.flow_rate * dt)))
    div_cam = int(round(1.0 / (cfg.sensors.marker_rate * dt)))
    n_steps = int(max_time / dt)
    t_disarm = None

    for k in range(n_steps):
        t = k * dt
        imu = sensors.imu(dyn, dt)
        rpm = sensors.esc_rpm(dyn)
        n_log = len(fc.log)
        cmd = fc.on_imu(imu, rpm, t, truth_q=dyn.q)
        if len(fc.log) > n_log:
            rec = fc.log[-1]
            rec.update(
                p=dyn.p.copy(),
                v=dyn.v.copy(),
                q=dyn.q.copy(),
                w=dyn.w.copy(),
                omega_true=dyn.omega.copy(),
                true_residual=dyn.true_residual.copy(),
                ge_force=dyn.ge_force.copy(),
                ge_factors=dyn.ge_factors.copy(),
                contact=bool(dyn.in_contact),
                clearance=float(dyn.clearance()),
            )
            ep.log.append(rec)
        if k % div_range == 0:
            fc.on_range(sensors.rangefinder(dyn))
        if k % div_flow == 0:
            fc.on_flow(sensors.optical_flow(dyn))
        if k % div_cam == 0:
            sensors.capture_marker(dyn)
        for m in sensors.pop_marker(t):
            fc.on_marker(m)
        dyn.step(cmd, dt)

        if tilt_angle(dyn.q) > np.deg2rad(80) or dyn.p[2] < -0.3 or not np.all(np.isfinite(dyn.p)):
            ep.crashed = True
            break
        state = getattr(fc.mission, "state", "")
        if state == "DISARMED" and t_disarm is None:
            t_disarm = t
        if t_disarm is not None and t - t_disarm > 0.75:
            break
        if mission != "landing" and getattr(fc.mission, "done", False):
            break

    ep.events = getattr(fc.mission, "events", [])
    if mission == "landing":
        ep.metrics = landing_metrics(ep, cfg)
    ep.metrics["crashed"] = ep.crashed
    return ep
