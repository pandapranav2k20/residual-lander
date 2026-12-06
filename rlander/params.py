"""Vehicle, sensor, controller and simulation parameters.

Defaults describe a ~2 kg, 500 mm (X500-class) quadrotor with 10-inch props on 4S,
the airframe listed in the design doc. Every value can be overridden from YAML
(see configs/default.yaml) so experiments are reproducible from a single file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass
class VehicleParams:
    mass: float = 2.0  # kg
    inertia: tuple = (0.022, 0.022, 0.040)  # kg m^2 (diagonal)
    arm_length: float = 0.25  # m, center to rotor axis (500 mm wheelbase)
    prop_radius: float = 0.127  # m (10-inch prop)
    k_thrust: float = 1.36e-5  # N / (rad/s)^2 ; hover at ~600 rad/s
    k_torque_ratio: float = 0.016  # m ; yaw drag torque = ratio * thrust
    omega_min: float = 80.0  # rad/s (motors keep spinning when armed)
    omega_max: float = 950.0  # rad/s (~2.5 thrust-to-weight)
    motor_tau: float = 0.035  # s, first-order motor + prop time constant
    rotor_z_offset: float = 0.02  # m, rotor plane above body origin
    gear_height: float = 0.12  # m, body origin above ground when landed
    drag_coeff: tuple = (0.25, 0.25, 0.35)  # N/(m/s), body-frame linear rotor drag
    # Landing-gear contact (4 feet, spring-damper + viscous friction)
    foot_offset: float = 0.15  # m, feet at (+-a, +-a, -gear_height)
    contact_k: float = 6000.0  # N/m per foot
    contact_c: float = 120.0  # N s/m per foot
    contact_mu: float = 0.8  # Coulomb limit
    contact_visc: float = 60.0  # N s/m tangential


@dataclass
class GroundEffectParams:
    enabled: bool = True
    model: str = "sanchez_cuevas"  # or "cheeseman_bennett"
    k_body: float = 2.0  # empirical body-lift coefficient (K_b)
    v_ref: float = 2.5  # m/s, horizontal speed that washes the effect out
    z_min_ratio: float = 0.5  # clamp rotor height at this * R (model validity)


@dataclass
class SensorParams:
    imu_rate: float = 1000.0
    gyro_noise: float = 0.01  # rad/s, 1-sigma per sample
    gyro_bias: float = 0.01  # rad/s, 1-sigma initial bias
    accel_noise: float = 0.15  # m/s^2
    accel_bias: float = 0.08  # m/s^2
    gyro_vibration: float = 0.25  # rad/s amplitude at rotor frequency
    accel_vibration: float = 1.5  # m/s^2 amplitude at rotor frequency
    mag_noise: float = 0.02  # unit-field fraction
    range_rate: float = 50.0
    range_noise: float = 0.004  # m
    range_min: float = 0.04
    range_max: float = 4.0
    flow_rate: float = 50.0
    flow_noise: float = 0.03  # m/s at 1 m, scales with height
    marker_rate: float = 30.0
    marker_latency: float = 0.04  # s capture -> measurement
    marker_noise: float = 0.01  # m at 1 m, scales with height
    marker_dropout: float = 0.05
    marker_fov_deg: float = 80.0
    marker_min_height: float = 0.30  # below this the marker overfills the frame
    rpm_noise: float = 0.01  # fractional, ESC eRPM telemetry


@dataclass
class ControlParams:
    rate_hz: float = 1000.0
    attitude_hz: float = 500.0
    velocity_hz: float = 200.0
    position_hz: float = 50.0
    # Rate loop (torque per rad/s), per axis
    rate_kp: tuple = (0.30, 0.30, 0.25)
    rate_ki: tuple = (0.40, 0.40, 0.20)
    rate_kd: tuple = (0.004, 0.004, 0.0)
    rate_i_limit: float = 0.3  # N m
    gyro_lpf_hz: float = 90.0
    dterm_lpf_hz: float = 60.0
    rpm_notch: bool = True
    notch_q: float = 3.0
    # Attitude loop (rad/s per rad)
    att_kp: tuple = (6.0, 6.0, 3.0)
    max_rate: tuple = (3.5, 3.5, 1.5)  # rad/s
    yaw_weight: float = 0.4
    # Velocity loop (per unit mass: m/s^2 per m/s)
    vel_kp: tuple = (1.8, 1.8, 4.0)
    vel_ki: tuple = (0.6, 0.6, 2.0)
    vel_kd: tuple = (0.0, 0.0, 0.0)
    vel_i_limit: float = 3.0  # m/s^2
    max_tilt_deg: float = 30.0
    thrust_min_frac: float = 0.1  # of max collective
    thrust_max_frac: float = 0.9
    # Position loop (1/s)
    pos_kp: tuple = (1.0, 1.0, 1.5)
    max_vel_xy: float = 1.5
    max_vel_up: float = 1.5
    max_vel_down: float = 1.0
    # Controller's own model of the vehicle (deliberately imperfect)
    k_thrust_est_scale: float = 0.97  # thrust-stand calibration error
    mass_est_scale: float = 1.02


@dataclass
class EstimatorParams:
    attitude: str = "mahony"  # "mahony" or "truth"
    mahony_kp: float = 0.3
    mahony_ki: float = 0.01
    ekf_rate: float = 200.0
    accel_psd: float = 0.6  # m/s^2 process noise
    bias_psd: float = 0.01
    history_s: float = 0.3


@dataclass
class LandingParams:
    search_height: float = 2.5
    acquire_frames: int = 5
    center_tol: float = 0.10  # m
    center_speed_tol: float = 0.12  # m/s
    center_hold_s: float = 1.0
    descend_fast: float = 0.5  # m/s above slow_height
    descend_slow: float = 0.3  # m/s below slow_height
    slow_height: float = 1.0  # m clearance
    final_height: float = 0.30  # m clearance where vision drops out
    final_speed: float = 0.2  # m/s
    lost_timeout: float = 1.0  # s
    abort_climb: float = 0.5  # m
    touchdown_clearance: float = 0.025  # m
    touchdown_hold_s: float = 0.15
    spool_down_s: float = 0.5


@dataclass
class SimParams:
    dt: float = 0.001  # physics + rate loop (1 kHz)
    duration: float = 25.0
    seed: int = 0
    backend: str = "numpy"  # "numpy" or "mujoco"


@dataclass
class Config:
    vehicle: VehicleParams = field(default_factory=VehicleParams)
    ground_effect: GroundEffectParams = field(default_factory=GroundEffectParams)
    sensors: SensorParams = field(default_factory=SensorParams)
    control: ControlParams = field(default_factory=ControlParams)
    estimator: EstimatorParams = field(default_factory=EstimatorParams)
    landing: LandingParams = field(default_factory=LandingParams)
    sim: SimParams = field(default_factory=SimParams)

    def to_dict(self) -> dict:
        return asdict(self)


def _update(dc, values: dict):
    for f in fields(dc):
        if f.name not in values:
            continue
        cur = getattr(dc, f.name)
        new = values[f.name]
        if is_dataclass(cur):
            _update(cur, new)
        elif isinstance(cur, tuple):
            setattr(dc, f.name, tuple(new))
        else:
            setattr(dc, f.name, type(cur)(new) if cur is not None else new)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path is not None:
        with open(path) as fh:
            _update(cfg, yaml.safe_load(fh) or {})
    if overrides:
        _update(cfg, overrides)
    return cfg


def vec(t) -> np.ndarray:
    return np.asarray(t, dtype=float)
