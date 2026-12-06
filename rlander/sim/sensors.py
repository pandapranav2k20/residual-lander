"""Sensor models matching the hardware in the design doc.

IMU (ICM-42688-P class)    1 kHz, white noise + constant bias + motor vibration
Magnetometer               heading reference (unit field, noisy)
ESC telemetry (AM32 BDShot) per-motor RPM, 1 % noise, one-sample delay
Rangefinder (VL53L1X class) 50 Hz, slant range along -body z, 4 cm .. 4 m
Optical flow (PMW3901 class) 50 Hz, horizontal velocity, noise grows with height
Marker (vision)            30 Hz, 40 ms latency, FOV limited, drops out < 0.3 m
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..math3d import quat_to_rot
from ..params import SensorParams, VehicleParams


@dataclass
class ImuSample:
    t: float
    gyro: np.ndarray
    accel: np.ndarray
    mag: np.ndarray | None = None


@dataclass
class MarkerMeasurement:
    t_capture: float
    t_available: float
    p_xy: np.ndarray  # drone position relative to the marker (world x, y)
    sigma: float
    confidence: float = 1.0


class SensorSuite:
    def __init__(self, sp: SensorParams, vp: VehicleParams, rng: np.random.Generator):
        self.sp = sp
        self.vp = vp
        self.rng = rng
        self.gyro_bias = rng.normal(0.0, sp.gyro_bias, 3)
        self.accel_bias = rng.normal(0.0, sp.accel_bias, 3)
        self.rotor_phase = rng.uniform(0, 2 * np.pi, 4)
        self.vib_dir_g = rng.normal(size=(4, 3))
        self.vib_dir_a = rng.normal(size=(4, 3))
        self.vib_dir_g /= np.linalg.norm(self.vib_dir_g, axis=1, keepdims=True)
        self.vib_dir_a /= np.linalg.norm(self.vib_dir_a, axis=1, keepdims=True)
        self._rpm_prev = None
        self._marker_queue: list[MarkerMeasurement] = []
        self.marker_source = None  # optional callable(dyn, t) -> MarkerMeasurement | None (CNN path)

    # ------------------------------------------------------------- IMU / ESC
    def imu(self, dyn, dt: float) -> ImuSample:
        sp = self.sp
        self.rotor_phase = (self.rotor_phase + dyn.omega * dt) % (2 * np.pi)
        s = np.sin(self.rotor_phase)[:, None]
        vib_g = sp.gyro_vibration * (s * self.vib_dir_g).sum(axis=0) / 2.0
        vib_a = sp.accel_vibration * (s * self.vib_dir_a).sum(axis=0) / 2.0
        gyro = dyn.w + self.gyro_bias + self.rng.normal(0.0, sp.gyro_noise, 3) + vib_g
        accel = dyn.spec_force_body + self.accel_bias + self.rng.normal(0.0, sp.accel_noise, 3) + vib_a
        # Magnetometer: unit field along world +x with a small dip, plus noise.
        R = quat_to_rot(dyn.q)
        mag = R.T @ np.array([0.9, 0.0, -0.44]) + self.rng.normal(0.0, sp.mag_noise, 3)
        return ImuSample(dyn.t, gyro, accel, mag)

    def esc_rpm(self, dyn) -> np.ndarray:
        """Rotor speed telemetry (rad/s) with one-sample delay."""
        meas = dyn.omega * (1.0 + self.rng.normal(0.0, self.sp.rpm_noise, 4))
        out = meas if self._rpm_prev is None else self._rpm_prev
        self._rpm_prev = meas
        return out

    # ------------------------------------------------------------- height / flow
    def rangefinder(self, dyn) -> float | None:
        R = quat_to_rot(dyn.q)
        cos_tilt = R[2, 2]
        if cos_tilt < 0.5:
            return None
        r = dyn.p[2] / cos_tilt
        if r < self.sp.range_min or r > self.sp.range_max:
            return None
        return float(r + self.rng.normal(0.0, self.sp.range_noise))

    def optical_flow(self, dyn) -> np.ndarray | None:
        h = dyn.p[2]
        if h < 0.08 or h > self.sp.range_max:
            return None
        sigma = self.sp.flow_noise * max(h, 0.2)
        return dyn.v[:2] + self.rng.normal(0.0, sigma, 2)

    # ------------------------------------------------------------- marker
    def capture_marker(self, dyn) -> None:
        """Called at the camera rate; queues a measurement delivered after latency."""
        if self.marker_source is not None:
            m = self.marker_source(dyn, dyn.t)
            if m is not None:
                self._marker_queue.append(m)
            return
        sp = self.sp
        clearance = dyn.p[2] - self.vp.gear_height
        if clearance < sp.marker_min_height or self.rng.random() < sp.marker_dropout:
            return
        R = quat_to_rot(dyn.q)
        to_marker = -dyn.p  # marker at world origin, on the ground
        cam_axis = -R[:, 2]
        cosang = np.dot(to_marker, cam_axis) / (np.linalg.norm(to_marker) + 1e-9)
        if cosang < np.cos(np.deg2rad(sp.marker_fov_deg / 2.0 - 5.0)):
            return
        sigma = sp.marker_noise * max(dyn.p[2], 0.3)
        p_xy = dyn.p[:2] + self.rng.normal(0.0, sigma, 2)
        self._marker_queue.append(MarkerMeasurement(dyn.t, dyn.t + sp.marker_latency, p_xy, sigma))

    def pop_marker(self, t: float) -> list[MarkerMeasurement]:
        ready = [m for m in self._marker_queue if m.t_available <= t]
        self._marker_queue = [m for m in self._marker_queue if m.t_available > t]
        return ready
