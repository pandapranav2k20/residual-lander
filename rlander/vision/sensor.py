"""In-the-loop CNN marker sensor: render -> MarkerNet -> pixel -> ground position.

Replaces the geometric marker model in SensorSuite when --vision cnn is used, so the
landing runs on what the network actually sees. The pixel-to-ground step uses an
attitude with ~0.5 deg error and the noisy rangefinder height, as onboard.
"""

from __future__ import annotations

import numpy as np
import torch

from ..math3d import quat_from_axis_angle, quat_mul
from ..sim.sensors import MarkerMeasurement
from .net import MarkerNet
from .render import CameraModel, pixel_to_ground, random_background, render_view


class CNNMarkerSensor:
    def __init__(self, model: MarkerNet, cfg, rng: np.random.Generator, threshold: float = 0.8):
        self.model = model.eval()
        self.cfg = cfg
        self.cam = CameraModel(fov_deg=cfg.sensors.marker_fov_deg)
        self.rng = rng
        self.bg = random_background(rng)  # one scene per episode
        self.threshold = threshold
        self.n_frames = 0
        self.n_detect = 0

    @torch.no_grad()
    def __call__(self, dyn, t: float):
        self.n_frames += 1
        img, _ = render_view(dyn.p, dyn.q, self.cam, self.rng, bg=self.bg)
        logits, pos = self.model(torch.as_tensor(img)[None, None])
        p_marker = torch.softmax(logits, dim=1)[0, 1].item()
        if p_marker < self.threshold:
            return None
        u, v, s = pos[0].tolist()
        # height from apparent size, cross-checked against the rangefinder
        h_range = dyn.p[2] + self.rng.normal(0, self.cfg.sensors.range_noise)
        h_size = self.cam.marker_size / (s * self.cam.tan_half) if s > 1e-3 else np.inf
        if abs(h_size - h_range) > 0.35 * h_range + 0.1:
            return None
        q_err = quat_from_axis_angle(self.rng.normal(size=3), np.deg2rad(0.5))
        rel = pixel_to_ground(u, v, quat_mul(dyn.q, q_err), h_range, self.cam)
        if not np.all(np.isfinite(rel)):
            return None
        self.n_detect += 1
        sigma = 0.015 * max(h_range, 0.3)
        lat = self.cfg.sensors.marker_latency
        return MarkerMeasurement(t, t + lat, -rel, sigma, confidence=p_marker)
