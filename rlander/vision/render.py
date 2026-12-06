"""Synthetic 64x64 grayscale views of the landing pad from the downward camera.

This stands in for the STM32N6 camera pipeline output (DCMIPP crop + downscale +
grayscale). It is a ray-cast renderer: every pixel's ray is intersected with the
ground plane and shaded from a procedural pad + background texture, rendered at 2x and
box-filtered for anti-aliasing, then degraded with exposure, gamma, blur and noise.

Camera frame (pinhole, looking straight down the body -z axis):
    x_cam = -y_body (image right),  y_cam = -x_body (image down),  z_cam = -z_body (forward)

Marker: 0.5 m square at the world origin with a nested inner marker (so something is
still visible in the last half metre) and an orientation notch.

Labels: presence, marker centre (u, v) in [-1, 1] image coordinates, apparent size s
(marker width / image half-width).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from ..math3d import quat_from_euler, quat_to_rot

R_BODY_CAM = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # columns: cam axes in body


@dataclass
class CameraModel:
    size: int = 64
    fov_deg: float = 80.0
    supersample: int = 2
    marker_size: float = 0.5

    @property
    def tan_half(self) -> float:
        return float(np.tan(np.deg2rad(self.fov_deg / 2)))


def marker_pattern(x: np.ndarray, y: np.ndarray, s: float) -> np.ndarray:
    """Reflectance in [0,1] of the pad at world (x, y); nan outside the pad."""
    a = np.maximum(np.abs(x), np.abs(y)) / (s / 2)  # 0 at centre, 1 at edge
    out = np.full(x.shape, np.nan)
    inside = a <= 1.0
    val = np.where(a > 0.80, 0.05, np.where(a > 0.62, 0.95, np.where(a > 0.30, 0.05, np.where(a > 0.18, 0.95, 0.05))))
    # orientation notch: white square in the +x,+y quadrant of the black band
    notch = (x > 0.42 * s / 2) & (x < 0.58 * s / 2) & (y > 0.42 * s / 2) & (y < 0.58 * s / 2)
    val = np.where(notch, 0.95, val)
    out[inside] = val[inside]
    return out


def background(x: np.ndarray, y: np.ndarray, params: dict) -> np.ndarray:
    base = params["base"]
    tex = np.zeros_like(x)
    for amp, kx, ky, ph in params["waves"]:
        tex += amp * np.sin(kx * x + ky * y + ph)
    if params["tiles"] > 0:
        g = params["tiles"]
        lines = (np.abs(((x / g) % 1.0) - 0.5) > 0.47) | (np.abs(((y / g) % 1.0) - 0.5) > 0.47)
        tex = np.where(lines, tex - 0.25, tex)
    for cx, cy, half, val in params["decoys"]:
        m = (np.abs(x - cx) < half) & (np.abs(y - cy) < half)
        tex = np.where(m, val - base, tex)
    return np.clip(base + tex, 0.0, 1.0)


def random_background(rng: np.random.Generator) -> dict:
    waves = [(rng.uniform(0.02, 0.12), rng.uniform(-8, 8), rng.uniform(-8, 8), rng.uniform(0, 6.28)) for _ in range(4)]
    decoys = []
    for _ in range(rng.integers(0, 4)):
        c = rng.uniform(-3, 3, 2)
        if np.linalg.norm(c) > 0.8:
            decoys.append((c[0], c[1], rng.uniform(0.1, 0.35), rng.choice([0.05, 0.9])))
    return dict(base=rng.uniform(0.25, 0.75), waves=waves, tiles=rng.choice([0.0, 0.0, 0.3, 0.6]), decoys=decoys)


def render_view(p_cam: np.ndarray, q_body: np.ndarray, cam: CameraModel, rng: np.random.Generator, bg: dict | None = None, degrade: bool = True):
    """Returns (uint8 image [size,size], label dict)."""
    n = cam.size * cam.supersample
    th = cam.tan_half
    c = (np.arange(n) + 0.5) / n * 2 - 1
    u, v = np.meshgrid(c, c)  # u along image x (columns), v along image y (rows)
    d_cam = np.stack([u * th, v * th, np.ones_like(u)], axis=-1)
    R_wb = quat_to_rot(q_body)
    R_wc = R_wb @ R_BODY_CAM
    d_w = d_cam @ R_wc.T
    dz = d_w[..., 2]
    t = np.where(dz < -1e-6, -p_cam[2] / np.minimum(dz, -1e-6), np.inf)
    gx = p_cam[0] + t * d_w[..., 0]
    gy = p_cam[1] + t * d_w[..., 1]
    bg = bg or random_background(rng)
    img = background(gx, gy, bg)
    pad = marker_pattern(gx, gy, cam.marker_size)
    img = np.where(np.isnan(pad), img, pad)
    img = np.where(np.isinf(t), 0.6, img)  # sky (never seen in practice)
    img = img.reshape(cam.size, cam.supersample, cam.size, cam.supersample).mean(axis=(1, 3))

    if degrade:
        img = img * rng.uniform(0.6, 1.3) + rng.uniform(-0.1, 0.1)
        img = np.clip(img, 0, 1) ** rng.uniform(0.7, 1.4)
        if rng.random() < 0.5:
            img = gaussian_filter(img, rng.uniform(0.3, 1.2))
        img = img + rng.normal(0, rng.uniform(0.005, 0.04), img.shape)
    img8 = np.clip(img * 255, 0, 255).astype(np.uint8)

    # Label: project the marker centre
    m_c = R_wc.T @ (np.zeros(3) - p_cam)
    present = m_c[2] > 0.05
    lab = dict(present=0.0, u=0.0, v=0.0, s=0.0)
    if present:
        uu = m_c[0] / m_c[2] / th
        vv = m_c[1] / m_c[2] / th
        s = cam.marker_size / m_c[2] / th
        if abs(uu) < 0.95 and abs(vv) < 0.95:
            lab = dict(present=1.0, u=float(uu), v=float(vv), s=float(s))
    return img8, lab


def sample_training_pose(rng: np.random.Generator):
    """Random camera pose for dataset generation (heights 0.3-5 m, tilt up to 20 deg)."""
    h = float(np.exp(rng.uniform(np.log(0.35), np.log(5.0))))
    if rng.random() < 0.7:  # mostly marker in view
        off = rng.normal(0, 0.45 * h, 2)
    else:
        off = rng.uniform(-3 * h, 3 * h, 2)
    q = quat_from_euler(*np.deg2rad(rng.normal(0, 8, 2)).clip(-20, 20), rng.uniform(-np.pi, np.pi))
    return np.array([off[0], off[1], h]), q


def pixel_to_ground(u: float, v: float, q_body: np.ndarray, height: float, cam: CameraModel) -> np.ndarray:
    """Marker centre (u, v) -> marker position relative to the camera, world x/y.

    Ray through the pixel, rotated to the world with the (estimated) attitude,
    intersected with the ground at the rangefinder height.
    """
    d_cam = np.array([u * cam.tan_half, v * cam.tan_half, 1.0])
    d_w = quat_to_rot(q_body) @ R_BODY_CAM @ d_cam
    if d_w[2] > -1e-3:
        return np.array([np.nan, np.nan])
    t = height / -d_w[2]
    return t * d_w[:2]
