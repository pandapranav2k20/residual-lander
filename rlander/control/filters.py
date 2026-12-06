"""Discrete filters used by the rate loop (same structure as the firmware).

Biquads use the RBJ audio-EQ cookbook formulas in transposed direct form II,
vectorised over the three gyro axes.
"""

from __future__ import annotations

import numpy as np


class Biquad:
    def __init__(self, n: int = 3):
        self.b = np.array([1.0, 0.0, 0.0])
        self.a = np.array([1.0, 0.0, 0.0])
        self.z1 = np.zeros(n)
        self.z2 = np.zeros(n)

    def set_lowpass(self, fc: float, fs: float, q: float = 0.7071):
        w0 = 2 * np.pi * min(fc, 0.45 * fs) / fs
        alpha = np.sin(w0) / (2 * q)
        c = np.cos(w0)
        b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2])
        a = np.array([1 + alpha, -2 * c, 1 - alpha])
        self.b, self.a = b / a[0], a / a[0]
        return self

    def set_notch(self, fc: float, fs: float, q: float):
        w0 = 2 * np.pi * min(fc, 0.45 * fs) / fs
        alpha = np.sin(w0) / (2 * q)
        c = np.cos(w0)
        b = np.array([1.0, -2 * c, 1.0])
        a = np.array([1 + alpha, -2 * c, 1 - alpha])
        self.b, self.a = b / a[0], a / a[0]
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        b, a = self.b, self.a
        y = b[0] * x + self.z1
        self.z1 = b[1] * x - a[1] * y + self.z2
        self.z2 = b[2] * x - a[2] * y
        return y


class PT1:
    """First-order low-pass."""

    def __init__(self, fc: float, fs: float, n: int = 3):
        self.k = 1.0 - np.exp(-2 * np.pi * fc / fs)
        self.y = np.zeros(n)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.y = self.y + self.k * (x - self.y)
        return self.y
