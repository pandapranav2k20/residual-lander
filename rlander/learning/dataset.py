"""Turn flight logs into (features, residual-force labels).

Label (world frame, Newtons), computed only from onboard signals, exactly as on hardware:

    f_a = m_est R a_imu  -  R e3 k_T,est sum_i Omega_i^2

The accelerometer measures specific force (everything but gravity), so no gravity model
is needed. m_est and k_T,est are the controller's own (imperfect) estimates, so the label
is "whatever force the controller's nominal model does not explain": ground effect, rotor
drag, and calibration errors together.

The accelerometer is low-passed with a zero-phase Butterworth (filtfilt), which is only
possible offline; that removes motor vibration without delaying the labels.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from ..math3d import E3, quat_to_rot
from ..params import Config

FEATURE_NAMES = ["h", "v_x", "v_y", "v_z", "b3_x", "b3_y", "b3_z", "Omega_1", "Omega_2", "Omega_3", "Omega_4"]


def residual_labels(acc_body: np.ndarray, q: np.ndarray, omega: np.ndarray, cfg: Config) -> np.ndarray:
    m_est = cfg.vehicle.mass * cfg.control.mass_est_scale
    k_est = cfg.vehicle.k_thrust * cfg.control.k_thrust_est_scale
    out = np.empty((len(acc_body), 3))
    for i in range(len(acc_body)):
        R = quat_to_rot(q[i])
        out[i] = m_est * (R @ acc_body[i]) - R @ E3 * k_est * np.sum(omega[i] ** 2)
    return out


def build_dataset(episodes, cfg: Config, cutoff_hz: float = 6.0):
    """Returns dict with X [N,11], Y [N,3] (labels), Y_true [N,3] (simulator truth, for analysis only),
    group [N] (episode index, for leakage-free splits) and clearance [N]."""
    fs = cfg.control.velocity_hz
    b, a = butter(2, cutoff_hz / (fs / 2))
    Xs, Ys, Ts, Gs, Cs = [], [], [], [], []
    for gi, ep in enumerate(episodes):
        if len(ep.log) < 50:
            continue
        acc = ep.array("acc_body")
        acc_f = filtfilt(b, a, acc, axis=0)
        q = ep.array("q_est")
        om = ep.array("rotor_omega")
        X = ep.array("features")
        Y = residual_labels(acc_f, q, om, cfg)
        Yt = ep.array("true_residual")
        clr_est = X[:, 0] - cfg.vehicle.gear_height
        contact = ep.array("contact")
        # Keep airborne samples only. On hardware: estimated clearance + no spool-down state.
        states = np.array([r["state"] for r in ep.log])
        keep = (clr_est > 0.015) & ~np.isin(states, ["TOUCHDOWN", "DISARMED"])
        # Drop samples whose filter window touches a contact (filtfilt smears the impact).
        near_contact = np.convolve(contact.astype(float), np.ones(41), mode="same") > 0
        keep &= ~near_contact
        keep[:20] = False  # filter start-up
        keep[-20:] = False
        Xs.append(X[keep])
        Ys.append(Y[keep])
        Ts.append(Yt[keep])
        Gs.append(np.full(keep.sum(), gi))
        Cs.append(ep.array("clearance")[keep])
    return dict(
        X=np.concatenate(Xs).astype(np.float32),
        Y=np.concatenate(Ys).astype(np.float32),
        Y_true=np.concatenate(Ts).astype(np.float32),
        group=np.concatenate(Gs),
        clearance=np.concatenate(Cs).astype(np.float32),
        feature_names=np.array(FEATURE_NAMES),
    )
