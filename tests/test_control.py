import numpy as np

from rlander.control import AttitudeController, Mixer
from rlander.control.filters import Biquad
from rlander.math3d import quat_from_euler
from rlander.params import ControlParams, VehicleParams, load_config
from rlander.sim import run_episode


def test_mixer_reproduces_wrench_when_unsaturated():
    vp, cp = VehicleParams(), ControlParams()
    mx = Mixer(vp, cp)
    T, tau = 20.0, np.array([0.2, -0.1, 0.02])
    f = mx.allocate(T, tau)
    assert np.allclose(mx.A @ f, [T, *tau], atol=1e-9)
    assert not mx.saturated.any()


def test_mixer_keeps_roll_pitch_over_yaw():
    vp, cp = VehicleParams(), ControlParams()
    mx = Mixer(vp, cp)
    f = mx.allocate(35.0, np.array([0.8, 0.0, 0.5]))
    w = mx.A @ f
    assert w[1] > 0.75  # roll torque kept
    assert w[3] < 0.5 and mx.saturated[2]  # yaw gave way


def test_attitude_error_points_the_right_way():
    att = AttitudeController(ControlParams())
    q = np.array([1.0, 0, 0, 0])
    q_des = quat_from_euler(0.2, 0.0, 0.0)  # roll right
    w = att.update(q, q_des, np.zeros(3))
    assert w[0] > 0 and abs(w[1]) < 1e-9


def test_notch_removes_tone():
    fs, f0 = 1000.0, 110.0
    bq = Biquad(1).set_notch(f0, fs, 3.0)
    t = np.arange(2000) / fs
    x = np.sin(2 * np.pi * f0 * t)
    y = np.array([bq(np.array([xi]))[0] for xi in x])
    assert np.std(y[1000:]) < 0.05 * np.std(x[1000:])


def test_closed_loop_landing_succeeds():
    cfg = load_config()
    ep = run_episode(cfg, "landing", seed=3, max_time=35.0)
    m = ep.metrics
    assert m["landed"] and not m["crashed"]
    assert m["xy_error"] < 0.15
    assert m["touchdown_vz"] > -0.4
