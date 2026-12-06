import numpy as np

from rlander.dynamics import GroundEffectModel, QuadrotorDynamics
from rlander.math3d import GRAVITY, euler_from_quat, quat_from_euler, quat_mul, quat_to_rot, rot_to_quat, shortest_rotation
from rlander.params import GroundEffectParams, VehicleParams


def test_quaternion_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        e = rng.uniform([-1, -1, -3], [1, 1, 3])
        q = quat_from_euler(*e)
        assert np.allclose(euler_from_quat(q), e, atol=1e-9)
        R = quat_to_rot(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        q2 = rot_to_quat(R)
        assert np.allclose(quat_to_rot(q2), R, atol=1e-9)


def test_shortest_rotation_maps_vectors():
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b = rng.normal(size=3), rng.normal(size=3)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        q = shortest_rotation(a, b)
        assert np.allclose(quat_to_rot(q) @ a, b, atol=1e-9)


def test_hover_equilibrium_out_of_ground_effect():
    vp = VehicleParams()
    dyn = QuadrotorDynamics(vp, GroundEffectParams())
    dyn.reset(p=(0, 0, 30.0))  # far above the ground-effect region
    for _ in range(500):
        dyn.step(np.full(4, dyn.hover_omega()), 0.001)
    assert abs(dyn.v[2]) < 1e-3
    assert np.allclose(dyn.spec_force_body, [0, 0, GRAVITY], atol=1e-3)
    assert np.allclose(dyn.true_residual, 0.0, atol=1e-3)


def test_rests_on_landing_gear():
    vp = VehicleParams()
    dyn = QuadrotorDynamics(vp, GroundEffectParams())
    dyn.reset(p=(0, 0, vp.gear_height + 0.02), omega=0.0)
    for _ in range(3000):
        dyn.step(np.zeros(4), 0.001)
    assert abs(dyn.clearance()) < 0.005
    assert dyn.in_contact
    assert np.linalg.norm(dyn.v) < 1e-3


def test_ground_effect_shape():
    vp = VehicleParams()
    sc = GroundEffectModel(vp, GroundEffectParams(model="sanchez_cuevas"))
    cb = GroundEffectModel(vp, GroundEffectParams(model="cheeseman_bennett"))
    z = np.linspace(0.07, 2.0, 50)
    r = sc.ratio(z)
    assert np.all(np.diff(r) <= 1e-12), "thrust ratio must decrease with height"
    assert r[0] > 1.1 and abs(r[-1] - 1.0) < 0.01
    assert np.all(sc.ratio(z) >= cb.ratio(z) - 1e-12), "multirotor model adds rotor-interaction and body terms"
    # horizontal speed washes the effect out
    f_slow = sc.factors(np.full(4, 0.15), np.zeros(3))
    f_fast = sc.factors(np.full(4, 0.15), np.array([5.0, 0, 0]))
    assert np.all(f_fast < f_slow) and np.all(f_fast > 1.0)


def test_yaw_torque_sign():
    vp = VehicleParams()
    dyn = QuadrotorDynamics(vp, GroundEffectParams(enabled=False))
    dyn.reset(p=(0, 0, 5.0))
    h = dyn.hover_omega()
    # speed up the CW rotors (spin -1): reaction torque is +z, so the body yaws CCW (positive)
    om = np.array([h, h * 1.05, h, h * 1.05])
    for _ in range(300):
        dyn.step(om, 0.001)
    assert dyn.w[2] > 0
    assert quat_mul(dyn.q, [1, 0, 0, 0]).shape == (4,)
