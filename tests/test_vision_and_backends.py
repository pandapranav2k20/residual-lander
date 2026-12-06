import numpy as np
import pytest
import torch

from rlander.math3d import quat_from_euler
from rlander.params import load_config
from rlander.vision import CameraModel, MarkerNet, render_view
from rlander.vision.render import pixel_to_ground


def test_render_label_geometry_roundtrip():
    rng = np.random.default_rng(0)
    cam = CameraModel()
    for _ in range(20):
        p = np.array([*rng.uniform(-0.5, 0.5, 2), rng.uniform(0.5, 3.0)])
        q = quat_from_euler(*rng.uniform(-0.2, 0.2, 2), rng.uniform(-3, 3))
        img, lab = render_view(p, q, cam, rng, degrade=False)
        assert img.shape == (64, 64) and img.dtype == np.uint8
        if lab["present"]:
            rel = pixel_to_ground(lab["u"], lab["v"], q, p[2], cam)
            assert np.allclose(rel, -p[:2], atol=1e-6)


def test_marker_net_shapes():
    net = MarkerNet().eval()
    logits, uvs = net(torch.zeros(4, 1, 64, 64, dtype=torch.uint8))
    assert logits.shape == (4, 2) and uvs.shape == (4, 3)
    assert torch.all(uvs[:, 2] > 0)


def test_mujoco_backend_lands():
    pytest.importorskip("mujoco")
    from rlander.sim import run_episode

    cfg = load_config(overrides={"sim": {"backend": "mujoco"}})
    ep = run_episode(cfg, "landing", seed=4, max_time=35.0)
    assert ep.metrics["landed"] and not ep.metrics["crashed"]
