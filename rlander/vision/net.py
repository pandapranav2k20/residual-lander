"""Two-head marker network for 64x64x1 input (NPU-friendly operators only).

conv3x3 s2 (16) -> 3 x [depthwise 3x3 s2 + pointwise] (32, 64, 64) -> 4x4x64 feature map
    presence head: global avg pool -> Linear -> 2 logits
    position head: flatten 4x4x64 -> Linear(64) -> ReLU6 -> Linear -> (u, v, s)
                   (keeps the spatial layout that average pooling would throw away;
                    tanh on u, v and softplus on s)

Only Conv2d, depthwise Conv2d, BatchNorm (folded at export), ReLU6, AdaptiveAvgPool and
Linear: all supported by ST Edge AI Core's Neural-ART path when exported to ONNX/TFLite
and quantised to int8.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _dw_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride=2, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU6(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU6(inplace=True),
    )


class MarkerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(inplace=True))
        self.blocks = nn.Sequential(_dw_block(16, 32), _dw_block(32, 64), _dw_block(64, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.presence = nn.Linear(64, 2)
        self.position = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU6(inplace=True), nn.Linear(64, 3))

    def forward(self, x_uint8: torch.Tensor):
        x = x_uint8.float() / 255.0 - 0.5  # scaling lives in the model, device feeds raw bytes
        fmap = self.blocks(self.stem(x))
        logits = self.presence(self.pool(fmap).flatten(1))
        pos = self.position(fmap)
        uv = torch.tanh(pos[:, :2])
        s = F.softplus(pos[:, 2:3])
        return logits, torch.cat([uv, s], dim=1)
