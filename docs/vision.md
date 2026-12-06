# Marker vision (64×64 grayscale, PyTorch)

![Synthetic camera views](img/vision_samples.png)

## Renderer (`vision/render.py`)

A ray-cast pinhole camera looking down the body −z axis (80° FOV), rendered at 2× and
box-filtered to 64×64. It stands in for the STM32N6 camera pipeline output (DCMIPP crop
+ downscale + grayscale). Each sample randomises:

* height 0.35-5 m (log-uniform), offset, ±20° tilt, any yaw;
* background: base level, low-frequency texture, tiled floors, dark/bright square decoys;
* exposure, gamma, optional blur, sensor noise.

The pad is a 0.5 m square with a **nested inner marker** (so something stays visible in
the final half metre) and an orientation notch.

## Network (`vision/net.py`)

```mermaid
flowchart LR
    I["uint8 64×64×1"] --> S["/255 − 0.5<br/>(inside the model)"] --> C["conv3×3 s2 → 16"] --> D1["dw-sep s2 → 32"] --> D2["dw-sep s2 → 64"] --> D3["dw-sep s2 → 64<br/>4×4×64 map"]
    D3 --> G["global avg pool"] --> H1["Linear → 2<br/>presence"]
    D3 --> F["flatten 1024"] --> H2["Linear 64, ReLU6, Linear → 3<br/>u, v (tanh), size (softplus)"]
```

Only operators the Neural-ART NPU supports (conv, depthwise conv, BN folded at export,
ReLU6, pooling, flatten, linear). The position head reads the flattened 4×4 map rather
than the pooled vector: average pooling discards *where* the marker is, and the first
version of this network (pooled position head) had 3.8 px median centre error. The scaling layer is inside the model, so the device feeds raw
camera bytes. `scripts/train_vision.py` exports ONNX when `onnx` is installed; quantise to
int8 in ST Edge AI Core (or ONNX → TFLite) for the NPU.

## From pixels to position (`pixel_to_ground`)

1. Marker centre (u, v) → ray in the camera frame.
2. Rotate to the world frame with the estimated attitude.
3. Intersect with the ground at the rangefinder height.
4. Cross-check: height from apparent size (`marker width / (s · tan(FOV/2))`) must agree
   with the rangefinder, otherwise the detection is rejected.

## In the loop

`scripts/run_landing.py --vision cnn` replaces the geometric marker model with
`CNNMarkerSensor`: every 33 ms the simulator renders the true view, runs MarkerNet, and
sends the result through the same latency queue and EKF update as the geometric model.
