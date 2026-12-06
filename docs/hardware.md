# From simulator to STM32N6

Every simulator module maps onto a firmware task or a part on the drone.

| Simulator | Firmware / hardware | Notes |
| --- | --- | --- |
| `control/flight_controller.py` scheduler | RTOS tasks (ThreadX/FreeRTOS), fixed priorities | rate loop triggered by IMU data-ready |
| `RateController`, `Mixer` | 1 kHz task on the Cortex-M55 | RPM notch from bidirectional DShot eRPM |
| `AttitudeController`, `MahonyFilter` | 500 Hz-1 kHz | magnetometer heading |
| `TranslationalEKF` | 200 Hz | marker updates with a 0.3 s state history |
| `NumpyResidual` | `firmware/residual_mlp.c` (float32, CPU) | ~2.6k MACs; tens of µs; keep it off the NPU |
| `MarkerNet` (PyTorch → ONNX) | ST Edge AI Core → Neural-ART NPU, int8 | input: 64×64 grayscale from DCMIPP |
| `CNNMarkerSensor` / `pixel_to_ground` | vision task (NPU-done interrupt) | rejects detections whose size-height disagrees with the rangefinder |
| `LandingMission` | 50 Hz task | failsafes identical |
| sensor models | ICM-42688-P, VL53L1X, PMW3901, magnetometer, camera, AM32 ESC telemetry | noise levels in `configs/default.yaml` |

## Deploying the residual

```bash
python scripts/train_residual.py            # writes firmware/residual_mlp_weights.h
gcc -O2 -std=c99 firmware/residual_mlp.c firmware/test_residual_mlp.c -lm -o build/test_mlp   # host check
```

On target, call `residual_mlp_eval_safe(x, height_valid, 0.3f * m * g, f)` from the
velocity task. `x` must be built in the same order as `rlander.control.residual_features`.

## Deploying the marker network

`scripts/train_vision.py` exports `models/marker_net.onnx` (uint8 input, scaling inside
the graph). In ST Edge AI Core: `analyze` (check every layer maps to the NPU),
`quantize` to int8 with a few hundred real onboard frames, `generate` for STM32N6
(Neural-ART), then `validate` on the board against the same recorded frames in Python.

## What the simulator does not prove

* The ground-effect truth model comes from a published multirotor model, not from this
  airframe. On hardware, the residual is re-trained on real logs (phase 8 of the build plan);
  the pipeline is unchanged because the labels already use only onboard signals.
* Rendered images are cleaner than a real camera (no motion blur from vibration,
  rolling-shutter artefacts or lens distortion). Expect to retrain on real frames.
* The ESC is modelled as a first-order RPM lag. Real AM32 six-step ESCs respond to duty
  cycle, which makes the thrust model battery-dependent; see
  [motor_control.md](motor_control.md).
