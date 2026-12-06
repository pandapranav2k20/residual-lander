# State estimation

Two estimators run in sequence: a fast attitude filter and a 200 Hz translational EKF
in the landing-marker frame (marker at the origin). Working relative to the pad means
slow drift of the absolute position does not matter.

## Attitude: Mahony filter (`estimation/attitude.py`, 1 kHz)

* Gyro integration with bias estimation (PI correction).
* Tilt correction from the accelerometer, **gated** to when the specific force is close
  to 1 g (a multirotor's accelerometer mostly measures thrust).
* Heading correction from the magnetometer, applied only about world z.

Without the heading reference, yaw drifts with gyro bias; the horizontal velocity loop
then acts in a rotated frame and, once the error nears 90°, spirals out. The simulator
reproduces this failure (it showed up in the first scripted flights), which is why
the magnetometer is in the loop.

## Translational EKF (`estimation/ekf.py`, 200 Hz)

State `x = [p, v, b_a]` (position, velocity, accelerometer bias in body frame).

| Step | Model |
| --- | --- |
| Predict | `a_w = R (f_imu − b_a) − g e3`, constant-acceleration integration |
| Rangefinder | `h = r cos(roll) cos(pitch)`; rejected above 25° tilt |
| Optical flow | `v_xy`, noise scaled with height |
| Marker | `p_xy` at the **capture time** (40 ms earlier) |
| Gating | χ²-style innovation gate per update |

**Delayed marker measurements.** The EKF keeps 0.3 s of past states. A marker
innovation is formed against the state at the frame's capture time and the correction
is applied to the current state. Without this, camera latency makes the vehicle
oscillate over the pad during alignment.

The residual network takes its inputs (height, velocity, attitude) from these same
estimators, so training and flight see the same signals.
