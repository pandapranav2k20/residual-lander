"""rlander: a quadrotor landing testbed with a learned ground-effect residual.

Layers (mirrors the STM32N6 firmware design):
    dynamics/    truth model: rigid body, rotor lag, multirotor ground effect, contact
    sim/sensors  IMU (with motor vibration), rangefinder, optical flow, marker, ESC RPM telemetry
    estimation/  Mahony attitude filter + translational EKF with delayed marker updates
    control/     rate -> attitude -> velocity/thrust -> position loops (feedforward + PID)
    mission/     landing state machine
    learning/    PyTorch residual MLP with spectral normalization, data pipeline, export
    vision/      synthetic 64x64 marker renderer + two-head CNN
    backends/    optional MuJoCo dynamics backend
"""

__version__ = "0.1.0"
