# Architecture

The simulator is organised exactly like the flight firmware it stands in for. Every
box below is a module in `rlander/`, and every arrow is a function call that would be
a queue or double buffer between RTOS tasks on the STM32N6.

```mermaid
flowchart LR
    subgraph Truth["Simulator truth (dynamics/ or backends/mujoco)"]
        DYN["6-DoF rigid body<br/>rotor lag, drag, contact"]
        GE["Multirotor ground effect<br/>(Sanchez-Cuevas 2017)"]
        GE --> DYN
    end

    subgraph Sensors["sim/sensors.py"]
        IMU["IMU 1 kHz<br/>+ motor vibration"]
        MAG["Magnetometer"]
        ESC["ESC RPM telemetry"]
        RNG["Rangefinder 50 Hz"]
        FLOW["Optical flow 50 Hz"]
        CAM["Marker 30 Hz, 40 ms latency<br/>(geometric or CNN)"]
    end

    subgraph FC["control/flight_controller.py (firmware tasks)"]
        AHRS["Mahony attitude filter"]
        EKF["Translational EKF<br/>delayed marker updates"]
        FSM["Landing state machine 50 Hz"]
        POS["Position loop 50 Hz"]
        VEL["Velocity / thrust loop 200 Hz"]
        RES["Residual MLP<br/>(numpy = C arithmetic)"]
        ATT["Attitude loop 500 Hz"]
        RATE["Rate loop 1 kHz<br/>RPM notch + LPF"]
        MIX["Mixer + thrust model"]
    end

    DYN --> IMU & MAG & ESC & RNG & FLOW & CAM
    IMU --> AHRS --> EKF
    MAG --> AHRS
    RNG & FLOW & CAM --> EKF
    EKF --> FSM --> POS --> VEL --> ATT --> RATE --> MIX
    EKF --> VEL
    ESC --> RES --> VEL
    EKF --> RES
    IMU --> RATE
    ESC --> RATE
    MIX -- "rotor speed commands" --> DYN
```

## Task schedule

| Task | Rate | Firmware priority | Module |
| --- | --- | --- | --- |
| Gyro filter + rate loop + mixer | 1 kHz (IMU data-ready) | 1 | `control/loops.py: RateController`, `control/mixer.py` |
| Attitude loop | 500 Hz | 2 | `AttitudeController` |
| EKF predict + velocity loop + residual | 200 Hz | 3-4 | `estimation/ekf.py`, `VelocityController`, `learning/export.py: NumpyResidual` |
| Landing FSM + position loop | 50 Hz | 5-6 | `mission/landing_fsm.py`, `PositionController` |
| Rangefinder / flow updates | 50 Hz | async | `FlightController.on_range/on_flow` |
| Marker updates | 30 Hz, 40 ms late | async | `FlightController.on_marker` |

`FlightController.on_imu()` runs once per 1 kHz tick and calls the slower loops on
integer dividers, in outer-to-inner order, so each inner loop reads the newest
setpoint without ever waiting for it.

## Data flow for learning

```mermaid
flowchart LR
    A["Scripted near-ground flights<br/>alpha = 0"] --> B["200 Hz logs<br/>IMU mean, q, RPM, EKF state"]
    B --> C["Labels: m R a_imu - R e3 k_T sum Omega^2<br/>zero-phase filtered"]
    C --> D["PyTorch MLP<br/>spectral norm, gamma"]
    D --> E["models/residual.npz"]
    D --> F["firmware/residual_mlp_weights.h"]
    E --> G["Closed-loop A/B landings<br/>alpha = 1"]
```
