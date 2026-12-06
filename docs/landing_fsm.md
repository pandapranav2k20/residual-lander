# Landing state machine (`mission/landing_fsm.py`, 50 Hz)

```mermaid
stateDiagram-v2
    [*] --> SEARCH
    SEARCH --> CENTER: marker seen in 5 frames in a row
    CENTER --> DESCEND: |p_xy| < 10 cm and speed < 0.12 m/s for 1 s
    CENTER --> ABORT: marker lost > 1 s
    DESCEND --> FINAL: clearance < 0.30 m
    DESCEND --> ABORT: marker lost > 1 s, or |p_xy| > 30 cm
    ABORT --> CENTER: climbed 0.5 m, marker fresh
    ABORT --> SEARCH: climbed 0.5 m, marker lost
    FINAL --> TOUCHDOWN: clearance < 2.5 cm and |v_z| < 0.15 m/s for 0.15 s
    TOUCHDOWN --> DISARMED: thrust ramped to zero over 0.5 s
    DISARMED --> [*]
```

| State | Vertical | Horizontal | Notes |
| --- | --- | --- | --- |
| SEARCH | hold 2.5 m | square pattern | until the marker is acquired |
| CENTER | hold | to marker, 0.6 m/s max | settle check on a low-passed velocity |
| DESCEND | velocity-only, 0.5 m/s, 0.3 m/s below 1 m | hold over marker | residual active |
| FINAL | velocity-only, 0.2 m/s | hold with flow + EKF | vision drops out (marker overfills frame) |
| TOUCHDOWN | thrust ramps to zero | — | integrators frozen |

Setpoints are shaped with an acceleration limit (0.6 m/s²); the resulting acceleration
is passed to the velocity loop as `a_ff`, so profile changes are fed forward rather than
discovered as errors.
