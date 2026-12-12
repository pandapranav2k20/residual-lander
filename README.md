# residual-lander

**Learned ground-effect compensation for autonomous quadrotor landing: a simulation testbed.**

A quadrotor's thrust rises by up to 15 % in the last few rotor diameters above the
ground. A conventional cascaded controller does not know this, so the vehicle "floats":
it falls behind its descent profile while the integrator slowly winds up. This repo
builds the full landing stack in simulation and learns that missing force from flight
data with a **spectrally normalised MLP in PyTorch**, used as feedforward in the thrust
loop.

![Landing comparison](docs/img/landing_comparison.png)

| 20 landings per controller, same seeds | Descent-speed RMSE below 0.6 m | Mean speed error | 0.6 m → touchdown | Landed |
| --- | --- | --- | --- | --- |
| PID + feedforward, no residual | 0.078 ± 0.002 m/s | +0.072 m/s (floating) | 3.76 s | 20/20 |
| + analytic Cheeseman-Bennett feedforward | 0.061 ± 0.001 m/s (−22 %) | +0.057 m/s | 3.35 s | 20/20 |
| **+ learned residual (MLP, γ = 8)** | **0.017 ± 0.005 m/s (−79 %)** | **−0.005 m/s** | **2.41 s** | **20/20** |

The same controllers and network flown on a second physics engine and out of
distribution:

| Condition | No residual | Cheeseman-Bennett | Learned residual |
| --- | --- | --- | --- |
| MuJoCo backend (independent integrator + contact), 10 landings | 0.078 m/s | 0.061 m/s | **0.018 m/s (−77 %)** |
| Out of distribution: +15 % unmodelled payload, 50 % stronger body lift, +20 % drag, 10 landings | 0.102 m/s | 0.086 m/s | **0.046 m/s (−55 %)** |

Out of distribution the learned term still helps, with no failed landings, but it is
clearly less accurate. That is the regime where the Lipschitz bound below is meant to
keep the error contained.

---

## What is in here

| Layer | Module | Highlights |
| --- | --- | --- |
| Truth dynamics | `rlander/dynamics/` | 6-DoF rigid body, first-order rotor lag, rotor drag, 4-foot spring-damper landing gear, **per-rotor multirotor ground effect** (Sanchez-Cuevas et al. 2017) with speed washout |
| Physics backends | `rlander/backends/mujoco_backend.py` | Drop-in **MuJoCo** backend (MJCF generated from the same parameters) for sim-to-sim checks |
| Sensors | `rlander/sim/sensors.py` | 1 kHz IMU with bias and **motor-vibration tones**, magnetometer, ESC eRPM telemetry, ToF rangefinder, optical flow, marker detections with 40 ms latency |
| Estimation | `rlander/estimation/` | Mahony attitude filter (gated accel, mag heading), 9-state EKF with **delayed marker measurements** |
| Control | `rlander/control/` | Rate (1 kHz) → attitude (500 Hz) → velocity/thrust (200 Hz) → position (50 Hz), **feedforward + PID at every level**, RPM-tracking notch, airmode-style mixer |
| Mission | `rlander/mission/` | Landing state machine with abort/climb failsafes; scripted near-ground flights for data collection |
| Learning | `rlander/learning/` | Labels from onboard signals only, **PyTorch MLP with exact spectral normalisation**, by-flight validation split, numpy + **C99 export** |
| Vision | `rlander/vision/` | Ray-cast 64×64 camera renderer, two-head **MarkerNet** (PyTorch, NPU-friendly ops), ONNX export, CNN sensor in the loop |
| Firmware | `firmware/` | Allocation-free C inference for the STM32N6, bit-checked against numpy in CI |

```mermaid
flowchart LR
    subgraph Truth[Simulator truth]
        DYN[Rigid body + rotors + contact] --- GE[Multirotor ground effect]
    end
    subgraph FC[Flight software]
        EST[Mahony + EKF] --> FSM[Landing FSM] --> POS[Position 50 Hz] --> VEL[Velocity / thrust 200 Hz] --> ATT[Attitude 500 Hz] --> RATE[Rate 1 kHz] --> MIX[Mixer]
        NN[Residual MLP] -->|"− α f̂"| VEL
    end
    DYN -->|IMU, mag, RPM, range, flow, camera| EST
    DYN -->|RPM| NN
    EST --> NN
    MIX -->|rotor speeds| DYN
```

Details: [architecture](docs/architecture.md) · [control loops](docs/control.md) ·
[estimation](docs/estimation.md) · [landing state machine](docs/landing_fsm.md) ·
[ground effect](docs/ground_effect.md) · [residual learning](docs/residual_learning.md) ·
[vision](docs/vision.md) · [motor control](docs/motor_control.md) ·
[STM32N6 mapping](docs/hardware.md)

## Quick start

**Requirements:** Python 3.10+ and pip ≥ 21.3. On Apple Silicon Macs (M1–M4), Python must
run **natively (arm64), not under Rosetta**: MuJoCo has no prebuilt Intel-Mac wheel, and
pip will try (and fail) to compile it from source. Check with:

```bash
python -c "import platform; print(platform.machine())"   # Apple Silicon: must print arm64
```

### macOS (Apple Silicon) with conda

```bash
# Works with Miniforge (native by default) or an Intel Anaconda install:
CONDA_SUBDIR=osx-arm64 conda create -n rlander python=3.11 -y
conda activate rlander
conda config --env --set subdir osx-arm64     # keep this env native

python -m pip install --upgrade pip
pip install torch
pip install -e ".[dev,mujoco]"
pytest -q                                     # 18 tests
```

### Linux / CI (venv)

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,mujoco]"
pytest -q
```

### Without MuJoCo

Everything except the MuJoCo backend works without it (its test is skipped):

```bash
pip install -e ".[dev]"
```

Trained models are checked in (`models/`), so everything above runs without training.
To reproduce every number in this README from scratch (about 25 minutes on 2 CPU cores):

```bash
make data      # 40 scripted near-ground flights (alpha = 0) -> data/ge_dataset.npz
make train     # PyTorch residual MLP -> models/residual.{pt,npz,json}, firmware/residual_mlp_weights.h
make vision    # 43k rendered views -> models/marker_net.{pt,onnx,json}
make evaluate  # A/B landings: numpy, MuJoCo, out-of-distribution -> results/*.json
make figures
```

## The learned residual

The thrust loop asks for a force

$$
\mathbf F_{des} = \hat m(\mathbf a_{ff} + g\mathbf e_3) + \hat m\,\mathrm{PID}(\mathbf v_{des} - \hat{\mathbf v}) - \alpha\,\hat{\mathbf f}_a(h, \mathbf v, \mathbf b_3, \boldsymbol\Omega)
$$

and the network predicts `f_a`, everything the nominal model `k̂_T Σ Ω²` misses. Labels
come from the accelerometer and ESC telemetry alone, as they would on hardware:

$$
\mathbf f_a = \hat m R\,\mathbf a_{imu} - R\,\mathbf e_3\,\hat k_T \textstyle\sum_i \Omega_i^2
$$

![Residual fit](docs/img/residual_fit.png)

* **Data:** 40 scripted flights (39 min, 468k samples at 200 Hz) between 2 cm and 1.8 m
  clearance, flown by the same controller with `α = 0`. Validation is split **by flight**.
* **Network:** 4 × 32 ReLU MLP, 2,595 parameters. Each layer is divided by its spectral
  norm (power iteration while training, exact SVD at export) and scaled by `γ^(1/4)`,
  so the whole network is `γ`-Lipschitz in normalised units, **exactly**, not approximately.
* **Held-out vertical-force error:** 3.2 N → 0.44 N in the last 5 cm, 2.1 N → 0.27 N at
  20-35 cm, 1.2 N → 0.24 N above 1 m.

**Spectral normalisation is a real trade-off, and the bound makes it measurable** (same
data, 40 epochs each):

| γ | Bound on ∂f/∂h | Val. f_z RMSE | RMSE, last 5 cm |
| --- | --- | --- | --- |
| 4 | 5.1 N/m | 0.254 N | 0.50 N |
| **8 (default)** | **10.2 N/m** | **0.247 N** | **0.44 N** |
| 16 | 20.4 N/m | 0.250 N | 0.44 N |

The true ground-effect gradient is about 3 N/m at 30 cm clearance, 7 N/m at 10 cm and
10 N/m at 5 cm. With γ = 4 the network cannot be that steep, and it loses accuracy exactly
in the last few centimetres. Doubling to γ = 16 buys nothing. γ = 8 is the tightest bound
tried that costs no accuracy, so it is the default.

## Vision

![Synthetic views](docs/img/vision_samples.png)

MarkerNet (74k parameters, conv + depthwise-separable blocks, two heads) on held-out
scenes: **99.0 % precision**, centre error **0.97 px** median. Recall by height: 95 %
below 1 m, 89 % at 1-2 m, 72 % at 2-3 m, 50 % at 3-5 m (where the pad is ~8 px wide).
With the CNN as the only marker sensor in the loop, landings finish 1-5 cm from the
pad centre. A first version that read position from the globally pooled features had
3.8 px error; reading the flattened 4×4 feature map fixed it ([vision.md](docs/vision.md)).

## Control cascade

```mermaid
flowchart TB
    P["Position 50 Hz<br/>v = v_ff + Kp e_p"] --> V["Velocity / thrust 200 Hz<br/>F = m(a_ff + g) + m PID(e_v) − α f̂"]
    V --> A["Attitude 500 Hz<br/>ω = ω_ff + K e_q (tilt before yaw)"]
    A --> R["Rate 1 kHz<br/>τ = J ω̇_ff + ω×Jω + PID(e_ω)"]
    R --> M["Mixer: roll/pitch > thrust > yaw<br/>Ω = √(f / k̂_T)"]
```

Each loop's feedforward and feedback terms, gains and tuning order are in
[docs/control.md](docs/control.md); trapezoidal vs sinusoidal vs FOC motor drive, and
why the cascade is independent of it, in [docs/motor_control.md](docs/motor_control.md).

## Repository layout

```
rlander/
  dynamics/       quadrotor.py, ground_effect.py
  backends/       mujoco_backend.py
  sim/            runner.py, sensors.py, metrics.py
  estimation/     attitude.py (Mahony), ekf.py
  control/        loops.py, mixer.py, filters.py, pid.py, flight_controller.py
  mission/        landing_fsm.py, scripted.py
  learning/       dataset.py, model.py, train.py, export.py, baselines.py
  vision/         render.py, net.py, sensor.py
  viz/            plots.py
scripts/          collect_data, train_residual, train_vision, evaluate, run_landing, make_figures
firmware/         residual_mlp.{c,h}, residual_mlp_weights.h, test harness
configs/          default.yaml, ood_payload.yaml
models/           trained residual + MarkerNet (+ ONNX)
results/          evaluation summaries (JSON)
docs/             design notes and figures
tests/            pytest suite (runs in CI)
```

## Limitations

* **Simulation only.** The ground-effect truth is a published multirotor model, not a
  measurement of this airframe. On hardware the residual must be retrained from real
  logs; the pipeline is built for that (labels use onboard signals only).
* The MuJoCo backend shares the rotor and ground-effect force model; it checks
  integration and contact differences, not aerodynamic model error. The out-of-distribution
  run is the stronger test.
* No wind, no battery sag, ideal RPM-commanded ESCs (first-order lag).
* Rendered images are cleaner than a real camera.

## References

* G. Shi, X. Shi, M. O'Connell, R. Yu, K. Azizzadenesheli, A. Anandkumar, Y. Yue,
  S.-J. Chung, *Neural Lander: Stable Drone Landing Control Using Learned Dynamics*,
  ICRA 2019.
* P. J. Sanchez-Cuevas, G. Heredia, A. Ollero, *Characterization of the Aerodynamic Ground
  Effect and Its Influence in Multirotor Control*, Int. J. Aerospace Engineering, 2017.
* I. C. Cheeseman, W. E. Bennett, *The Effect of the Ground on a Helicopter Rotor in
  Forward Flight*, ARC R&M 3021, 1955.
* T. Miyato, T. Kataoka, M. Koyama, Y. Yoshida, *Spectral Normalization for Generative
  Adversarial Networks*, ICLR 2018.
* R. Mahony, T. Hamel, J.-M. Pflimlin, *Nonlinear Complementary Filters on the Special
  Orthogonal Group*, IEEE TAC, 2008.

## License

MIT
