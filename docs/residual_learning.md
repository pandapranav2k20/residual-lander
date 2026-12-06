# Learned residual dynamics (PyTorch)

![Residual fit](img/residual_fit.png)

## What is learned

The velocity loop's nominal model is `F = k̂_T Σ Ω² b3`, with a mass `m̂`. Everything it
does not explain is the residual:

$$
\mathbf f_a = \hat m\, R\, \mathbf a_{imu} - R\,\mathbf e_3\, \hat k_T \sum_i \Omega_i^2
$$

The accelerometer measures specific force (everything except gravity), so no gravity
model is needed. The label is computed from **onboard signals only** (IMU, estimated
attitude, ESC RPM telemetry), exactly as it would be on hardware. It contains ground
effect, rotor drag, and the 3 % / 2 % calibration errors in `k̂_T` and `m̂`.

Labels use the accelerometer after a zero-phase (forward-backward) Butterworth
low-pass, which removes motor vibration without delaying the labels. That is only
possible offline, which is fine for training.

## Inputs

`x = [h, v_x, v_y, v_z, b3_x, b3_y, b3_z, Ω_1..Ω_4]`: EKF height, EKF velocity, the body
z axis in the world frame, and the four rotor speeds. Same order in Python and C.

## Network: spectrally normalised MLP

```mermaid
flowchart LR
    X["x (11)"] --> N["normalise<br/>(x - μ)/σ"] --> L1["SN-Linear 11→32<br/>× c, ReLU"] --> L2["SN-Linear 32→32<br/>× c, ReLU"] --> L3["SN-Linear 32→32<br/>× c, ReLU"] --> L4["SN-Linear 32→3<br/>× c"] --> Y["× σ_y → f_a (N)"]
```

Each layer's weight is divided by its largest singular value (`SNLinear`: one power
iteration per step while training, exact SVD in eval/export, so the exported bound is
exact) and multiplied by `c = γ^(1/4)`.
ReLU is 1-Lipschitz, so

$$
\|f(x_1) - f(x_2)\| \le \gamma\,\|x_1 - x_2\| \quad\text{(normalised units)}
$$

and `model.lipschitz_bound_physical()` converts that to Newtons per unit of physical
input. Two reasons to want this bound:

1. **Stability.** Neural-Lander's (Shi et al., ICRA 2019) stability argument needs the
   learned term's Lipschitz constant to be small relative to the controller gains.
2. **Bounded error out of distribution.** The prediction cannot change faster than
   `γ` as the input leaves the training data. That is the behaviour you want from a
   learned model in the loop, and it is measurable.

## Pipeline

```bash
python scripts/collect_data.py --episodes 40          # scripted near-ground flights, alpha = 0
python scripts/train_residual.py --gamma 8            # PyTorch training, by-flight validation split
python scripts/evaluate.py --episodes 20              # closed-loop A/B landings
```

* **Split by flight, not by sample**: consecutive 200 Hz samples are nearly identical,
  so a random split would leak.
* **Samples near contact are dropped** (the zero-phase filter would smear the impact
  into the labels).
* The trained network is exported three ways: a PyTorch state dict, a float32 `.npz`
  used by the simulator (`NumpyResidual`, the same arithmetic as the C code), and
  `firmware/residual_mlp_weights.h`. `tests/test_learning.py` compiles the C code with
  gcc and checks it against numpy.

## Safety in the loop

Following the design doc: the output is clamped to 30 % of hover thrust, gated by
`alpha` (ramped 0 → 1 during testing), and the C entry point `residual_mlp_eval_safe()`
returns zero when the height reading is invalid.
