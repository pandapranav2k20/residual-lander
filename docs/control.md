# Control system: four cascaded loops, feedforward + PID

Each loop turns its error into the setpoint of the loop inside it. Three rules make the
cascade work:

1. **Bandwidth separation.** Each inner loop is 3-5x faster than the loop around it,
   so the outer loop can treat it as "does what I ask, almost instantly".
2. **Sample fast.** Each loop runs ~10-20x faster than its own bandwidth: 1 kHz, 500 Hz,
   200 Hz, 50 Hz.
3. **Tune inside-out.** Rate, then attitude, then velocity, then position.

```mermaid
flowchart TB
    FSM["Landing FSM<br/>p_des, v_ff, a_ff, yaw"] --> P
    P["Position loop 50 Hz<br/>v_des = v_ff + Kp (p_des - p)"] -->|v_des| V
    V["Velocity / thrust loop 200 Hz<br/>F = m(a_ff + g) + m PID(e_v) - alpha f_res"] -->|q_des, T| A
    R["Residual MLP<br/>f_res(h, v, b3, Omega)"] -->|f_res| V
    A["Attitude loop 500 Hz<br/>w_des = w_ff + K e_q"] -->|w_des| W
    W["Rate loop 1 kHz<br/>tau = J w_dot_ff + w x Jw + PID(e_w)"] -->|tau| M
    M["Mixer + thrust model<br/>Omega_i = sqrt(f_i / k_T)"] -->|Omega_cmd| ESC["ESCs / rotors"]
    EKF["EKF: p, v"] --> P & V
    AHRS["Mahony: q"] --> A & V
    GYRO["Gyro: notch + LPF"] --> W
```

All gains live in `configs/default.yaml` (`control:` block).

## 1. Rate loop (1 kHz) — `RateController`

$$
\boldsymbol\tau = J\,\dot{\boldsymbol\omega}_{ff} + \boldsymbol\omega \times J\boldsymbol\omega
+ K_P \mathbf e_\omega + K_I \!\int\! \mathbf e_\omega\,dt - K_D \frac{d\boldsymbol\omega}{dt}
$$

* **Feedforward** `J ω̇_ff` is inertia times the desired angular acceleration (the
  filtered derivative of the attitude loop's output), and `ω × Jω` cancels gyroscopic
  coupling. Both use measured physical values, not tuned gains.
* **D on measurement**, so a setpoint step does not kick the motors.
* **Gyro pipeline:** a notch that tracks the mean rotor frequency from ESC telemetry
  (`rpm_notch`), then a 2nd-order low-pass; the D term gets an extra PT1. The simulator
  injects vibration at each rotor's frequency so these filters have real work to do.
* **Anti-windup:** the integrator stops on axes the mixer reports as saturated.
* **Yaw** has much less authority (rotor drag only), so it gets lower gains and is the
  first to give way in the mixer.

## 2. Attitude loop (500 Hz) — `AttitudeController`

$$
q_e = q^{-1} \otimes q_{cmd},\qquad
\mathbf e = 2\,\operatorname{sign}(q_{e,w})\, q_{e,xyz},\qquad
\boldsymbol\omega_{des} = \boldsymbol\omega_{ff} + K \odot \mathbf e
$$

* **P only.** Rate integrates to angle, and a P gain on an integrator gives a
  first-order response with no steady-state error. Offsets are handled by the rate
  loop's integrator.
* **Tilt before yaw.** `q_cmd` is built by first rotating the current thrust axis onto
  the desired one (reduced attitude), then adding only a fraction (`yaw_weight`) of the
  remaining yaw rotation. A large heading error never steals authority from staying level.
* Output clamped to `max_rate`.

## 3. Velocity / thrust loop (200 Hz) — `VelocityController`

This is where gravity, the trajectory and the learned residual enter:

$$
\mathbf F_{des} = \hat m\,(\mathbf a_{ff} + g\,\mathbf e_3) + \hat m\,\mathrm{PID}(\mathbf v_{des} - \hat{\mathbf v}) - \alpha\, \hat{\mathbf f}_a
$$

* `m̂ g e3` is the hover thrust (feedforward), `m̂ a_ff` the force the trajectory needs,
  and `−α f̂_a` the predicted ground-effect + drag force, removed **before** it causes an
  error. The PID handles whatever the models miss.
* **Thrust axis:** `b3 = F/|F|`, tilt-limited to `max_tilt_deg` while keeping the
  vertical component (altitude wins over horizontal acceleration).
* **Collective:** `T = F · b3_actual`, projected on the *current* body z, so the vehicle
  does not over-thrust while still rotating toward the new direction.
* **Attitude setpoint:** from `b3` and the yaw setpoint by cross products.
* **Why the residual goes here:** ground effect is a force, and this is the only loop
  that commands force.

## 4. Position loop (50 Hz) — `PositionController`

$$
\mathbf v_{des} = \mathbf v_{ff} + K_p (\mathbf p_{des} - \hat{\mathbf p})
$$

P only (velocity integrates to position, the integrator lives one loop down). Separate
horizontal / climb / descent speed limits. During `DESCEND` and `FINAL` the vertical axis
is **velocity-only** (`K_p,z = 0`): the descent profile drives the vehicle, not a noisy
height setpoint.

## Mixer and thrust model — `Mixer`

$$
\begin{bmatrix} T\\ \tau_x\\ \tau_y\\ \tau_z \end{bmatrix} = A\,\mathbf f,\qquad
\Omega_i = \sqrt{f_i / \hat k_T}
$$

Saturation priority: roll/pitch torque, then collective (shifted airmode-style), then
yaw. `k̂_T` is deliberately 3 % off (thrust-stand calibration error) and `m̂` 2 % off,
so the integrators and the residual have something real to absorb.

## Feedforward works with any motor commutation

The loops above end at a per-rotor thrust. What turns that into thrust is the ESC:
trapezoidal (AM32 six-step, duty-cycle command), sinusoidal, or FOC (torque command).
Only the thrust model changes between them; see [motor_control.md](motor_control.md).

## Tuning order used for the defaults

1. Rate step responses per axis (hover, attitude loop open).
2. Attitude steps.
3. Velocity steps in hover; check hover thrust ≈ m g with the integrator near zero.
4. Position steps, then the real descent profile.
5. Residual last, ramping `alpha` 0 → 1.
