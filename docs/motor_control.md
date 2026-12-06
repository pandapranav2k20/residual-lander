# Motor control: trapezoidal, sinusoidal, FOC

The flight controller ends at a per-rotor thrust `f_i`. The ESC (one MCU per motor)
turns that into phase currents. The control loops above the mixer do not change with
the commutation method; only the **thrust model** (thrust → ESC command) and how
faithfully the command becomes thrust change.

| | Trapezoidal (six-step) | Sinusoidal | Field-oriented control |
| --- | --- | --- | --- |
| Phases driven | 2 of 3, 60° steps | all 3, sine voltages | all 3, SVPWM |
| Rotor angle | back-EMF zero crossings (6 per electrical rev) | continuous (sensor/estimator) | continuous (flux/back-EMF observer) |
| Controlled quantity | voltage (duty cycle) | voltage | **current → torque** (i_q) |
| What the DShot command means | duty | duty | torque or RPM |
| Torque ripple | high | low | lowest |
| Thrust response | voltage-driven, battery dependent | similar | fastest, most predictable |
| On this drone | AM32 on the ARK 4IN1 (baseline) | AM32 start-up mode only | optional upgrade |

## Trapezoidal (what AM32 runs)

Two phases conduct while the third floats; the ESC watches the floating phase's back-EMF
for its zero crossing and commutates 30° later. The throttle sets duty cycle, i.e.
voltage, so the steady-state speed depends on battery voltage and prop load, reached
through the motor + prop time constant. Consequences here:

* The thrust model needs a measured thrust-vs-throttle-vs-voltage curve (or closed-loop
  RPM).
* Commutation torque ripple shows up as vibration at multiples of the electrical
  frequency: that is what the RPM-tracking notch in the rate loop removes.
* Bidirectional DShot returns eRPM, which feeds the notch filters and the residual's
  inputs and labels regardless of commutation method.

## Sinusoidal

All three phases get sine voltages 120° apart, so the field rotates smoothly; it needs
the rotor angle continuously. Because it controls voltage, current lags at high speed and
the field drifts from the ideal 90° to the magnets unless phase advance is added.
Drone motors live at high RPM, so this buys little in flight; AM32 uses it for start-up.

## Field-oriented control

1. Measure phase currents; Clarke transform (3 phases → α, β).
2. Park transform with rotor angle θ → (d, q), where currents are constant at steady speed.
3. Two PI current loops at the PWM rate (10-40 kHz): `i_q` sets torque
   (`τ = 3/2 · p · λ · i_q`), `i_d = 0` (negative for field weakening).
4. **Decoupling feedforward** inside the current loops: back-EMF `ω_e λ` and the
   cross-coupling `ω_e L i` are added to the voltage command, so the PI loops only fix the
   remainder.
5. Inverse Park + space-vector PWM.

With a torque-mode FOC ESC the thrust model can also feed forward prop dynamics,
`τ_cmd = k_Q ω_des² + J_rotor ω̇_des`, giving faster and more predictable thrust. That
makes the residual's in-flight benefit easier to see, because commanded thrust is
closer to actual thrust.

## In the simulator

The truth model is the RPM-commanded path: a first-order motor + prop lag
(`motor_tau = 35 ms`) from commanded to actual rotor speed. Changing `motor_tau` is the
quickest way to study "slower ESC vs faster ESC" against the same controller and residual.
