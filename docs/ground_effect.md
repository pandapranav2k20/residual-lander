# Ground-effect model (simulator truth)

![Ground effect model](img/ground_effect_model.png)

The simulator evaluates a full-multirotor ground-effect model **per rotor, at that
rotor's own height**. The controller never sees this model; it is what the residual
network has to discover from flight data.

## Single rotor: Cheeseman & Bennett (1955)

Method of images:

$$
\frac{T_{IGE}}{T_{OGE}} = \frac{1}{1 - \left(\frac{R}{4z}\right)^2}
$$

## Full multirotor: Sanchez-Cuevas, Heredia & Ollero (2017)

Adds the interaction with neighbouring rotors and the lift on the body:

$$
\frac{T_{IGE}}{T_{OGE}} = \frac{1}{1 - \left(\frac{R}{4z}\right)^2
 - \frac{R^2 z}{\sqrt{(d^2+4z^2)^3}}
 - \frac{R^2 z}{2\sqrt{(2d^2+4z^2)^3}}
 - \frac{2R^2 z K_b}{\sqrt{(b^2+4z^2)^3}}}
$$

with `R` rotor radius, `z` rotor height, `d` distance between adjacent rotor axes, `b`
distance between opposite rotor axes and `K_b ≈ 2` an empirical body-lift coefficient.
Source: P. J. Sanchez-Cuevas, G. Heredia, A. Ollero, *Characterization of the
Aerodynamic Ground Effect and Its Influence in Multirotor Control*, International
Journal of Aerospace Engineering, 2017, doi:10.1155/2017/1823056. (The equation was
transcribed from the paper; check it against the PDF before relying on exact numbers.)

## Additions in this simulator

* **Per-rotor evaluation.** A tilted vehicle has rotors at different heights, so
  ground effect also produces torque (partial ground effect).
* **Speed washout.** The excess thrust is multiplied by `exp(-(v_xy / v_ref)^2)`,
  `v_ref = 2.5 m/s`: in forward flight the ground cushion is blown away.
* **Validity clamp.** Rotor height is clamped at `0.5 R` and the denominator at 0.5.

For the default airframe (10-inch props, rotors 14 cm above the ground when landed),
the model gives +15 % thrust at touchdown, +10 % at 10 cm clearance, +5 % at 30 cm and
+2.5 % at 50 cm (about 3 N on a 2 kg vehicle at contact). That is
the region where the landing controller is fighting a force it does not know about.
