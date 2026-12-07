# ADR-0490: Aerospace model checks: scale-free collision probability and flagged nozzle and entry limits

- Status: Accepted
- Date: 2026-12-07

## Context

Models in `uncertis.engineering.aerospace` returned wrong or unflagged
results while reporting success. Each finding below was reproduced on the
previous code before any change. Severity follows ADR-0481: P1 is a wrong
result reported as valid, P2 a loss of accuracy or a failure that is
reported, P3 a minor matter. None of the models supports a qualification
or flight-readiness statement, and nothing here changes that.

1. **Planar collision probability at extreme length scale (P1).** The
   probability is homogeneous of degree zero in length: with an isotropic
   covariance `s^2 I`, a miss distance `2 s` and a hard-body radius `s` the
   value is `0.0818923036305940` for every `s`. `foster_probability`
   returned `0` with `converged=True` for `s >= 1e78`, because the
   determinant of the covariance overflows. `collision_probability` with
   `method="exact"` raised `OverflowError` at `s = 1e77`, `"small-object"`
   raised `OverflowError` for `s >= 1e78`, and `"foster"` and
   `"small-object"` raised `ZeroDivisionError` for `s <= 1e-100`.
2. **`coast_arc` with a large step (P2).** The fixed-step RK4 has no error
   control. On an orbit of eccentricity 0.99 from perigee over 20000 s, the
   final altitude with a step of 100 s differed from that of the 1 s run
   by 327.4 m, with a step of 500 s by 225052.2 m and with a step of 2000 s
   by 74853411.4 m (final altitudes `75758641.3`, `75758313.9`, `75533589.1`
   and `905229.9` m). The function returns a tuple and said nothing.
3. **`simulate_solid_motor` with a heavily over-expanded nozzle (P2).** An
   end-burning grain with a throat diameter of 0.04 m, an expansion ratio
   of 8 and an ambient pressure of 101325 Pa (chamber pressure 371 kPa)
   returned an initial thrust of `-224.43 N`, a total impulse of
   `-47627.3 N s` and a specific impulse of `-73.61 s` with
   `converged=True`. The ideal one-dimensional thrust was evaluated at a
   pressure where real flow separates, and nothing in the result said so.
4. **The error estimate of `collision_probability(method="exact")`
   (P3).** For a centred disc of radius `1e-6` standard deviations the
   relative error was `1.68e-11` and the reported `error_estimate` was
   `4.46e-14` of the value, 377 times too small. The estimate measures the
   truncation of the quadrature, not the rounding of the chord
   probabilities, which grows as the disc shrinks against the covariance.
5. **Small arguments (P3).** `exit_mach_from_area_ratio` at an area ratio
   of `1 + 1e-14` returned a value of `M - 1` that was off by 94 % to 180 %
   (three values of the heat-capacity ratio `gamma`), at `1 + 1e-12` by
   0.63 % to 4.9 %, because the absolute tolerance on the residual is
   loose near the sonic point. `rocket_equation_delta_v` at
   `m0 / mf - 1 = 1.11e-15` was off by 2.34 %, because the quotient of two
   nearby masses rounds to a multiple of `2^-52`. The altitude of
   `vertical_burn_closed_form` at a burned fraction `x = 1e-16` was off by
   147 % and at `x = 1e-12` by `4.84e-5`, because `(1 - x) ln(1 - x) + x`
   subtracts numbers of size `x` to leave `x^2 / 2`.
6. **`simulate_entry(atmosphere="us76")` above 86 km (P3).** Above 86 km
   the atmosphere is continued by an isothermal extension that is not the
   1976 standard. `atmosphere()` flags this, but `EntryResult` carried
   nothing, so a run from 120 km looked like a run in the standard
   atmosphere.

## Decision

1. **Plane data are rescaled by an exact power of two.** A private function
   `_length_rescaled` is applied in `foster_probability` and at the single
   entry `_plane_probability` that every method of `collision_probability`
   passes through. When the binary exponent of the largest variance lies
   outside `[-200, 200]` (variances outside about `1e-60 .. 1e60` m^2), the
   miss vector and the radius are multiplied by `2^k` and the covariance by
   `2^(2k)` with `k = -(e // 2)`, which brings the largest variance close
   to one. A power of two changes no mantissa, so the probability is the
   same. Inside the range the data are used as given. If the miss vector
   or the radius cannot be represented after the rescaling, or the radius
   underflows to zero, the call raises `ValueError` and says that the
   probability is outside the range of doubles.
2. **The error estimate of `"exact"` includes the rounding of the chord
   probabilities.** The estimate is the larger of the quadrature estimate
   and `eps max(1, t) / min(1, R / s) P`, where `s` is the smaller
   standard deviation, `t` the offset of the miss along the minor axis in
   units of `s`, `R` the radius and `P` the probability. It is an
   estimate, not a bound.
3. **`coast_arc(max_energy_drift=1e-6)`.** The keyword-only argument limits
   the largest relative drift of the specific energy over the steps,
   `max_i |E_i - E_0| / max(|E_0|, 1e-3 (v_0^2 / 2 + |U_0|))`, where `U`
   is the potential energy; the second term keeps an arc near escape energy
   from being refused for a vanishing denominator. The energy is
   `v^2 / 2 - mu / (R + h)`, or `v^2 / 2 + g0 h` with
   `uniform_gravity=True`. A larger drift raises `ValueError` with the
   drift, the limit and the step, and says to reduce `max_step`. `None`
   disables the check. The return type is unchanged. The default `1e-6`
   lies between the drift of the default 1 s step on the `e = 0.99` orbit
   (`3.45e-12`) and the drift of a 100 s step there (`2.67e-4`); for an
   `e = 0.9` orbit the drift is `2.57e-13` at 1 s and `8.86e-8` at 25 s
   (all over 20000 s).
4. **`simulate_solid_motor` lists what makes the ideal thrust invalid.**
   `SolidMotorResult` gains the appended field `flow_warnings`, a tuple of
   strings. At the trace point of the peak chamber pressure, where the
   nozzle is least over-expanded (so a condition that holds there holds at
   every lower pressure of the burn), an entry is made when the ideal exit
   pressure is below `0.4` of the ambient pressure (ambient pressure above
   zero) and when the ideal thrust is negative. When the tuple is not
   empty, a `NozzleFlowWarning` (a `UserWarning`, defined in
   `uncertis.engineering.aerospace.solid_motor` and issued by
   `simulate_solid_motor`) is issued. Separation is not modelled;
   `converged` describes the integration only and the values of the trace
   are not changed. The ratio is the constant `SUMMERFIELD_RATIO` that
   `separation_margin` already uses; the repository describes the
   criterion as an empirical rule of thumb. The bibliographic entry for the
   book cited for it lists flow separation in over-expanded nozzles among
   its topics but does not record the value, and no entry here records a
   check of the value against the book, so the value `0.4` is not
   independently sourced by this record.
5. **Quantities near the sonic point, and small differences of masses and
   burned fractions, are computed without cancellation.**
   - `exit_mach_from_area_ratio` solves for `x = M - 1`. `ln(A / A*)` is
     evaluated as `p [ln(1 + u) - u] - [ln(1 + x) - x] + x^2 / 2` with
     `u = (gamma - 1) / (gamma + 1) x (2 + x)` and
     `p = (gamma + 1) / (2 (gamma - 1))` for `x < 1/2` (every term has the
     size `x^2`; `ln(1 + z) - z` is summed as a series for `z < 1/4` and
     computed directly above), with the derivative
     `2 x (2 + x) / (M (2 + (gamma - 1) M^2))`. The tolerance on the
     residual is relative to `min(1, ln epsilon)`. `AreaMachSolution` gains
     the appended field `mach_excess` holding `M - 1`, because `mach = 1 +
     x` rounds to a multiple of `2.2e-16`.
   - `rocket_equation_delta_v` uses `log1p((m0 - mf) / mf)` when that
     excess is below one.
   - `vertical_burn_closed_form` sums `B(x) = (1 - x) ln(1 - x) + x =
     sum_(n >= 2) x^n / (n (n - 1))` for `x < 1/4` (positive terms until a
     term is below `1e-18` of the sum) and uses the closed form above.
6. **`EntryResult.atmosphere_extended`.** An appended boolean, true when any
   density evaluation of a `"us76"` run (including the intermediate stages
   of a step and the located end point) was above 86 km geometric
   altitude (84852 m geopotential). It is always false for an exponential
   atmosphere. No value of the result changes.

## Consequences

- New arguments and fields: `coast_arc(max_energy_drift=...)`,
  `SolidMotorResult.flow_warnings`, `AreaMachSolution.mach_excess` and
  `EntryResult.atmosphere_extended`, each appended with a default. New
  warning class `NozzleFlowWarning`, defined in
  `uncertis.engineering.aerospace.solid_motor`, issued by
  `simulate_solid_motor` and exported from `uncertis.engineering.aerospace`.
- New refusals: a `coast_arc` call whose relative energy drift exceeds the
  limit (the drift at `max_step` of 100, 500 and 2000 s on the `e = 0.99`
  orbit was `2.67e-4`, `0.183` and `39.9`), and a non-positive
  `max_energy_drift`. A caller that used a coarse step on purpose must pass
  a larger limit or `None`. `collision_probability` and
  `foster_probability` raise `ValueError` where the radius or miss vector
  cannot be represented against the covariance scale, in place of an
  overflow, a division by zero or a silent zero.
- Changed values: the collision probability at lengths outside
  `1e-60 .. 1e60` m^2 variance (every method now returns the value of the
  unit problem); `error_estimate` of `"exact"` where the disc is small
  against the covariance (at a radius of `1e-6` standard deviations the
  estimate is `2.22e-10` of the value, against a true error of `1.68e-11`;
  it now exceeds the true error by a factor of 10 to 100 on the six cases
  measured); the last digits of `exit_mach_from_area_ratio` (5 of 15
  ordinary cases differ in the last place) and of the altitude of
  `vertical_burn_closed_form` (2 of 3 ordinary cases differ by up to
  `1.8e-15` relative).
- `exit_mach_from_area_ratio` still returns `mach` as `1 + x`; the relative
  error of `mach - 1` is up to `5.74e-10` at an area ratio of `1 + 1e-14`
  because of that rounding, and the field `mach_excess` holds the accurate
  difference.
- Cost: `coast_arc` evaluates the energy at every step (no additional
  right-hand-side evaluations); the nozzle solver does a few more
  arithmetic operations per iteration.
- Not changed: the refusal of `_require_conditioned` for a covariance whose
  smaller eigenvalue is at most `1e-10` of the larger one, so a covariance
  `diag(1e10, 1)` is still refused. Against 55-digit references, with the
  guard removed, the `"exact"` and `"foster"` methods have a relative error
  below `7e-16` at every ratio tried (`1e-8` to `1e-16`) when the axes are
  aligned. With the axes rotated by 0.3 rad and the miss off the axis the
  errors are `1.47e-8` (`"exact"`) and `9.41e-10` (`"foster"`) at a ratio of
  `1e-10`, and `6.26e-5` and `4.60e-6` at `1e-14`. The method
  `"small-object"` is an approximation whose relative error is `2.20` on
  the axis and `-0.954` off it at the miss and radius used. The data do not
  support loosening the threshold, and the threshold, which sees
  eigenvalues only, was left as it is.
- Not changed: `flow_warnings` is evaluated at the peak chamber pressure
  only, so a run that is attached at its peak but over-expanded during
  start-up or tail-off is not flagged. The ratio `0.4` is a rule of thumb
  for free-shock separation and is not a flow model. `atmosphere_extended`
  reports the use of the extension and does not correct it.

## Verification

References are 50 to 60-digit mpmath evaluations that use no library
routine (the Poisson mixture of incomplete gamma functions for the
isotropic planar probability, bisection in 60 digits for the area-Mach
relation, the closed forms of the burn). The test module is skipped when
mpmath is not installed.

| Check | Before | After |
|---|---|---|
| `s = 1e-150`, `1e-100`: `foster`, `small-object` | `ZeroDivisionError` | `0.08189230363`, `0.06766764162` |
| `s = 1e77`, method `exact` | `OverflowError` | `0.08189230363` |
| `s = 1e78` to `1e150`: `foster`; `small-object` | `0` with `converged=True`; `OverflowError` | `0.08189230363`; `0.06766764162` |
| `error_estimate` over the true error, `R = 1e-6`, miss 0 (relative to value) | estimate `4.46e-14`, true `1.68e-11` | estimate `2.22e-10`, true `1.68e-11` |
| Same, `R = 1e-6`, miss 5 | estimate `4.76e-12`, true `1.26e-11` | estimate `1.11e-9`, true `1.26e-11` |
| `coast_arc`, `e = 0.99`, `max_step` 100 s | final altitude `75758313.9` m, silent | `ValueError`, drift `0.000267` |
| Same, 500 s; 2000 s | `75533589.1` m; `905229.9` m, silent | `ValueError`, drift `0.183`; `39.9` |
| Same, 1 s and 10 s | `75758641.3` m | `75758641.3` m |
| Over-expanded solid motor | thrust `-224.43 N`, impulse `-47627.3 N s`, `Isp = -73.61 s`, `converged=True`, no flag | same values, `flow_warnings` of two entries (exit pressure `5949 Pa` against `4.053e+04 Pa`; negative thrust `-224.4 N`), `NozzleFlowWarning` |
| `M - 1` at area ratio `1 + 1e-14`, `gamma` 1.1, 1.4, 1.67 | `9.41e-01`, `1.80`, `1.39` (relative error) | `mach_excess`: `2.21e-16`, `1.30e-17`, `-4.66e-18` |
| Same, `1 + 1e-12` | `6.33e-3`, `4.87e-2`, `2.35e-2` | `mach_excess`: `-1.93e-17`, `1.16e-18`, `8.70e-16` |
| Same, `1 + 1e-10`, `1 + 1e-8` (worst of three `gamma`) | `1.74e-4`, `1.79e-6` | `mach_excess` at most `1.46e-16` and `6.21e-16`; `mach - 1`: `8.64e-12`, `3.61e-13` |
| `rocket_equation_delta_v`, `m0 / mf - 1 = 1.11e-15` | relative error `-2.34e-2` | `-2.50e-17` |
| `vertical_burn_closed_form` altitude, `x = 1e-16`; `1e-12` | `1.47`; `4.84e-5` | `-1.79e-16`; `-7.31e-17` |
| `simulate_entry("us76")` from 120 km; from 80 km; exponential from 120 km | no field | `atmosphere_extended` true; false; false; peak deceleration and heat load identical |
| Ordinary inputs (71 printed values: probabilities, coast arcs, motor traces, Mach numbers, entries) | | 64 identical bit for bit; 5 Mach numbers and 2 altitudes differ in the last digits |
| `tests/test_assurance_aerospace_checks.py` | 96 failed, 10 passed, 134 subtests passed | 21 passed, 219 subtests passed |

## References

- [REF-NASA-CARA-HANDBOOK, Appendix N] for the planar collision
  probability; [EQ-AERO-PC-002].
- [REF-HIGHAM-2002] for the rounding-error model behind the allowance of
  decision 2.
- [REF-SUTTON-BIBLARZ-2017] for isentropic nozzle flow and the
  area-Mach relation [EQ-AERO-LRE-002], and as the entry cited for the
  separation rule of [EQ-AERO-LRE-007]; its entry does not state the
  value `0.4`.
- [EQ-AERO-ASC-002] and [EQ-AERO-ASC-006] for the coast arc and the vertical
  burn; [EQ-AERO-SRM-006] for the nozzle state of the solid motor.
- ADR-0481 for the severity scale.
