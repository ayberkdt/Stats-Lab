# From the equations of motion to a proved fuel bound

One Earth-Moon L2 halo orbit, 14.82 days, height 0.0140 length units, in the circular restricted
three-body problem. Program: `benchmarks/station_keeping_verified_orbit.py`. Record:
`benchmarks/results/station_keeping_verified_orbit.json`.

**Result.** For the model below every adapted rule needs at least 0.746938 m/s per year in the
long run, and one rule needs no more than 0.749340 m/s per year. The gap is 0.32 %.

## The model that the bound is about

- Restricted three-body problem with the mass ratio 0.012150584269940356 and the units 384400 km,
  1024.5 m/s and 4.342479844 days. These decimals define the model.
- 355 fixes per revolution at equal times, 1.0022 h apart. Each measures position and velocity with
  independent normal errors of 1 km and 0.01 m/s per axis.
- Just before each fix a random velocity change of 0.36 mm/s per axis, independent and normal. This
  stands for a random acceleration of 1e-7 m/s² that keeps its value for one hour.
  The other studies of this folder use 356 steps of 0.9994 h with the variance of the velocity change scaled by
  the step. That is another model. In floating point its least fuel is 0.7473 m/s per year; the second reader found 0.7478 for 355
  steps with scaled variance and 0.7474 for the model proved here (INDEPENDENT_REPRODUCIBILITY_AUDIT.md).
- Linear motion about the orbit. Corrections of any size and direction at any time, without errors
  of execution. The rule may use all fixes so far.
- Counted is the sum of the sizes of the corrections. Rules are admitted if the mean size of the
  growing coordinate, over the number of fixes, tends to zero along a sequence of times.

The bound says nothing about the nonlinear motion, an ephemeris model, or other errors.

## The chain

| Step | Condition that is verified | Outcome |
| --- | --- | --- |
| Orbit | Interval Newton: the image of a box of radius 1e-45 for `(x, vy, half period)` under `K(X) = u - C f(u) + (I - C F'(X)) (X - u)` lies in its interior. Then the box holds exactly one zero of `(y, vx, vz)` after half a period | `x = 1.180706366837944963755089`, `vy = -0.1569834662654458409706048`, radius below 2.5e-58 |
| Periodicity | Two perpendicular crossings of the plane `y = 0` (mirror theorem) | Period 14.825 days |
| Transition matrices | Taylor series of order 36 for the state and the variational equation. The remainder is bounded by the last coefficient over an enclosure of the solution on the whole step | One ball matrix per interval between fixes |
| Multipliers | Two of them are one, the others come in pairs `λ, 1/λ`. The traces of `M` and `M²` give the sums of the pairs | `λ = 1194.36351613069163916...`, radius 2e-47, simple. The other pair turns by 0.07765596 rad per revolution, so it is of size one |
| Adjoint vector | Linear system with ball coefficients, one entry set to one | Nonsingular, so the vector is unique |
| Effect of a correction | Size of the velocity part of `p Φ(t)^(-1)` on 16 pieces of each interval, by the mean value form | Upper and lower bounds apart by 2.6e-6 at most, relative |
| Filter | The Riccati map keeps the order of symmetric matrices. If it maps `P₊` below `P₊` and `P₋` above `P₋`, the periodic solution lies between | Gap 2e-36 |
| Innovations | `v_k = p_k (P⁻ - P⁺) p_k'` | Relative radius 2.2e-22 |
| Normal form | `m = p x` is constant between fixes, gains `N(0, v_k)` at a fix and `m → λ m` after a revolution | 355 variances and 355 prices |
| Bound | `|F_k'| <= price`, `E F_(k+1)(m + e) >= F_k(m) + r_k` for all `m`; reversed signs in a band for the ceiling | Sum of `r_k` |

The last step uses only means of piecewise quadratic functions of a normal variable, closed forms
with `erf`. Between the nodes the check uses convexity: a convex function lies under its
chord, and above it less the square of the width times the largest bend over eight. Beyond the
last node both sides are straight lines. So the inequality holds for every real `m`.

The functions `F_k` come from a dynamic programme in ordinary floating point. Nothing is assumed about
it. A bad proposal gives a bad bound, not a wrong one.

## Refinement

| Knots of the slope | Checked points per knot | Floor | Ceiling | Gap |
| --- | --- | --- | --- | --- |
| 24 | 4 | 0.742247 | 0.762459 | 2.7 % |
| 36 | 6 | 0.746173 | **0.749340** | 0.42 % |
| 48 | 8 | **0.746938** | 0.750467 | 0.47 % |

Each row is a proof on its own, so the best of each column may be combined. The ceiling with 48 knots is worse
than with 36 because its band ends at a knot; it is no sign of an error. Ordinary floating point
gives 0.7473 for the least fuel, inside the bounds.

Run time: 130 s for the orbit, the filter and the effects; 117, 134 and 227 s for the three rows with
ten processes on a loaded desktop computer.

## Eight orbits of the family

`benchmarks/station_keeping_verified_family.py` repeats the whole chain for eight orbits of the same family
(record `benchmarks/results/station_keeping_verified_family.json`, about 47 min with five processes).
Floors with 48 knots and 8 points, ceilings with 36 knots and 6 points. The first row repeats the bounds above. Floors are rounded down and ceilings up.

| Height | Fixes per revolution | Period (days) | Perilune (km) | Growth | Parts of a step | Floor (m/s per year) | Ceiling | Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0140 | 355 | 14.82 | 50811 | 1194.4 | 1 | 0.746938 | 0.749340 | 0.32 % |
| 0.03 | 354 | 14.80 | 50333 | 1132.4 | 1 | 0.741806 | 0.744178 | 0.32 % |
| 0.06 | 352 | 14.70 | 48610 | 923.6 | 1 | 0.722438 | 0.724934 | 0.35 % |
| 0.09 | 348 | 14.53 | 45978 | 655.3 | 1 | 0.690652 | 0.694852 | 0.61 % |
| 0.12 | 341 | 14.25 | 42494 | 397.1 | 2 | 0.646155 | 0.650760 | 0.71 % |
| 0.15 | 330 | 13.80 | 37919 | 194.9 | 2 | 0.586893 | 0.591581 | 0.80 % |
| 0.18 | 310 | 12.93 | 31187 | 63.8 | 4 | 0.501106 | 0.504914 | 0.76 % |
| 0.195 | 286 | 11.96 | 25329 | 21.7 | 8 | 0.410733 | 0.413989 | 0.79 % |

Near the Moon one series does not cover the hour between two fixes well enough, so the step is divided
into parts there. For the orbits after the first the box of the orbit has the half width 1e-34 (1e-45 above). The
distance of the perilune is computed in ordinary floating point and is not part of the proof.
No bound on the fuel is proved for orbits between those of the table. That an orbit exists there is proved:
`benchmarks/station_keeping_family_existence.py` covers every height from 0.002 to 0.196 with 74 tiles and
without a gap (record `benchmarks/results/station_keeping_family_existence.json`). It does not prove that the
orbit of a given height is the only one.

## What became of the assumption about the exponential function

ADR-0611 assumed that `exp` and `log` of the platform are correct within four units in the last
place. This chain does not use them. All functions come from the Arb library, whose results are balls
with proved radii.

## What still has to be trusted

1. The mirror theorem, that a Hamiltonian flow with an integral has two multipliers equal to one, and
   that the others come in reciprocal pairs. Textbook theorems, not formalized here.
2. That the filter covariance tends to the periodic solution for every start (known for
   observable and controllable systems), and that the filter and the control separate. Written.
3. The step from the inequalities to the fuel. **In Lean** (`floor`, `ceiling`).
4. The program itself, python-flint 0.x and Arb. The program was not verified formally. An independent
   check with ordinary floating point agrees in all intermediate values
   (INDEPENDENT_REPRODUCIBILITY_AUDIT.md).

## Limits of the result

Eight orbits of one family and one set of errors. The bound is for the growing coordinate alone. The best rule for
it lets the other five coordinates drift, so 0.7493 is a ceiling of the scalar problem and not of a usable mission. For all
coordinates see FULL_STATE_FUEL_ACCURACY_FRONTIER.md.

## Gate B

**Passed** for the task as set: one Earth-Moon L2 halo orbit, end to end, without an assumption on
the platform. The chain was later repeated for seven more orbits of the family (see above).
