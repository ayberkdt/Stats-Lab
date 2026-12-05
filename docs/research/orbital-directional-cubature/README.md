# Directional positive cubature for orbit uncertainty propagation

Status: experimental API (ADR-0395), measured 2026-12-04 on one machine
(Windows, Python 3.12.1, NumPy 2.2.6). Every number below comes from
`benchmarks/results/orbital_directional_cubature.json` unless another source is
named. The tables are in [`tables/benchmark.md`](tables/benchmark.md); figures
and tables are rebuilt by `tools/build_figures.py`.

## 1. Summary

- **Gain (moments).** An initial Gaussian orbit uncertainty is propagated with
  `m` Gauss–Hermite points along one whitened direction, times a positive rule
  of degree three or five on the five other directions. The direction is the
  whitened gradient of the semi-major axis. Once the along-track drift is
  large, this rule has a mean error 3 to 5 orders of magnitude smaller than
  the isotropic rules of the library, with fewer points. This holds in
  two-body motion and with J2 (§3).
- **Loss (small drift).** At small drift the directional rule is not better.
  At 20 periods with 1 km and 1 m/s (drift 0.075 rad), the positive degree-7
  rule (137 points) has a mean error of 4.3e-9 and the fully symmetric
  degree-9 rule (429 points) 1.9e-11. The directional rule with 150 points has
  1.1e-8. Source: `python benchmarks/orbital_directional_cubature.py --smoke`.
- **No gain (collision probability).** The linearized-covariance 2-D Pc
  already agrees with Monte Carlo within 3.1% in every case tried, up to
  0.75 rad of drift and at crossing angles of 10°, 90° and 175° (§4). A
  line-of-variations-style Pc built on the same direction brought no
  improvement and was dropped (§6).
- **Warning (collision probability).** The exactly propagated mean and
  covariance must not be used in the Gaussian Pc formula. That combination
  underestimated Pc by factors of 3.4 to 370 (§4).

## 2. Method

- **Rule ([EQ-MEAS-FUS-156]).** For `N(0, I_n)`, let `u` be a unit direction
  and `B` an orthonormal basis of its complement. The nodes are
  `a_i u + B y_j` with weights `w_i v_j`:
  - `(a_i, w_i)` is the `m`-point probabilists' Gauss–Hermite rule;
  - `(y_j, v_j)` is `positive_gaussian_rule(n - 1, k)`.

  Every weight is positive. The rule is exact for `p(u'z) q(B'z)` with
  `deg p <= 2m - 1` and `deg q <= k`. It is therefore exact for every
  polynomial of total degree at most `k`, and for polynomials in `u'z` up to
  degree `2m - 1`. The API is `directional_gaussian_rule` and
  `directional_cubature_transform`.
- **Direction ([EQ-AERO-ORBUQ-001]).** The direction is
  `u ∝ L' grad a(x)`, with `P = L L'` and
  `grad a = (2 a^2 r / |r|^3, 2 a^2 v / mu)`. In two-body motion the mean
  anomaly grows as `M_0 + n(a) t`. The part of the map that becomes most
  nonlinear over many revolutions is therefore a function of `a` alone, and
  to first order of `u'z`. With J2 the secular rates still depend mainly on
  `a`. The API is `semi_major_axis_gradient` and `orbital_cubature_transform`.
- **Cost.** `m` times the complement points: 70, 150 and 310 for `m = 7, 15,
  31` with `k = 3` in six dimensions, and 630 and 1 302 with `k = 5`. The
  direction costs one gradient evaluation.

## 3. Moments: measured gains

Setup:
- LEO state: `a = 7000` km, `e = 0.01`, `i = 50°`, RAAN 30°, argument of
  perigee 40°, mean anomaly 0.
- Initial covariance: diagonal, with `sigma_p` km per position axis and
  `sigma_v` km/s per velocity axis.
- Dynamics:
  - two-body: closed-form Kepler with f and g functions;
  - J2: RK4 with 400 steps per period. The 400 against 800 step check on the
    mean orbit over 20 periods is 2.8 m.
- Reference: the directional rule with `m = 91` and a degree-7 complement. It
  agrees with `m = 61` to 1.2e-11 or better in every case. Monte Carlo with
  2e4 samples agrees within 0.8 to 1.6 of its standard error, 1.7e-2.
- Errors:
  - mean error: the Mahalanobis norm of the mean difference in the reference
    covariance;
  - covariance error: the relative Frobenius norm.

![Mean error against points](figures/moment_error_by_points.png)

*Figure 1. Mean error (in reference standard deviations) against the number of
points, J2, 100 periods. (a) 1 km and 1 m/s, along-track drift standard
deviation 0.37 rad; (b) 3 km and 3 m/s, 1.12 rad. Isotropic rules: positive
degree 3, 5, 7 (12, 44, 137 points) and fully symmetric degree 7, 9 (244, 429).*

Mean error of the best isotropic rule (fully symmetric degree 9, 429 points)
against the directional rule:

| Case | Drift SD (rad) | Degree 9 (429) | Directional, 150 points | Directional, 310 points |
|:---|---:|---:|---:|---:|
| Two-body, 1 km / 1 m/s, 100 periods | 0.37 | 6.4e-5 | 1.4e-8 | 1.4e-8 |
| Two-body, 1 km / 1 m/s, 300 periods | 1.12 | 6.3e-2 | 8.3e-7 | 1.6e-8 |
| Two-body, 10 km / 10 m/s, 20 periods | 0.75 | 4.2e-3 | 1.7e-6 | 1.7e-6 |
| J2, 1 km / 1 m/s, 100 periods | 0.37 | 7.0e-5 | 1.7e-8 | 1.7e-8 |
| J2, 10 km / 10 m/s, 20 periods | 0.75 | 6.7e-3 | 1.8e-6 | 1.8e-6 |
| J2, 3 km / 3 m/s, 100 periods | 1.12 | 6.7e-2 | 1.4e-5 | 1.6e-7 |

Observations:
- The complement degree caps the accuracy once the line is resolved. With
  `k = 3` the error stops falling at 1e-8 (1 km) and 1e-6 (10 km). With
  `k = 5` and `m = 31` it reaches 1e-10 to 1e-12.
- At 1.12 rad of drift, 15 line points are not enough. In the J2 3 km case,
  15 points give 1.4e-5 with either complement and 31 points give 1.6e-7.
- No case was run with drift beyond about 1.1 rad, apart from the scratch runs
  in §6, where every rule including the reference failed at 11 rad.

## 4. Collision probability: no gain, one warning

Setup:
- A deterministic secondary is placed at the nominal time of closest approach
  with a given crossing angle and zero miss.
- The hard-body radius is chosen so that the linear Pc is about 2e-3.
- Monte Carlo uses 1e6 samples. Each sample's closest approach is refined by
  Newton steps on `r.v = 0`.
- Linear: the covariance from a finite-difference state-transition matrix, in
  `uncertis.engineering.aerospace.collision_probability`.
- Exact moments: the same formula fed with the mean and covariance of the
  `m = 61`, degree-7 directional rule.

![Pc ratios](figures/pc_ratio.png)

*Figure 2. Ratio of the Gaussian Pc to Monte Carlo (log scale). Grey bars:
Monte Carlo 95% interval (±4% to ±6%, mostly under the markers).*

| Initial SD | Periods | Crossing | MC Pc (s.e.) | Linear / MC | Exact moments / MC |
|:---|---:|---:|---:|---:|---:|
| 1 km, 1 m/s | 5 | 90° | 1.93e-3 (4.4e-5) | 0.969 | 0.298 |
| 1 km, 1 m/s | 50 | 90° | 1.22e-3 (3.5e-5) | 0.990 | 0.0050 |
| 1 km, 1 m/s | 50 | 175° | 1.89e-3 (4.3e-5) | 1.017 | 0.0033 |
| 1 km, 1 m/s | 50 | 10° | 1.05e-3 (3.2e-5) | 1.014 | 0.0059 |
| 10 km, 10 m/s | 20 | 175° | 1.25e-3 (3.5e-5) | 1.015 | 0.0027 |

Observations:
- **Linear Pc.** It agrees with Monte Carlo within 1.4 standard errors in
  every case. The encounter-plane projection removes the along-track (timing)
  component, which carries most of the nonlinearity.
- **Exact moments.** The Cartesian mean of a curved distribution lies inside
  the orbit, off the nominal trajectory, so the Gaussian built on it misses
  the conjunction. Better moments give a worse Pc here.
- **Consequence.** `orbital_cubature_transform` states this in its docstring.
  Use the propagated moments for filtering, covariance realism and summaries;
  compute Pc from the nominal-trajectory linearization or from Monte Carlo.

## 5. Literature register

Read status is given per source. The checks used web search; most full texts
were not available.

| Item | Status | Sources |
|:---|:---|:---|
| Positive weights as a design goal for orbit uncertainty propagation | Known | [REF-ADURTHI-2018] pp. 1–3 read (CUT; calls a minimal positive rule in arbitrary dimension open) |
| Gaussian-mixture splitting along a chosen direction for orbits | Known | Vittaldev & Russell 2016, Horwood & Poore 2011 (snippets); Kulik & LeGrand, arXiv:2412.00343 (abstract; HTML partly read 2026-12-05): direction from nonlinearity and whitening, and in their two-body example the second-order criterion picks the semi-major-axis direction for splitting (from the summarised part of the HTML) |
| One-dimensional sampling along a direction of the initial uncertainty | Known in asteroid impact monitoring | line of variations, Milani et al., Icarus 173 (2005) (citation only); Del Vigna et al., arXiv:2007.02610 (abstract) |
| Gauss–Hermite along the semi-major-axis direction times a low-order rule elsewhere, for orbits | Not found | potentially novel — literature verification incomplete |
| A line-of-variations Pc for Earth-orbit conjunctions | Not found | not pursued (§6) |
| Exact-moment Gaussian Pc worse than linear Pc | Not found | potentially novel observation — literature verification incomplete; Alfano 2006 and Sabol et al. 2010 discuss nonlinear relative motion and non-Gaussian Cartesian distributions (snippets) |

Product rules in rotated coordinates and Gauss–Hermite quadrature are
classical. Dimension-adaptive and active-subspace quadrature also adapt the
resolution per direction. The contribution claimed here is narrower:
- the physical choice of the direction;
- its pairing with a positive complement rule;
- the measurements.

## 6. Failed experiments and negative results

- **Gauss–Hermite slicing for Pc.** `Pc = sum_j w_j Pc_j` over Gauss–Hermite
  slices along `u` overestimated Pc by a factor of 29. The slice-centre miss
  distance moves by about 93 km per unit of `u'z`, so `Pc(alpha)` is a spike
  much narrower than the node spacing. (Scratch run, 5 periods, 90°.)
- **Line-of-variations-style Pc.** This interpolated the conditional relative
  state and covariance in `alpha` (Chebyshev, `m = 15` or 31 slices) and
  integrated `Pc(alpha)` on a fine grid.
  - At up to 0.19 rad of drift it reproduced the linear Pc to four digits.
  - At 0.75 rad it gave 0.51 to 0.61 of Monte Carlo and did not converge in
    `m`: the closest-approach search of the outer slices jumped, and the
    interpolated covariance lost positive definiteness.
  - Dropped: the linear Pc was already within the Monte Carlo error.
- **Very long horizons.** At 300 periods with 10 km and 10 m/s (drift
  11 rad), every rule including the reference failed. The along-track
  distribution wraps around the orbit, and no Gaussian-weighted rule along
  one line resolves it. (Scratch run.)

## 7. Open problems

- A rank-`r` version for dynamics with several secular directions. J2 node
  and perigee rates were not needed at the tested horizons.
- An automatic direction from pilot gradients (active subspace) for dynamics
  without an analytic secular variable.
- Drift beyond one revolution: a rule on the circle for the mean anomaly.
- Full-text verification of the literature register (§5).
- An a-priori error bound for the line and complement parts, with the
  required `line_points` as a function of drift and eccentricity, is in
  [`../orbital-cubature-error-bounds/README.md`](../orbital-cubature-error-bounds/README.md)
  (ADR-0398). Its §6.1 attributes the J2 excess to the error normaliser and
  to slower-decaying J2 orbit harmonics (ADR-0399).
