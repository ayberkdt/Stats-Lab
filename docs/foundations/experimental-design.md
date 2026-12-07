# Optimal and Bayesian Experimental Design

`uncertis.measurement.design` chooses *where to measure*. The classical half
(`measurement.design.optimal.classical`) optimizes the information matrix of a linear or locally
linearized regression model. The Bayesian half (`measurement.design.bayesian.expected_gain`) scores
experimental conditions of a calibration-style problem by their expected
information gain (EIG). Every number below was computed with the library and
is asserted, or recomputed, in `tests/test_experimental_design.py`.

## 1. Approximate designs and the information matrix (EQ-OED-INFO-001)

An approximate design `xi` puts weight `w_i` on the point `x_i`. For the model
`E[y|x] = f(x)' beta`, its per-run information matrix is
`M(xi) = sum_i w_i f(x_i) f(x_i)'`. An exact design with `n_i` runs at `x_i`
has `w_i = n_i / n`. Working with weights turns a combinatorial problem into a
concave optimization over the probability simplex.

```python
from uncertis.measurement.design import ApproximateDesign, information_matrix, polynomial_basis

xi = ApproximateDesign.uniform((-1.0, 0.0, 1.0))
information_matrix(xi, polynomial_basis(2))
# ((1.0, 0.0, 0.6667), (0.0, 0.6667, 0.0), (0.6667, 0.0, 0.6667)); 0.6667 is 2/3
```

## 2. Criteria (EQ-OED-CRIT-001)

`design_criterion(xi, basis, "D" | "A" | "E" | "I", region=...)` returns
`log det M`, `tr M^-1`, `lambda_min(M)`, or the average of
`d(x) = f(x)' M^-1 f(x)` over region points. For the three-point design above:

| Criterion | Value | Closed form |
|---|---|---|
| D | `log det M = -1.909543` | `log(4/27)` |
| A | `9` | `3 + 3/2 + 9/2` |
| E | `0.146149` | `(5 - sqrt 17)/6` |
| I (21-point grid on [-1, 1]) | mean of `3 - 4.5x^2 + 4.5x^4` | exact |

A singular `M` gives `D = -inf` and `A = I = inf`, never an exception.

## 3. The equivalence theorem (EQ-OED-KW-001)

For every design `sum_i w_i d(x_i, xi) = tr(M^-1 M) = p`, so the largest
standardized variance is at least `p`. Kiefer and Wolfowitz proved that it
equals `p` exactly when `xi` is D-optimal. `equivalence_check` evaluates
`max_x d(x, xi)` on a candidate set and also reports the bound
`D-efficiency >= exp(1 - max d / p)`, which follows from concavity of
`log det`.

| Design (quadratic, p = 3) | `max d` | Bound | True D-efficiency |
|---|---|---|---|
| `{-1, 0, 1}`, weights 1/3 | `3.000000` | `1.000` | `1` |
| uniform on 21 grid points | `7.482` at `x = -1` | `0.224` | `0.642` |

At the optimum `d(x) = 3 - 4.5x^2 + 4.5x^4` (checked on 2001 points), which
touches `p = 3` only at `-1, 0, 1`.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/experimental-design-equivalence-dark.png"><img alt="Design weights above the standardized variance function of the D-optimal quadratic design and of the uniform grid design" src="../images/guides/experimental-design-equivalence.png"></picture>

*The equivalence theorem made visible: the D-optimal design keeps `d(x)` at or below `p = 3` and reaches it (3.000) only at its support, while the uniform grid design peaks at 7.48 at the ends of the region, which bounds its D-efficiency from below by 0.224.*

## 4. Approximate D-optimal designs on a grid (EQ-OED-MULT-001, EQ-OED-FW-001)

`d_optimal_design(candidates, basis, method=...)` stops when
`max d <= p (1 + tolerance)`, i.e. with a certified efficiency of at least
`exp(-tolerance)`.

| Problem | Method | Iterations | Result |
|---|---|---|---|
| Quadratic, grid step 0.1 on [-1, 1], tol `1e-6` | multiplicative | 686 | `{-1, 0, 1}`, weights `1/3 +/- 1.5e-5`; `log det = -1.909543` |
| Same, tol `1e-3` | Fedorov-Wynn | 1989 | efficiency `0.99950` (bound `0.99900`) |
| Straight line, grid on [2, 5] | multiplicative | 113 | `{2, 5}`, weights `1/2` |

Grid algorithms leave tiny weights on neighbours of the true support points.
`ApproximateDesign.condensed(min_weight=..., merge_distance=...)` drops and
pools them. The multiplicative algorithm converges much faster here. The
Fedorov-Wynn steps zig-zag near the optimum, and a `1e-6` tolerance took more
than 20000 iterations.

## 5. Exact designs (EQ-OED-ROUND-001, EQ-OED-EXCH-001)

`efficient_rounding(xi, n)` applies the Pukelsheim-Rieder rule. Weights
`(1/3, 1/3, 1/3)` with `n = 10` give counts `(4, 3, 3)`, and weights
`(1/2, 1/2)` with `n = 7` give `(4, 3)`. `exchange_exact_design` then performs
best-improvement Fedorov exchanges. Starting from runs `(4, 3, 3)` at
`(-0.5, 0.2, 0.9)` with `log det = -4.078`, it made 11 exchanges and reached
`(4, 3, 3)` at `(-1, 0, 1)` with `log det = -1.938`. That is a D-efficiency of
`0.9906` relative to the approximate optimum; the integer constraint costs
the rest.

## 6. Local designs for nonlinear models (EQ-OED-LOCAL-001)

For `eta(t) = A exp(-k t)` the information depends on the unknown `theta`.
`LocalLinearization(response, nominal)` uses the gradient at a nominal value
as the basis. With two points and weights `1/2`,

```text
det M = A^2 exp(-2k(t1 + t2)) (t2 - t1)^2 / 4.
```

This decreases in `t1`, so `t1 = 0`; and `t^2 exp(-2kt)` peaks at `t = 1/k`.
The local D-optimal design is therefore `{0, 1/k}` with equal weights,
whatever the value of `A`. The test confirms this three ways for `k = 0.5`:

- A brute-force search over all pairs of a `0.02` grid on `[0, 6]` finds
  `(0, 2.0)`.
- The multiplicative algorithm on a grid of step `0.25` converges in 766
  iterations to `{0, 2}` with weights `0.50002 / 0.49998`. It used 100
  response evaluations, which is 25 candidates times `2 d`.
- The equivalence check on 601 points gives `max d = 2.000000`, for both
  `A = 3` and `A = 30`.

A local design is only as good as its nominal value. If `k` is uncertain,
use the Bayesian criteria below.

## 7. Expected information gain (EQ-OED-EIG-001)

`EIG(D) = E[log p(y | theta, D) - log p(y | D)]` is the mutual information
between parameters and data. It is the expected KL divergence from the prior
to the posterior, and it does not change under reparameterization.
`BayesianDesignProblem(model, noise)` takes the prior from
`model.inputs` and one known-scale Gaussian `NoiseModel` per observed
quantity. `BayesianDesignProblem.from_calibration(problem)` reuses an existing
`CalibrationProblem`. A *condition* is a mapping of deterministic inputs, as in
`Experiment.conditions`.

### 7.1 Closed form (EQ-OED-EIG-LIN-001)

For `y = J theta + e`, the EIG is `1/2 log det(I + Sigma J' R^-1 J)`. The
example below uses the line `a + b x` with prior `N(0, 1) x N(0, 4)` and
`x = (-1, 0.5, 1)`:

| Noise sd | 2.0 | 1.5 | 1.0 | 0.5 | 0.25 | 0.1 |
|---|---|---|---|---|---|---|
| EIG (nats) | 0.8636 | 1.2198 | 1.8318 | 3.0710 | 4.4159 | 6.2365 |

`linearized_information_gain` (one linearization at the prior median) and
`laplace_information_gain` (EQ-OED-LAP-001) reproduce `1.219830` to `1e-8`.
For a linear model with a Gaussian prior, both are exact.

### 7.2 Nested Monte Carlo (EQ-OED-NMC-001)

| sd | Estimator | N | M | Model evals | Estimate +/- SE | Exact |
|---|---|---|---|---|---|---|
| 1.5 | fresh inner (Ryan) | 300 | 60 | 54 900 | `1.336 +/- 0.096` | 1.220 |
| 1.5 | reuse outer (Huan-Marzouk) | 800 | 800 | 2 400 | `1.266 +/- 0.042` | 1.220 |
| 0.1 | fresh inner | 300 | 20 | 18 900 | `108 +/- 11` | 6.237 |
| 0.1 | reuse outer | 200 | 200 | 600 | `4.972 +/- 0.045` (`<= log 200 = 5.30`) | 6.237 |

The bias has a known sign, and the `sd = 0.1` rows show it clearly:

- **Fresh inner samples.** Jensen's inequality makes the inner log-evidence
  too small, so the estimate is biased **upward**. The bias is `O(1/M)`
  (Ryan; Rainforth et al.). When the EIG is large, the posterior covers a
  fraction of roughly `e^-EIG` of the prior. Almost no inner draw then lands
  near the data, and the estimate blows up. You need `M >> e^EIG`, and
  `M ~ sqrt(N)` once the bias is in its asymptotic regime.
- **Reused samples.** Huan and Marzouk reuse the outer draws as the inner
  sample, including `theta_n` itself. This cuts model evaluations from
  `N (1 + M)` to `N` per condition. Each term is then a prior contrastive
  bound (Foster et al.), so the estimate is biased **downward** and can never
  exceed `log N`. The shared inner sample also correlates the terms, so the
  reported SE is optimistic.

With a moderate EIG (`sd = 1.5`) both estimators land within 4 SE of the
closed form, as the test asserts.

### 7.3 Monotonicity in noise

Halving the noise must increase the EIG. The test checks this for the closed
form, the linearized form, and nested MC with reuse. Nested MC used one seed
for every noise level (common random numbers) and gave
`0.916, 1.883, 3.048, 4.216` for `sd = 2, 1, 0.5, 0.25`.

## 8. Greedy sequential design (EQ-OED-GREEDY-001)

`greedy_design(problem, candidates, size, method=..., baseline=...)` adds the
candidate that maximizes the EIG of the enlarged design. By the chain rule,
that is the candidate with the largest information conditional on the
earlier choices. The baseline and every candidate design at every step are
scored with one common random stream, so *differences* between scores are much
less noisy than the scores. For Laplace the same prior draws are reused, and
each per-draw term can only grow when a condition is added, so the reported
increments are never negative.

- **Slope only** (`y = b x`, `x in {0, 0.25, ..., 1}`). The greedy rule picks
  `x = 1` three times; the EIG `1/2 log 4` is the closed form.
- **Intercept and slope on [-1, 1].** It picks `x = -1` first (a tie with
  `x = 1` goes to the earlier candidate) and then `x = 1`, which is the
  classical D-optimal pair. The EIG equals the closed form for `{-1, 1}`.
- **Decay** (`A ~ N(3, 0.3^2)`, `k ~ LogNormal(log 0.5, 0.2)`,
  `sd = 0.1`, `t in {0, 0.5, ..., 6}`, Laplace with 8 draws).
  - Step 1 picks `t = 0`. Its EIG is `1/2 log(1 + (0.3/0.1)^2) = 1.1513`,
    because `t = 0` informs only `A`.
  - Step 2 picks `t = 2.0 = 1/k`, raising the EIG to `2.062`. The candidate
    scores peak at `t = 2` (`2.062`) against `2.043` at `1.5` and `2.032`
    at `2.5`.
  - This reproduces the local design of Section 6 without fixing `k`. The
    search cost 1248 model evaluations.
  - With `baseline=[{"t": 0}]`, the first added point is `t = 2`.
  - For `{0, 2}`, Laplace gives `2.029 +/- 0.015` and nested MC with reuse
    (`N = 400`) gives `1.903 +/- 0.063`. Laplace ignores posterior skewness;
    nested MC is biased low.

## 9. Bayesian optimization (EQ-DES-BO-001 to EQ-DES-BO-006)

Sequential design can also aim at the optimum of an expensive function
instead of at information about parameters. A Gaussian process is fitted to
the evaluations so far; its predictive mean `mu(x)` and standard deviation
`s(x)` define an acquisition function whose maximizer is evaluated next.

- **Expected improvement.** With incumbent `f*` and minimization,
  `EI = E[max(f* - F, 0)] = s h(z)`, `h(z) = phi(z) + z Phi(z)`,
  `z = (f* - mu) / s`. Far from the incumbent `EI` underflows to zero and
  gives an optimizer nothing to climb, so the loop maximizes `log EI`, which
  `log_expected_improvement` evaluates without cancellation
  (EQ-DES-BO-002).
- **Confidence bounds.** `mu - sqrt(beta) s` for minimization and
  `mu + sqrt(beta) s` for maximization; `gp_ucb_beta` gives the schedule
  `2 log(|D| t^2 pi^2 / (6 delta))` for a finite set `D`.
- **Constraints.** `constrained_expected_improvement` multiplies `EI` by the
  probability that each constraint `c_k(x) <= 0`, modelled by its own GP, is
  satisfied.
- **Knowledge gradient.** For independent normal beliefs over a finite set of
  alternatives, `knowledge_gradient` returns the expected increase of the
  best posterior mean from one more measurement of each alternative.
- **Thompson sampling.** `thompson_sample` draws the GP posterior jointly on
  a candidate set and returns the optimizer of the draw.

Every function takes `maximize`; the default is minimization.

```python
import math

from uncertis.measurement.design import (
    bayesian_optimization,
    expected_improvement,
    log_expected_improvement,
)

expected_improvement(0.0, 1.0, 0.0)            # 0.39894
expected_improvement(40.0, 1.0, 0.0)           # 0.0
log_expected_improvement(40.0, 1.0, 0.0)       # -808.2986


def objective(x):
    return (6 * x[0] - 2) ** 2 * math.sin(12 * x[0] - 4)


result = bayesian_optimization(objective, [(0.0, 1.0)], budget=15, seed=1)
result.best_point[0]       # 0.7573
result.best_value          # -6.02074
result.initial_size        # 4
result.surrogate_fits      # 11

constrained = bayesian_optimization(
    objective, [(0.0, 1.0)], budget=18, seed=1, constraints=[lambda x: x[0] - 0.6]
)
constrained.best_point[0]  # 0.143
constrained.best_value     # -0.9863
```

The global minimum of this function is `-6.020740` at `x = 0.757249`; with
`x <= 0.6` the minimum is `-0.986325` at `x = 0.142590`. Over seeds 0 to 4
the largest gap after 15 evaluations is `1.2e-6`, against a mean gap of
`0.82` for uniform random search with the same budget. The result reports
the best evaluated point and the evaluation counts; it is not a proof that
the global optimum was reached.

The constrained run is shown to fewer digits on purpose. Its last two
evaluations, `0.14264` and `0.14254`, lie on either side of the minimiser,
`5e-5` away, and their values agree to `3e-10`. Which of the two is reported
as the best point is decided by the rounding of the surrogate fits and
differs between platforms; the digits shown are the ones the budget
resolves.

Sources: [REF-JONES-SCHONLAU-WELCH-1998] (expected improvement),
[REF-AMENT-ETAL-2023] (its logarithm), [REF-SRINIVAS-ETAL-2010] (GP-UCB),
[REF-GARDNER-ETAL-2014] (constraints), [REF-FRAZIER-POWELL-DAYANIK-2008]
(knowledge gradient).

## 10. Factorial, screening and response-surface designs (EQ-MEAS-DOE-001 to EQ-MEAS-DOE-005)

The designs above are optimal for a stated model. A laboratory study usually
starts with a classical design whose structure is known in advance:

- **Two-level factorials.** `full_factorial(k)` gives the `2^k` runs in
  standard order, first factor changing fastest, at coded levels `-1` and
  `+1`. `Factor` maps codes to physical settings and `randomize_rows` gives
  a seeded execution order.
- **Fractions and aliases.** `fractional_factorial(k - p, generators)` builds
  a `2^(k-p)` fraction by GF(2) word algebra (EQ-MEAS-DOE-001): the defining
  words, the resolution, the word-length pattern `(A_3, A_4, ...)` and the
  alias sets. Aliased effects are one contrast; `two_level_effects` refuses
  to estimate two of them separately.
- **Coefficients versus effects.** For orthogonal `+-1` columns the
  regression coefficient is `x^T y / n` and the high-minus-low effect is
  twice that (EQ-MEAS-DOE-002). Published tables are not consistent about
  which of the two they list.
- **Screening.** `plackett_burman_12` (12 runs, 11 factors, checked by
  `X^T X = 12 I`) and `definitive_screening(m)` for `m` in 6, 14, 18, 30, ...
  factors, built from Paley conference matrices (EQ-MEAS-DOE-004); other
  orders are refused. `lenth_test` screens the contrasts of an unreplicated
  factorial (EQ-MEAS-DOE-005).
- **Response surfaces.** `central_composite(k, alpha)` with rotatable,
  face-centred or explicit axial distance (EQ-MEAS-DOE-003) and
  `box_behnken(k)` for three to five factors.
- **Estimability.** `check_estimability` names the model columns that are
  linear combinations of earlier ones, for example a treatment confounded
  with the day it was run.

```python
from uncertis.measurement.design import (
    check_estimability,
    definitive_screening,
    fractional_factorial,
    full_factorial,
    lenth_test,
    two_level_effects,
)

half = fractional_factorial(3, {"D": "ABC"})
half.defining_words                 # ('+ABCD',)
half.resolution                     # 4
half.word_length_pattern            # (0, 1)
half.aliases("AB")                  # ('+CD',)

response = [1.7, 4.57, 0.55, 3.39, 1.51, 4.59, 0.67, 4.29]
fit = two_level_effects(full_factorial(3), response, "ABC")
fit.coefficients["A"]               # 1.55125
fit.effects["A"]                    # 3.1025
fit.order_added[:2]                 # ('A', 'B')
fit.residual_sd_sequence[0]         # 1.74106
fit.residual_sd_sequence[-1]        # 0.180312

screen = lenth_test([fit.effects[t] for t in fit.terms if t != "I"])
screen.pse                          # 0.345
screen.active                       # ()
len(definitive_screening(6))        # 13

check_estimability(
    {"I": [1, 1, 1, 1], "T": [-1, -1, 1, 1], "day": [-1, -1, 1, 1]}
).dependent                         # ('day',)
```

The response is the eddy-current example of the NIST/SEMATECH handbook,
whose table titled "Effect Estimate" lists the coefficients. With only seven
contrasts the simultaneous Lenth margin is wide and no effect is declared
active, although `A` dominates the residual standard deviation sequence: a
screening rule is a starting point for judgement, not a verdict.

Sources: [REF-BOX-HUNTER-1961] (fractions), [REF-FRIES-HUNTER-1980]
(word-length pattern), [REF-NIST-SEMATECH-DOE] (example),
[REF-PLACKETT-BURMAN-1946], [REF-XIAO-LIN-BAI-2012] and
[REF-JONES-NACHTSHEIM-2011] (screening), [REF-BOX-WILSON-1951] and
[REF-BOX-BEHNKEN-1960] (response surfaces), [REF-LENTH-1989].

## 11. Split plots, mixtures, minimum aberration and randomization tests (EQ-MEAS-DOE-006 to EQ-MEAS-DOE-010)

When a factor is hard to change, its settings go on whole plots and the easy
factors vary inside each whole plot. Randomization is then restricted: whole
plots in random order, runs in random order within a whole plot. Two errors
follow. Whole-plot effects are compared with the whole-plot error
`sigma^2 + m sigma_w^2`, every other effect with `sigma^2`, so a single pooled
error understates the standard error of a whole-plot effect and overstates the
others. `analyze_split_plot` returns both standard errors and the stratum
degrees of freedom; `split_plot_reml` fits the same model with a random
whole-plot intercept and gives the same variance components in a balanced
plan. A plan with one replicate has no whole-plot error and is refused.

Among fractions of one size, the minimum-aberration fraction minimizes the
number `A_3` of three-letter defining words, then `A_4`, and so on; the best
`2^(7-2)` has `I = ABCF = ABDEG = CDEFG`. A foldover keeps a defining word only
if an even number of its letters were reversed. Mixture experiments live on
the simplex, so the Scheffe polynomials have no intercept. A randomization
test permutes the effect column the way the assignment was randomized (all
runs, within blocks, or across whole plots) and is exact for small designs.

```python
from uncertis.measurement.design import (
    analyze_split_plot,
    fit_scheffe,
    foldover_design,
    fractional_factorial,
    full_factorial,
    minimum_aberration,
    randomization_test,
    randomized_split_plot,
    simplex_centroid,
)

best = minimum_aberration(7, 2)
best.design.generators["G"] == "ABDE"  # True
best.aberration  # (0, 0, 0, 1, 2, 0, 0)
best.design.resolution  # 4
saturated = fractional_factorial(3, {"D": "AB", "E": "AC", "F": "BC", "G": "ABC"})
folded = foldover_design(saturated)
folded.resolution  # 4
len(folded.rows)  # 16

plan = randomized_split_plot(1, 1, 2, seed=21)
s = (1.0, 1.0, -1.0, -1.0)
y = [
    10 + 1.5 * a - 0.75 * b + 0.25 * a * b + 3 * s[w] + s[w] * b
    for (a, b), w in zip(plan.rows, plan.whole_plot, strict=True)
]
fit = analyze_split_plot(plan, y)
fit.effect("A").standard_error  # 4.24264
fit.effect("B").standard_error  # 1.41421
fit.effect("A").naive_standard_error  # 3.16228
fit.variance_whole  # 16

rows = full_factorial(3)
indicator = [1.0 if r[0] > 0 else 0.0 for r in rows]
test = randomization_test(rows, indicator, "A")
test.p_value  # 0.0285714
test.n_arrangements  # 70

centroid = simplex_centroid(3)
yy = [2.0, -1.0, 0.5, 3.0, 1.0, -2.0, 4.0]
mix = fit_scheffe(centroid, yy, "special_cubic")
mix.coefficients[-1]  # 88.5
```

Kenward-Roger degrees of freedom are not computed: the stratum degrees of
freedom are exact for balanced plans only. The tie count of
`minimum_aberration` counts labelled generator sets, not non-isomorphic
designs.

Sources: [REF-JONES-NACHTSHEIM-2009] (split plots),
[REF-PATTERSON-THOMPSON-1971] (REML), [REF-FRIES-HUNTER-1980] (minimum
aberration), [REF-SCHEFFE-1958] and [REF-CORNELL-2002] (mixtures),
[REF-PHIPSON-SMYTH-2010] (sampled permutation p-values).

## 12. Planning before the data (EQ-MEAS-PLAN-001 to EQ-MEAS-PLAN-011)

A plan states what the study must detect or how precisely it must measure,
then sizes it. `uncertis.measurement.design.power.sample_size` keeps every approximation next to
an exact check:

- **ANOVA power.** `anova_power` evaluates the noncentral F distribution
  exactly (EQ-MEAS-PLAN-001). Three groups of ten with means one standard
  deviation apart in total have power below one half.
- **Precision floors.** With a bias shared by every reading,
  `u^2 = sigma^2 / n + u_b^2`; `shared_bias_sample_size` returns the
  smallest `n` or reports that no `n` is enough (EQ-MEAS-PLAN-002).
- **Clusters.** `design_effect(m, rho) = 1 + (m - 1) rho` for equal,
  equicorrelated clusters only (EQ-MEAS-PLAN-003).
- **Equivalence.** `tost_power` is the joint probability that both
  one-sided tests reject (EQ-MEAS-PLAN-004).
- **Repeated looks.** Testing at 1.96 at each of five looks rejects a true
  null 14 % of the time. `group_sequential_boundaries` solves the Pocock and
  O'Brien-Fleming boundaries by recursive integration of the crossing
  probability (EQ-MEAS-PLAN-005).
- **Sample sizes.** `shift_sample_size` and `proportion_sample_size` give
  the handbook formulas with the exact noncentral-t or binomial power at
  the chosen size (EQ-MEAS-PLAN-006).

```python
from uncertis.measurement.design import (
    anova_power,
    group_sequential_boundaries,
    proportion_sample_size,
    sequential_crossing_probability,
    shared_bias_sample_size,
    shift_sample_size,
)

anova_power([0.0, 0.5, 1.0], 10, 1.0).power          # 0.457992
shared_bias_sample_size(1.0, 0.2, 0.25).n             # 45
shared_bias_sample_size(1.0, 0.2, 0.20).feasible      # False

looks = [0.2, 0.4, 0.6, 0.8, 1.0]
sequential_crossing_probability([1.96] * 5, looks)    # 0.1417
group_sequential_boundaries(looks, kind="pocock").constant           # 2.41318
group_sequential_boundaries(looks, kind="obrien-fleming").boundaries[0]  # 4.56174

shift = shift_sample_size(1.0, alpha=0.05, beta=0.1)
shift.t_history                                       # (9, 11, 11)
shift.exact_power                                     # 0.9245
defects = proportion_sample_size(0.1, 0.2)
defects.n                                             # 102
defects.exact_power                                   # 0.8901
```

The normal approximation for the proportion asks for 102 units, but the
exact binomial power at 102 is 0.890, below the 0.90 target; exact power is
not monotone in `n`, and the smallest size reaching 0.90 is 109. A plan
reports the exact power at the size it proposes.

Power is computed for planning only. Power evaluated at an observed effect
is a function of the p-value and adds nothing to it
([REF-HOENIG-HEISEY-2001]); report a confidence interval instead.

Sources: [REF-NIST-SEMATECH-SAMPLE-SIZE], [REF-SCHUIRMANN-1987],
[REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979],
[REF-OHAGAN-STEVENS-CAMPBELL-2005].

### 12.1 Alpha spending, simulated power and cost (EQ-MEAS-PLAN-008 to EQ-MEAS-PLAN-011)

Fixed look times are a luxury. An alpha-spending function `a(t)` says how much
of the overall error may be used by information fraction `t`;
`alpha_spending_boundaries` turns it into boundaries for any look times by
solving, look by look, for the boundary whose first-crossing probability equals
the increment `a(t_k) - a(t_(k-1))`. The O'Brien-Fleming-type and Pocock-type
functions give boundaries close to, but not equal to, the classical constants
of `group_sequential_boundaries`; the result carries the recomputed cumulative
alpha so the spending can be checked at every look.

For clustered data the balanced two-arm design has an exact power
(`cluster_treatment_power`) and so does the random-intercept F test
(`variance_component_power`). The simulations generate unit-level data and
report the estimate with its binomial Monte Carlo standard error, a Wilson
interval and the analyses that failed. With a cost per setup and a cost per
run, the cheapest number of runs per setup has the closed form
`m* = sqrt(c_s sigma_w^2 / (c_r sigma_b^2))`; the integer design is found by
search, and a shared bias sets a floor that no cost can cross.
`build_planning_report` collects assumptions, results, Monte Carlo error and
the stop reason into JSON or Markdown.

```python
from uncertis.measurement.design import (
    PlanningAssumption,
    alpha_spending_boundaries,
    build_planning_report,
    cluster_treatment_power,
    cost_precision_frontier,
    optimal_cost_allocation,
    result_from_simulation,
    simulate_cluster_treatment_power,
)

spent = alpha_spending_boundaries([0.2, 0.4, 0.6, 0.8, 1.0], panels=6)
spent.boundaries[0]  # 4.38261
spent.boundaries[-1]  # 2.0635
spent.achieved_alpha  # 0.05
cluster_treatment_power(10, 5, 1.0, 1.0, 1.5)  # 0.825142
sim = simulate_cluster_treatment_power(
    10, 5, 1.0, 1.0, 1.5, replications=4000, seed=1
)
sim.power  # 0.81925
sim.mcse  # 0.00608439
plan = optimal_cost_allocation(1.0, 2.0, 10.0, 1.0, 0.3)
plan.continuous_replicates  # 6.32456
plan.best.replicates  # 5
plan.best.units  # 20
plan.best.cost  # 300
floor = cost_precision_frontier(1.0, 2.0, 10.0, 1.0, [0.2, 0.4], shared_bias_sd=0.2)
floor[0].feasible  # False
floor[1].design.cost  # 224
report = build_planning_report(
    "Cluster design",
    "detect 1.5 units",
    [PlanningAssumption("sigma_between", 1.0, "units", "pilot")],
    [result_from_simulation(sim)],
    stop_reason="target reached",
)
len(report.results)  # 1
```

The simulated power lies within one Monte Carlo standard error of the exact
value 0.825142. Sources: [REF-LAN-DEMETS-1983].

## 13. Blocks, Latin squares and protocol records (EQ-MEAS-DOE-011 to EQ-MEAS-DOE-014)

A restricted randomization is only auditable if it is recorded. A randomized
complete block plan puts every treatment in every block and shuffles the order
inside each block with a seeded generator; a Latin square blocks in two
directions at once, and its plan here starts from the cyclic square and permutes
rows, columns and symbols with seeded shuffles. Both return a
`RandomizationRecord` holding the method, the seed, the generated order and a
SHA-256 digest of its canonical JSON. `audit_randomization` recomputes the
digest and regenerates the order from the seed, so an edited or re-hashed order
is detected; a matching digest shows that the record was not edited, not that
the runs were made in that order. `ExperimentProtocol` states the factors,
levels, blocking, randomization restriction, response and declared analysis
before the data exist; its fingerprint changes with any amendment, and an
amended version must give its reason. The formulas are recorded as
[EQ-MEAS-DOE-011] to [EQ-MEAS-DOE-014].

The Latin square analysis splits the total sum of squares into rows, columns,
treatments and error on `(n - 1)(n - 2)` degrees of freedom, so it needs
`n >= 3` and assumes no interactions. Permuting the cyclic square reaches only
the squares isotopic to it; it is a valid randomization of that design, not a
uniform draw from all Latin squares.

```python
from uncertis.measurement.design import (
    ExperimentProtocol,
    ProtocolFactor,
    analyze_latin_square,
    audit_randomization,
    randomized_complete_block,
    randomized_latin_square,
)

square = [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]]
response = [[8, 10, 12], [9, 13, 7], [14, 6, 11]]
anova = analyze_latin_square(square, response)
anova.ss_treatments  # 54.0
anova.ss_error  # 4.66667
anova.f_treatments  # 11.5714
anova.p_value  # 0.0795455

plan = randomized_latin_square(4, 7)
plan.square[0]  # ('T2', 'T4', 'T3', 'T1')
plan.record.digest[:16]  # 99fec62a354aa622
audit_randomization(plan.record)  # True

blocks = randomized_complete_block(["A", "B", "C"], ["day1", "day2"], 3)
[(r.block, r.treatment) for r in blocks.runs][
    :3
]  # [('day1', 'B'), ('day1', 'C'), ('day1', 'A')]

protocol = ExperimentProtocol(
    "heater trial",
    (
        ProtocolFactor("heater", ("A", "B", "C")),
        ProtocolFactor("day", ("day1", "day2"), role="block"),
    ),
    "voltage / mV",
    "two-way ANOVA with day as block",
    blocking=("day",),
    randomization_restriction="within blocks",
    randomization=blocks.record,
)
len(protocol.fingerprint())  # 64
```

## 14. Incomplete blocks, Graeco-Latin squares, bounded mixtures and run sheets (EQ-MEAS-DOE-015 to EQ-MEAS-DOE-022)

When a block cannot hold every treatment, a balanced incomplete block design
(BIBD) puts `k < v` treatments in each of `b` blocks so that every treatment
appears `r` times and every pair `lambda` times; then `b k = v r` and
`r (k - 1) = lambda (v - 1)`. `check_bibd` tests these conditions by
enumeration and names the ones that fail. The exact constructions are all
`k`-subsets (`all_subsets_bibd`), a cyclic base block developed modulo `v`
(`cyclic_bibd`, `difference_set_bibd` for eight listed difference sets) and
the affine plane of prime order (`affine_plane_bibd`). The analysis is
intrablock: each treatment total is adjusted for the totals of the blocks it
sat in, so differences are estimated within blocks, with variance
`2 k sigma^2 / (lambda v)`; the efficiency factor `lambda v / (r k)` is the
price of the incomplete blocks relative to complete blocks of the same
replication. `randomized_bibd` permutes the blocks, relabels the treatments
and shuffles the order inside each block from a seeded stream, and records
the result like the other plans.

A Graeco-Latin square superimposes two orthogonal Latin squares and blocks
two nuisance factors while carrying two treatment factors.
`orthogonal_latin_squares` builds them for odd prime orders and for order 4
(over a field of four elements); orders 2 and 6 have no such pair and raise
an error saying so, and other orders raise because no construction is
provided. Mixtures with lower and upper bounds `L_i <= x_i <= U_i` are checked
for feasibility (`sum L <= 1 <= sum U`), and `constrained_mixture_design`
returns the extreme vertices, their average and the centroids of the facets,
computed in exact rational arithmetic. A run sheet exports the randomized
plan of an `ExperimentProtocol` as CSV or Markdown with the protocol
fingerprint on every row, after auditing the record. The formulas are recorded as
[EQ-MEAS-DOE-015] to [EQ-MEAS-DOE-022].

The responses below are illustrative numbers, not data from a source.

```python
from uncertis.measurement.design import (
    ExperimentProtocol,
    ProtocolFactor,
    all_subsets_bibd,
    analyze_bibd,
    check_bibd,
    constrained_mixture_design,
    difference_set_bibd,
    orthogonal_latin_squares,
    randomized_bibd,
    run_sheet_csv,
)

fano = difference_set_bibd(7, 3, 1)
fano.blocks[0]  # (0, 1, 3)
fano.efficiency  # 0.777778
check_bibd(fano.blocks).is_bibd  # True
check_bibd([[0, 1], [1, 2], [2, 3], [3, 0]]).is_bibd  # False
design = all_subsets_bibd(4, 3)
blocks = [["A", "B", "C"], ["A", "B", "D"], ["A", "C", "D"], ["B", "C", "D"]]
y = [[73, 74, 71], [75, 67, 72], [73, 75, 68], [75, 72, 75]]
fit = analyze_bibd(blocks, y)
fit.efficiency  # 0.888889
fit.treatment_effects  # (1.875, -0.75, -0.25, -0.875)
fit.adjusted_means  # (74.375, 71.75, 72.25, 71.625)
fit.unadjusted_means  # (73.6667, 72.0, 72.6667, 71.6667)
fit.ss_treatments  # 13.0833
fit.f_treatments  # 0.387654
fit.p_value  # 0.767314
fit.se_difference  # 2.90474
latin, greek = orthogonal_latin_squares(4)
latin[1]  # (2, 3, 0, 1)
greek[1]  # (3, 2, 1, 0)
mix = constrained_mixture_design([0, 0, 0], [0.6, 0.6, 0.6])
len(mix.vertices)  # 6
mix.vertices[0]  # (0.0, 0.4, 0.6)
mix.overall_centroid  # (0.333333, 0.333333, 0.333333)
mix.facet_centroids[0].centroid  # (0.0, 0.5, 0.5)
plan = randomized_bibd(design, 2026, treatments=list("ABCD"))
protocol = ExperimentProtocol(
    "Catalyst study",
    (
        ProtocolFactor("treatment", tuple("ABCD")),
        ProtocolFactor("block", plan.block_labels, role="block"),
    ),
    "yield (g)",
    "intrablock analysis of variance",
    blocking=("block",),
    randomization_restriction="within blocks",
    randomization=plan.record,
)
sheet = run_sheet_csv(protocol).splitlines()
len(sheet)  # 13
sheet[0]  # 'protocol_fingerprint,run,block,treatment,actual_setting,response,notes'
sheet[1].split(",")[0] == protocol.fingerprint()  # True
```

Every treatment sits in three of the four blocks, so the raw treatment means
(73.6667, 72.0, 72.6667, 71.6667) mix treatment and block effects; the adjusted
means (74.375, 71.75, 72.25, 71.625) remove the block effects. With only 5 error degrees
of freedom the F test (0.387654, p = 0.767314 on 3 and 5 degrees of freedom)
has little power.

## 15. Limitations

- Classical designs assume homoscedastic, uncorrelated errors and a finite
  candidate grid; continuous refinement of support points is not provided.
- Only the D-criterion and, for measurement-aware problems, a linear goal
  (`goal_oriented_exchange_design`) are optimized; A, E and I are evaluated
  only.
- Bayesian design needs known Gaussian noise scales. Unknown scales and
  Student-t noise are rejected.
- The Laplace EIG assumes an approximately Gaussian posterior centred near the
  data-generating parameter. Nested MC bias can dominate when the EIG is
  large.
- Greedy selection is myopic and does not optimize batches jointly.
- Confidence sequences and the e-process cover a normal mean with known
  variance only (no bounded-mean or betting constructions), futility
  boundaries cannot change the look times after the first look, and
  simulated power for unbalanced or non-Gaussian mixed models is not
  provided.
- Split-plot analysis is exact for balanced plans only (no Kenward-Roger),
  Scheffe fits and pseudo-components take lower bounds only (bounded
  mixtures give vertices and centroids), minimum aberration covers
  regular two-level fractions, definitive screening designs exist only
  for Paley orders, Latin squares are drawn among those isotopic to the
  cyclic square, incomplete blocks come from three exact families, and
  Graeco-Latin squares exist here for prime orders and order 4 only.
- Bayesian optimization refits a GP at every iteration, so it suits budgets
  of tens of evaluations in a few dimensions. One point is proposed at a
  time (no batches), the objective is assumed deterministic or mildly noisy,
  and the GP-UCB schedule is a heuristic outside its finite-set, known-kernel
  setting. The knowledge gradient covers independent beliefs only.

## Common pitfalls

- **Per-run information.** `information_matrix` uses weights that sum to
  one, so `n` runs carry `n M`. `polynomial_basis(2)` has the three terms
  `(1, x, x^2)`.
- **Singular is not an error.** A design with fewer support points than
  parameters gives `D = -inf` and `A = inf` instead of raising.
- **Check `converged`.** `d_optimal_design` returns, rather than raises, when
  `max_iterations` (default 10000) is reached. Fedorov-Wynn on the quadratic
  grid of Section 4 with the default `tolerance=1e-6` stops unconverged
  after 10000 iterations; the multiplicative algorithm converges.
- **Nested Monte Carlo defaults differ.** `nested_monte_carlo_information_gain`
  uses fresh inner samples (`reuse_samples=False`, biased upward);
  `expected_information_gain(method="nested")` reuses the outer draws
  (`reuse_samples=True`, biased downward, at most `log outer`).
  `expected_information_gain` itself defaults to `method="laplace"`.
- **Local means local.** A `LocalLinearization` design is optimal at its
  nominal parameter value only.
- **Aliases are one contrast.** In the half fraction with `D = ABC` the
  column of `AB` equals that of `CD`; a fitted `AB` coefficient is the sum
  of both effects. Read `alias_sets` before naming a cause, and check
  `check_estimability` when a nuisance factor such as the day changes with
  a treatment.
- **Planned versus observed power.** The planning functions take assumed
  effects. Feeding them the observed effect gives "observed power", which
  only restates the p-value.
- **Direction of optimization.** `bayesian_optimization` and the acquisition
  functions minimize unless `maximize=True`; `knowledge_gradient` alone
  defaults to `maximize=True`. `expected_improvement` returns exactly `0.0`
  far from the incumbent; rank candidates with `log_expected_improvement`.

```python
import inspect
import math

from uncertis.measurement.design import (
    design_criterion,
    expected_information_gain,
    nested_monte_carlo_information_gain,
)

two_points = ApproximateDesign.uniform((0.0, 1.0))
design_criterion(two_points, polynomial_basis(2), "D") == -math.inf  # True
design_criterion(two_points, polynomial_basis(2), "A") == math.inf   # True
nested = inspect.signature(nested_monte_carlo_information_gain).parameters
nested["reuse_samples"].default        # False
dispatch = inspect.signature(expected_information_gain).parameters
dispatch["reuse_samples"].default      # True
dispatch["method"].default             # 'laplace'
```
- **Pooled error in a split plot.** Analysing a split-plot experiment as a
  completely randomized factorial gives the whole-plot factors a standard
  error that is too small (3.16228 instead of 4.24264 in section 11) and the
  sub-plot factors one that is too large; use `analyze_split_plot` or
  `split_plot_reml`, with at least two replicates of the whole-plot factorial.
- **Aberration is compared from the left.** A design with `A_4 = 0` but
  `A_3 = 2` loses to one with `A_3 = 0` and `A_4 = 1`. A randomization test is
  valid for the sharp null of no effect on any unit, and its sampled p-value is
  `(1 + k) / (B + 1)`.
- **Spending functions are not the classical boundaries.** Lan-DeMets
  O'Brien-Fleming-type boundaries at five equal looks are 4.38261 ... 2.0635,
  not 4.56174 ... 2.04007; spend the classical cumulative crossing
  probabilities through a custom callable to recover the classics.
- **Simulated power is an estimate.** Report it with its binomial standard
  error; failed analyses count as non-rejections in the unconditional rate, so
  read `failures` and `conditional_power` with it. A precision target at or
  below the shared-bias standard deviation is infeasible for every design.
- A Latin-square plan from `randomized_latin_square` is a randomization of the
  cyclic design only (isotopic squares), and its analysis assumes no
  row-by-treatment or column-by-treatment interaction; an order-2 square has no
  error degrees of freedom.
- A matching `RandomizationRecord` digest proves the record was not edited,
  not that the experiment followed it; seed and record must be fixed before any
  outcome is seen, and a plan is never re-randomized afterwards.
- **Raw means in an incomplete block design.** Each treatment meets a
  different set of blocks, so unadjusted treatment means carry block effects;
  report `adjusted_means` and the standard error of a difference
  (`se_difference`) of `analyze_bibd`. A response that depends on the block
  only has zero adjusted effects but unequal raw means.
- **A run sheet is not a record of what happened.** `run_sheet_csv` and
  `run_sheet_markdown` export the intended order and the protocol
  fingerprint; fill `actual_setting` when the run differs from the plan and
  amend the protocol (new version with a reason) instead of editing the plan.
  `audit_randomization` reproduces these records like those of the other
  plans.
