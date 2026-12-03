# Engineering Infrastructure: Fixtures, Derivatives and Structured Models

This guide covers the engineering layer under the statistical methods. It
explains how to check a result against numbers the library did not produce,
how to get derivatives without forming full Jacobians, how to differentiate
through a solve or an event, and how to work with a structured Gaussian source
model without building dense matrices. Every API it introduces is
experimental. The progress of the work is recorded in the
[engineering-infrastructure ledger](../research/engineering-infrastructure-progress.md).

Three limits apply throughout:

- A check against an independent oracle covers only the fixtures that were
  written. A passing fixture does not cover a neighbouring case.
- The derivative tools are exact for the computation that was performed (the
  discrete solve, the fixed-step integrator, the computed event time). That
  may differ from the derivative of the exact mathematical model by the
  discretization error.
- A refusal (singular system, unconverged primal point, grazing event, tiny
  variance) is an answer. The tools do not fall back to an approximation.

## 1. Independent acceptance fixtures

Some targets are best checked against numbers the library did not produce.
The acceptance fixtures are computed in `tests/engineering_oracles.py` from
definitions alone, using exact fractions, closed forms and enumeration. A
separate test module compares the existing APIs with them, and the
[fixture catalogue](../research/engineering-acceptance-fixtures.md) lists the
status of each fixture.

The example repeats three of those checks:

- four readings that share one campaign offset (AF-02);
- the best split of a budget of 4 between readings and calibration (AF-10);
- the probability that a centred isotropic Gaussian falls in a disc (AF-11).

The library values and the independent targets agree to rounding. The targets
are 1/17, ln 17, 17/4, 0.5 ln(35/11) and -expm1(-0.005). A model that drops
the shared offset gives 5/4 instead of 17/4 for the variance of the mean.

```python
from probstat import aerospace, design, uq

graph = uq.SourceGraph(
    [
        uq.MeasurementSource("offset", 2.0, scope=uq.SourceScope.CAMPAIGN),
        uq.MeasurementSource("noise", 1.0, scope=uq.SourceScope.OBSERVATION),
    ],
    [uq.SourceObservation(f"o{i}", {"offset": 1.0, "noise": 1.0}) for i in range(4)],
)
structured = uq.source_graph_covariance(graph)
graph.covariance()[0][:2]  # (5.0, 4.0)
structured.solve((1.0, 1.0, 1.0, 1.0))[0]  # 0.0588235
structured.log_det()  # 2.83321
graph.combination_variance([0.25] * 4)  # 4.25
structured.subset_by_ids(["o3", "o0"]).to_dense()[0]  # (5.0, 4.0)
search = design.search_calibration_allocation(
    4.0, 1.0, 1.0, prior_variance=1.0, offset_variance=0.25,
    noise_variance=1.0, calibration_variance=0.25,
)
search.best.information_gain  # 0.578726
aerospace.chan_series_probability(0.0, 10.0, 1.0).probability  # 0.00498752
```

## 2. Derivative products and kinks

A Jacobian-vector product `J v` does not need the Jacobian.
`jacobian_vector_product` calls the function once on dual numbers that carry a
single tangent, so the cost is one evaluation whatever the number of inputs.
`value_and_vjp` and `value_and_hvp` return the transpose product and the
Hessian-vector product of the existing reverse-mode drivers. Each result also
holds the function value and the work done (`function_evaluations`,
`backward_sweeps`).

At a kink such as `abs` at 0 the default derivative is the convention 0.
Inside `strict_kinks()` the same call raises `NonDifferentiableError`, in
forward and reverse mode. The policy is a context variable, so:

- it holds in the context that entered the block and in `asyncio` tasks
  created inside it;
- it does not hold in threads started inside the block;
- a generator that yields inside the block keeps it on in the caller.

```python
from probstat.numerics import (
    admath,
    jacobian_vector_product,
    reverse_gradient,
    value_and_hvp,
    value_and_vjp,
)


def F(p):
    return (p[0] * p[0] + 3.0 * p[0] * p[1], admath.exp(p[1]) + p[0])


def f(p):
    return p[0] * p[0] + 3.0 * p[0] * p[1] + 2.0 * p[1] * p[1]


def kink(p):
    return abs(p[0]) + p[1] * p[1]


jacobian_vector_product(F, (2.0, 0.0), (1.0, -2.0)).product  # (-8.0, -1.0)
value_and_vjp(F, (2.0, 0.0), (3.0, 4.0)).product  # (16.0, 22.0)
value_and_hvp(f, (2.0, 0.0), (1.0, -2.0)).product  # (-4.0, -5.0)
value_and_hvp(f, (2.0, 0.0), (1.0, -2.0)).value  # 4.0
reverse_gradient(kink, (0.0, 3.0))  # (0.0, 6.0)
```

Under `strict_kinks()` the last call raises `NonDifferentiableError` because
`abs` has a kink at 0.

## 3. Derivatives of an implicit solve

When a model output `u` is defined by a solve, either `A(theta) u = b(theta)`
or a root of `F(u, theta) = 0`, its derivative does not need the solver's
iterations.

- `numerics.linear_implicit_tangent` and `numerics.residual_implicit_tangent`
  return `u` and the derivative along one parameter direction
  (`A du = db - dA u`, or `F_u du = -F_theta d`).
- For a scalar goal `q(u, theta)`, `numerics.linear_implicit_adjoint` and
  `numerics.residual_implicit_adjoint` solve one system with the transposed
  matrix (`A' lambda = q_u`) and return the whole gradient
  (`q_theta + lambda' (b_theta - A_theta u)`, or `q_theta - F_theta' lambda`).
  The transpose is taken explicitly, so a nonsymmetric `A` is handled
  correctly.

Every result carries a certificate: scaled primal, tangent or adjoint
residuals, the tolerance, and the number of solves. Failures raise an error;
there is no fallback.

- A singular system raises `SingularSystemError`.
- An unconverged primal point of the residual form raises
  `PrimalNotConvergedError`.
- A wrong shape, a non-finite number, an unusable goal value or goal gradient,
  or a callable `A` or `b` given without its derivative argument raises
  `ImplicitDerivativeError`.

For the residual form, `allow_uncertified=True` returns a result flagged
`certified == False` instead of raising. The module does not estimate a
condition number and refactorizes for each solve, so it is meant for small
dense systems.

```python
from probstat.numerics import (
    linear_implicit_adjoint,
    residual_implicit_adjoint,
    residual_implicit_tangent,
)


def residual(u, th):
    return (th[0] * u[0] - 4.0,)


def goal(u, th):
    return 0.5 * u[0] * u[0]


t = residual_implicit_tangent(residual, (2.0,), (1.0,), u=(2.0,))
t.tangent[0]  # -1
a = residual_implicit_adjoint(residual, (2.0,), goal, u=(2.0,))
a.goal  # 2
a.adjoint[0]  # 1
a.gradient[0]  # -2
a.certificate.solves  # 2
a.certificate.certified  # True
flag = residual_implicit_adjoint(
    residual, (2.0,), goal, u=(2.1,), allow_uncertified=True
)
flag.certificate.certified  # False
flag.certificate.primal_residual  # 0.047619
flag.gradient[0]  # -2.205
r = linear_implicit_adjoint(
    ((2.0, 1.0), (0.0, 3.0)),
    (1.0, 3.0),
    (0.0,),
    lambda u, th: u[0],
    goal_gradient=lambda u, th: ((1.0, 0.0), (0.0,)),
)
r.u  # (0.0, 1.0)
r.adjoint[0]  # 0.5
r.adjoint[1]  # -0.166667
```

## 4. Derivatives of a fixed-step ODE flow and of an event time

`numerics.rk4_state_sensitivity` integrates `x' = f(t, x, theta)` with the
same fixed-step RK4 as `integrate_fixed_step` and carries `S = dx/dtheta`
along. The update of `S` is the exact derivative of the actual step map,
stage by stage. It is therefore the derivative of the discrete map, not of the
exact flow; the two differ by the global error `O(h^4)`. The derivatives of
`f` come either from dual numbers or from user `jacobian_y` and
`jacobian_theta`. For dual numbers the right-hand side must use arithmetic
operators and `admath`.

`numerics.rk4_event_sensitivity` stops when an event function
`g(t, x, theta)` goes from positive to non-positive. It locates the crossing
on the cubic Hermite interpolant of the state, as `integrate_to_event` does,
and interpolates `S` on the same step. It returns
`dt*/dtheta = -(g_x S + g_theta)/(g_t + g_x v)` and the derivative of the
event state, `S + v dt*/dtheta`. The choice of `v` gives two modes:

- `event_derivative="locator"` (default): `v` is the time slope of the Hermite
  interpolant. The result is the exact derivative of the computed `t*`, and it
  differs from the derivative of the exact flow by `O(h^3)`.
- `event_derivative="flow"`: `v` is `f` at the event. This is `O(h^4)`
  accurate against the exact flow, but it is not the derivative of the
  computed `t*`. The two modes differ by `O(h^3)`.

Events the method cannot handle are refused:

- `NonTransversalEventError` for a crossing whose rate is not clearly
  negative against its local scale.
- `NonTransversalEventError` for a touch: a step on which `g` comes within a
  small band of zero without crossing, such as `g = (x - 1/2)^2`. The step is
  refused when its interpolated minimum is within `grazing_tolerance` times
  the larger end value of `g` on the step, or times `g(t0)`.
- `UnresolvedEventError` for a step on which the interpolated `g` dips below
  zero and returns. Reduce the step.

A coarse step can miss a touch it does not resolve, for example `g = 1 + x`
on the oscillator at `h = 0.2`. The integration then returns a later root of
`g` if there is one, and otherwise runs to `max_steps`.

```python
import math

from probstat.numerics import rk4_event_sensitivity, rk4_state_sensitivity


def decay(t, x, theta):
    return [-theta[0] * x[0]]


def hit(t, x, th):
    return x[0] - 0.5


fixed = rk4_state_sensitivity(decay, [2.0], [1.0], step=0.05, steps=20)
locator = rk4_event_sensitivity(decay, hit, [2.0], [1.0], step=0.05)
flow = rk4_event_sensitivity(
    decay, hit, [2.0], [1.0], step=0.05, event_derivative="flow"
)

fixed.final_state[0]  # 0.135336
math.exp(-2)  # 0.135335
fixed.final_sensitivity[0][0]  # -0.135335
locator.time  # 0.346574
math.log(2) / 2  # 0.346574
locator.time_sensitivity[0]  # -0.173287
flow.time_sensitivity[0]  # -0.173286
-math.log(2) / 4  # -0.173287
locator.total_state_sensitivity[0][0]  # 0
locator.event_rate  # -0.999995
locator.steps  # 7
locator.rhs_evaluations  # 29
flow.rhs_evaluations  # 30
```

The grazing event `g = (x - 1/2)^2` at the same step raises
`UnresolvedEventError`, because the interpolated minimum is negative by the
interpolation error.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/engineering-event-derivative-orders-dark.png"><img alt="Error of the event-time derivative against the step size on logarithmic axes for the locator and flow modes of the RK4 event sensitivity, with a fitted slope for each" src="../images/guides/engineering-event-derivative-orders.png"></picture>

*The decay example above at 20 step sizes from 0.01 to 0.2: against the exact derivative -ln 2 / 4, the default locator mode has a fitted log-log slope of 3.2 and the flow mode 4.2, the one-order gap stated above. The locator error is not monotone in the step.*

## 5. Zero observed events and a cheap model on every importance draw

Zero failures in `n` independent trials do not show that the failure
probability is zero. `inference.clopper_pearson_bound` gives the exact
one-sided limit: with `x = 0` the 95 percent upper limit is
`1 - 0.05^(1/n)`. A one-sided limit at level `c > 1/2` equals the upper
endpoint of `clopper_pearson_interval` at the two-sided level `2c - 1`, up to
the interval's root-search tolerance (below one half that interval does not
exist). It is not larger than the two-sided 95 percent endpoint, and strictly
smaller when `x < n`. The bound holds for independent identically distributed
Bernoulli draws. It is not valid for importance-sampling weights or for
dependent draws such as the levels of a subset simulation.

Suppose a cheap model `L` can run on every importance draw but the expensive
model `H` only on some. Run `H` on a draw `z` with a known probability `s(z)`
(the indicator `B`) and use the term `w (L + B (H - L) / s)` with `w = p/q`.

- Given `z`, the mean of the term is `w H(z)`, so the estimator's mean is
  `E_p[H]`. Leaving out the factor `1/s` biases it.
- The correction adds the variance `E[w^2 (H - L)^2 (1 - s) / s]`. It saves
  expensive calls but is not automatically more efficient.
- `s` must be positive wherever `H` differs from `L`, and `H` and `L` must be
  deterministic. A zero `s` is refused at any draw that is not a declared
  point, and at a declared point unless `H = L` there.
- `estimate.evaluations` counts cheap and expensive calls with equal weight
  and is not a cost. Use `result.cost(cheap_unit_cost, expensive_unit_cost)`.
- A zero standard error (no rare draw occurred) is degenerate, not certainty.

`defensive_mixture` builds `q = alpha p + (1 - alpha) r`, whose weights are at
most `1/alpha`.

```python
from probstat.inference import clopper_pearson_bound, clopper_pearson_interval
from probstat.monte_carlo import (
    defensive_mixture,
    estimate_two_phase_importance,
    two_phase_contribution,
)

p = lambda z: 0.1 if z == 1.0 else 0.9
q = lambda z: 0.5
draw_q = lambda g: 1.0 if g.random() < 0.5 else 0.0
cheap = lambda z: 0.0
costly = lambda z: z
chosen = lambda z: 0.5 if z == 1.0 else 0.25
result = estimate_two_phase_importance(
    cheap, costly, p, q, draw_q, chosen, sample_size=2000, seed=1
)
mixture = defensive_mixture(
    0.5,
    p,
    lambda g: 1.0 if g.random() < 0.1 else 0.0,
    lambda z: 0.9 if z == 1.0 else 0.1,
    lambda g: 1.0 if g.random() < 0.9 else 0.0,
)

clopper_pearson_bound(0, 1000)  # 0.00299125
clopper_pearson_bound(0, 1000, confidence=0.99)  # 0.00459458
clopper_pearson_interval(0, 1000, confidence=0.90).upper  # 0.00299125
clopper_pearson_interval(0, 1000, confidence=0.95).upper  # 0.00368208
clopper_pearson_bound(1000, 1000, side="lower")  # 0.997009
two_phase_contribution(0.2, 0.0, 1.0, True, 0.5)  # 0.4
two_phase_contribution(0.2, 0.0, 1.0, False, 0.5)  # 0.0
result.estimate.estimate  # 0.0932
result.estimate.standard_error  # 0.00378207
result.cheap_evaluations  # 2000
result.expensive_evaluations  # 745
mixture.weight_bound  # 2.0
mixture.density(0.0)  # 0.5
```

## 6. A linear model with source-graph errors: posterior, MAP and allocation

`uq.LinearSourceModel` is the model `y = H theta + e`. The error `e` has the
structured covariance of a source graph, and the parameters have a Gaussian
prior. The model never forms the dense covariance: each use of `R^-1` is a
Woodbury solve refined once, so the cost grows linearly in the number of
readings. It gives:

- the exact log likelihood, score and Fisher information;
- the posterior and the log evidence;
- the expected information gain of the parameters or of a linear goal;
- the MAP point, by a Newton step or by gradient iterations. The gradient is
  analytic, a central difference or reverse-mode differentiation, and the
  result says which.

Data carry observation identifiers (`SourceData`). The model refuses
shuffled or mismatched identifiers, a reading with no independent error, and
complex or non-finite data.

In the example, two readings share one source of standard uncertainty 1. The
direction `theta_2` has no design column, so it stays at its prior.

The repeat-or-calibrate question is answered by `search_source_allocation`
with `shared_offset_model`. It enumerates integer splits and does not assume
that calibration readings add up.

```python
from probstat.uq import (
    LinearSourceModel,
    MeasurementSource,
    SourceData,
    SourceGraph,
    SourceObservation,
    SourceScope,
    search_source_allocation,
    shared_offset_model,
)

sources = (
    MeasurementSource("shared", 1.0, scope=SourceScope.CAMPAIGN),
    MeasurementSource("noise", 1.0, scope=SourceScope.OBSERVATION),
)
graph = SourceGraph(
    sources,
    [SourceObservation(f"o{i}", {"shared": 1.0, "noise": 1.0}) for i in (1, 2)],
)
model = LinearSourceModel(
    graph, ((1, 0), (1, 0)), prior_mean=(0, 0), prior_covariance=((1, 0), (0, 1))
)
data = SourceData(("o1", "o2"), (1.0, 2.0))


def factory(n, k):
    return shared_offset_model(
        n,
        k,
        prior_variance=1.0,
        offset_uncertainty=0.5,
        noise_uncertainty=1.0,
        calibration_uncertainty=0.5,
    )


model.posterior(data).mean[0]  # 0.6
model.posterior(data).covariance[1][1]  # 1
model.log_likelihood(data, (0, 0))  # -3.38718
model.expected_information_gain((1, 0)).expected_information_gain  # 0.255413
model.expected_information_gain((0, 1)).expected_information_gain  # 0
model.expected_information_gain((1, 1)).posterior_variances[0]  # 1.6
model.map_estimate(data, method="gradient", gradient="reverse_ad").theta[0]  # 0.6
search_source_allocation(4, 1, 1, factory).best.calibrations  # 1
search_source_allocation(4, 1, 1, factory).best.information_gain  # 0.578726
```

## 9. Indexed block streams and a resumable block executor

A study of `N` samples is cut into fixed logical blocks of `B` samples. Block
`i` draws from `RandomStream(derive_seed(root, "block", i))`, so the samples do
not depend on how many workers run or in which order they finish.
`foundations.run_blocks` runs `task(block_index, stream)` serially, on threads
or in a spawn-context process pool. It returns the results in block order and
can reduce them with a fixed pairwise tree (`merge_tree`).

With a `checkpoint` path, each finished block is written to a manifest that is
replaced atomically, and a later call with the same seed, sizes and
`config_digest` runs only the missing blocks. Results must then be plain finite
JSON data. A block that raises stops the run with `BlockExecutionError` naming
the block.

```python
from probstat.foundations import block_ranges, block_seed, merge_tree, run_blocks


def total(index, stream):
    g = stream.generator()
    return sum(g.random() for _ in range(1000))


serial = run_blocks(total, 3, root_seed=2024)
threads = run_blocks(total, 3, root_seed=2024, executor="thread", workers=3)

block_ranges(2500, 1000)  # ((0, 1000), (1000, 2000), (2000, 2500))
block_seed(2024, 3)  # 6515449481365742706
serial.results == threads.results  # True
serial.results[0]  # 503.647
merge_tree(list(serial.results), lambda a, b: a + b)  # 1481.53
```

The process mode needs a task defined at module level of an importable
module. A speed-up from processes is not guaranteed. On one machine with 12
logical CPUs, 48 pure-Python blocks ran 0.96, 1.43 and 2.62 times as fast as
serial with 1, 2 and 4 workers, and other runs of the same script gave lower
ratios.

## 10. Checking that an interval covers as often as it claims

A Monte Carlo estimate can be accurate on one seed and still carry wrong error
bars, and a test that fixes a seed cannot see it.
`benchmarks/stochastic_calibration.py` measures the coverage of the library's
own intervals against targets that are known analytically. Its protocol
(cases, sample sizes, 1000 replicates, disjoint development and validation
seeds, the acceptance rule) is written at the top of the file. Its numbers were
fixed before the validation run.

The primary endpoint is the empirical coverage of the nominal 0.95 interval. A
case passes when the Wilson interval of that coverage contains 0.95 and the
bias is within 4 Monte Carlo standard errors. With 1000 replicates the Wilson
interval has a half-width of about 0.014, so 0.93 and 0.95 are barely
distinguishable and 0.94 and 0.95 are not.

The recorded run:

- passes the Wilson interval at `p = 1e-3` (coverage 0.947), importance
  sampling of a normal tail (0.941), and randomized QMC of a smooth and of an
  indicator integrand (0.957 and 0.946);
- fails the normal-theory interval of the mean of a skewed bounded integrand
  (0.927). This is a borderline failure: the true coverage is near 0.9355,
  where the rule fails at 1000 replicates with probability 0.544;
- fails the same interval for the mean of a Pareto(3) sample of 50 (0.878, a
  clear failure);
- detects the two negative controls: the Wald interval at `p = 1e-3` (0.864)
  and an AR(1) chain with rho 0.9 treated as independent (0.333).

A zero-event count is not evidence of zero: the Wilson upper limit of 0 events
in 1000 trials is 0.00383. The run does not cover sequential stopping, MCMC
diagnostics, multilevel estimators or probabilities below 1e-3.

```python
from probstat.inference import wilson_score_interval
from probstat.methodlab import interval_verdict

passed = wilson_score_interval(947, 1000)
failed = wilson_score_interval(927, 1000)

passed.lower  # 0.931325
passed.upper  # 0.959253
interval_verdict(passed.lower, passed.upper, 0.95, None)  # not refuted
failed.upper  # 0.941541
interval_verdict(failed.lower, failed.upper, 0.95, None)  # refuted
wilson_score_interval(333, 1000).upper  # 0.362800
wilson_score_interval(0, 1000).upper  # 0.00382676
```

The coverages quoted above come from
`benchmarks/results/stochastic-calibration-validation-summary.json`.

## Common pitfalls

- `linalg.cholesky`, `solve_spd` and the dense backends read only the lower
  triangle. The matrix `[[4, 1], [2, 3]]` is factored as `[[4, 2], [2, 3]]`
  without an error, and `log_det_spd` returns ln 8 for it.
  `DenseCovariance`, `MultivariateNormal` and `symmetrize` refuse it.
- `design.search_calibration_allocation` breaks utility ties by cost. With a
  wide `tie_tolerance` it can return a cheaper design that is not the maximum:
  budget 4 with tolerance 0.1 returns 3 readings and no calibration.
- `strict_kinks` only detects `abs` at exactly 0 and `hypot` at the origin.
  It misses:
  - Python's built-in `max`/`min`, where a tie returns a convention;
  - branches on comparisons such as `if v > 0`;
  - `0.0 ** v` at 0;
  - points at rounding distance from a kink.

  NaN is not a kink.
- A point that is only close to a root is refused
  (`PrimalNotConvergedError`), not corrected. The test compares the Newton
  correction `|F_u^-1 F|` with `tolerance * max(|u|, u_floor)`, so a root at
  or near zero needs a `u_floor` in your units (default `1e-12`).
- The default event derivative is the derivative of the computed (located)
  time, which is `O(h^3)` accurate against the exact flow.
  `event_derivative="flow"` is `O(h^4)` accurate against the exact flow but
  differs from the derivative of the computed time by `O(h^3)`.
- A right-hand side that calls `math.exp` (or `float`) on its arguments raises
  `AutodiffUnsupportedError` under the default forward-mode derivatives. Use
  `admath`, or pass `jacobian_y` and `jacobian_theta`.
- A touch of zero that RK4 cannot resolve at a coarse step is not detected.
  The run then returns a later root of `g` as the event, or goes to
  `max_steps`. Use a finer step.
- `uq.LinearSourceModel` needs `SourceData` with the graph's observation
  identifiers in the graph's order. It refuses a reordering instead of fixing
  it, so a shuffled data frame cannot silently pair a reading with another
  reading's error.
- A reading whose independent error is zero, or below 1e-8 of its total
  variance, is refused. Without refinement the Woodbury solve loses its
  accuracy there.
- A reading whose only error is shared, with no observation-scope source,
  makes the covariance possibly singular. The model refuses it rather than
  using the dense matrix.
- `shared_offset_model` and `search_source_allocation` refuse noise or
  calibration uncertainties of 1e-4 or less of the offset uncertainty;
  `design.search_calibration_allocation` answers those inputs.
- One-sided and two-sided limits differ. At zero events in 1000 trials the
  95 percent two-sided upper endpoint is 0.00368208 and the 95 percent
  one-sided limit is 0.00299125. Neither shows that the probability is zero.
- In a two-phase estimate the term without the factor `1/s` is biased: in the
  AF-13 fixture it gives 1/20 instead of 1/10.
- A checkpoint of `run_blocks` is rewritten in full for every block, so its
  cost grows with the square of the block count: 250, 500, 1000 and 2000
  blocks took 0.54, 1.25, 4.35 and 14.28 s in one run. Keep it to a few
  hundred blocks, or to blocks that take seconds. Never share one checkpoint
  file between two concurrent runs.
- When a worker process dies, the error has `block_index=None` and lists the
  blocks that were in flight. The block that crashed cannot be identified.
- A lambda or a function defined inside another function cannot be used with
  `executor="process"`. It is refused with `TypeError`; the executor does not
  switch to threads. Under spawn the main script must also be guarded by
  `if __name__ == "__main__":`.
- With a checkpoint, results come back JSON-decoded (tuples become lists) and
  `NaN` is refused. Pass a `config_digest` that changes whenever the model,
  the inputs or the code change.
- A pass of the coverage rule at 1000 replicates means "not distinguishable
  from 0.95 within about 0.014", not "calibrated". The rule is applied per
  case, so with six calibration cases about 0.3 failures are expected by
  chance. A failed case is reported, not rerun with another seed.
- A normal interval for the mean of a skewed or heavy-tailed integrand at
  small `n` can cover well below its level even when the reported standard
  error is right on average: 0.927 for `U^8` at `n = 100` and 0.878 for a
  Pareto(3) mean at `n = 50`. Dependent draws treated as independent are
  worse (0.333).
