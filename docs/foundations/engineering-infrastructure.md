# Engineering Infrastructure: Fixtures, Derivatives and Structured Models

This guide covers the engineering layer under the statistical methods. It
explains how to check a result against numbers the library did not produce,
how to get derivatives without forming full Jacobians, how to differentiate
through a solve or an event, and how to work with a structured Gaussian source
model without building dense matrices. It then covers reuse of a dense
factorization, checks of distribution functions in the far tails, a
reproducible block executor, coverage checks of Monte Carlo intervals, and
log-probabilities in the far tails.
Every API it introduces is experimental. The progress of the work is recorded in the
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

## 7. Reusing a factorization: many right-hand sides, backward error and a symmetry guard

A retained Cholesky factorization from a dense backend solves for one
right-hand side per `solve` call. `solve_many` solves a list of columns against
the same factor and returns one solution tuple per column. On the NumPy backend
the columns are solved together, so the row-by-row triangular sweeps are paid
for once. On the reference backend each column goes through the same
operations as `solve`, so the answers are bit-identical and the only saving is
one transposition of the factor. With a single column, `solve` is the faster
call.

`linalg.scaled_residual` reports how well a computed solution solves its
system: the normwise backward error `||b - A x|| / (||A|| ||x|| + ||b||)` in a
declared norm (`"inf"`, `"1"` or `"fro"`). A backward-stable solver gives a
value near the unit roundoff `2^-53` whatever the conditioning of `A`, while
the forward error of the same solution can be as large as the condition number
times that. Values near `2^-53` are at the noise floor of the evaluation.

`cholesky`, `solve_spd` and the backends accept `symmetry_tolerance`. By
default nothing is checked and only the lower triangle is read, so an
asymmetric matrix is factorized as if its upper triangle mirrored its lower
one. Given a tolerance `tol`, a matrix with some `|a_ij - a_ji| > tol * max|a|`
is refused before factorizing. A NaN or infinite entry is refused first, with
its own message, on both backends.

`lu_solve` calls a pivot singular when it is at most `1e-14 * max|A|`, so a
system is accepted or refused regardless of the units of its entries. Systems
built from transition probabilities (Markov absorption and first passage,
policy evaluation, the CUSUM and EWMA run lengths) keep the earlier floor
`1e-14 * max(1, max|A|)`. With the scale-free rule a state that is left with
probability near the rounding error gave absorption probabilities above 1 and
negative run lengths. The floor tests pivots, not leaving probabilities: a
chain whose escape is spread over many states can still pass it with a large
error, as before.

```python
from probstat.linalg import PythonBackend, cholesky, lu_solve, scaled_residual

a = ((4.0, 1.0), (1.0, 3.0))
factor = PythonBackend().factorize(a)
columns = factor.solve_many(((1.0, 2.0), (1.0, 0.0), (0.0, 1.0)))

columns[0]  # (0.0909091, 0.636364)
columns[1]  # (0.272727, -0.0909091)
columns[2]  # (-0.0909091, 0.363636)
scaled_residual(a, (0.1, 0.6), (1.0, 2.0)).backward_error  # 0.02
scaled_residual(a, (0.1, 0.6), (1.0, 2.0), norm="fro").backward_error  # 0.0185296
cholesky(((4.0, 100.0), (1.0, 4.0)))[1][0]  # 0.5
lu_solve(((1e-20,),), (1.0,))  # (1e+20,)
```

The three columns solve `A x = b` for `b = (1, 2)`, `(1, 0)` and `(0, 1)`; the
last two are the columns of the inverse. The Cholesky call shows the default:
the entry 100 above the diagonal is never read.

## 8. Checking a distribution function in the far tail

A tail probability of 1e-300 or a logarithm of -2302 is only trustworthy if it
was compared with a value computed to many more digits than a double holds.
`tests/data/distribution_tail_oracles.json` keeps 3278 such references for
19 families: for each, two to four parameter regimes, and the density,
distribution function, survival function, their logarithms and the two
inverses, at points in the bulk and at tail masses of 1e-12, 1e-300, 1e-320,
1e-400 and 1e-1000 on both sides.

The values come from mpmath at 60 and at 90 digits. A record is kept only if
the two agree to 45 digits, which shows stable arithmetic, not accuracy; each
continuous inverse also stores the residual of its root. The generator does
not import `probstat`, and SciPy's value is stored beside each record as a
second opinion. The test measures the log relative error
`-log10(|x - r| / |r|)`, capped at 15.95 (the score of a correctly rounded
double), and requires 12 digits in the bulk, 10 in the tails and 8 for the most
extreme inverses.

Two facts follow from the numbers. In the upper tail the survival function
must be used, because `1 - cdf` is exactly zero once the probability falls
below about 1e-16. And a probability that underflows to zero is not a
probability of zero: the logarithm of the underflowed value is still an
ordinary double. The first run of the comparison found 103 `log_cdf` and
`log_sf` values in nine families that returned minus infinity there, or kept
only a few digits in the subnormal band. Section 11 describes the repair.

```python
import math

from probstat.distributions import Binomial, Exponential, Normal, Poisson

Exponential(1.0).sf(40.0)  # 4.24835e-18
math.exp(-40.0)  # 4.24835e-18
1.0 - Exponential(1.0).cdf(40.0)  # 0.0
Normal(0.0, 1.0).sf(10.0)  # 7.61985e-24
1.0 - Normal(0.0, 1.0).cdf(10.0)  # 0.0
Normal(0.0, 1.0).isf(1e-300)  # 37.0471
Normal(0.0, 1.0).sf(40.0)  # 0.0
Normal(0.0, 1.0).log_sf(40.0)  # -804.608
Poisson(1000.0).log_pmf(0)  # -1000.0
Binomial(1000, 0.999).log_pmf(0)  # -6907.76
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

## 11. Log-probabilities in the far tails

A probability below about 1e-308 is not a double, but its logarithm is: a tail
mass of 1e-1000 has the logarithm -2302.6. Once the probability computed by
the ordinary route falls below 1e-314, `log_cdf` and `log_sf` work with
logarithms from start to end. At or above that threshold they return exactly
what they returned before, bit for bit. The threshold lies inside the
subnormal range on purpose. Between the smallest normal double (about
2.2e-308) and 1e-314 the logarithm of the subnormal probability was measured
more accurate than the new route at some points of the count laws and of
Student t with many degrees of freedom. Below 1e-314 the new route was the
more accurate one at every measured point.

The route depends on the law:

- Exponential, Weibull, Rayleigh, Pareto, generalized Pareto and geometric:
  the tail is a cumulative hazard `H`, formed as a logarithm, so it may be
  below the smallest subnormal number. Then `log S = -H` and
  `log F = log(-expm1(-H))`, which is `log H` when `H` is tiny.
- Gumbel and logistic: closed forms (`-exp(-w)` and softplus). Cauchy: the
  tail falls like `1 / (pi |z|)`. Lognormal: the normal law.
- Gamma and chi-square: the series of the lower incomplete gamma function and
  the continued fraction of the upper one, with the factor
  `x^a e^-x / Gamma(a)` kept as a logarithm.
- Beta, F and Student t: the continued fraction of the incomplete beta
  function. For Student t the variable `w = nu / (nu + z^2)` is kept as
  `log w`, because `w` itself underflows near `|z| = 1e200`.
- Poisson, binomial and negative binomial: the tail is an incomplete function
  (`F(k) = Q(k + 1, lambda)` for Poisson, `I_(1-p)(n - k, k + 1)` for the
  binomial, `I_p(r, k + 1)` for the negative binomial), evaluated by the same
  routines.

A routine that fails, or that is not used at a point, leaves the old value;
the change adds no exception. The values were compared with 50-digit mpmath
references in `tests/data/distribution_tail_oracles.json` and, where one
exists, with a closed form: the survival function of the gamma law with shape
3 is `e^-x (1 + x + x^2/2)`, whose logarithm at `x = 1000` is
`-1000 + log 501001`.

```python
import math

from probstat.distributions import (
    Beta,
    Binomial,
    Cauchy,
    ChiSquare,
    Exponential,
    Gamma,
    Geometric,
    Poisson,
    Rayleigh,
    StudentT,
    Weibull,
)

Exponential(1.0).log_sf(1000.0)  # -1000.0
Exponential(1.0).log_sf(744.0)  # -744.0
Weibull(2.0, 1.0).log_sf(40.0)  # -1600.0
Rayleigh(1.0).log_cdf(1e-200)  # -921.727
Gamma(3.0, 1.0).log_sf(1000.0)  # -986.876
-1000.0 + math.log(501001.0)  # -986.876
Gamma(3.0, 1.0).log_cdf(1e-150)  # -1037.96
ChiSquare(4.0).log_sf(2000.0)  # -993.091
Beta(2.0, 3.0).log_cdf(1e-200)  # -919.242
StudentT(3.0).log_sf(1e100)  # -690.678
Poisson(1000.0).log_cdf(0)  # -1000.0
Poisson(1000.0).log_cdf(100)  # -672.859
Binomial(1000, 0.999).log_cdf(0)  # -6907.76
Binomial(1000, 0.5).log_sf(999)  # -693.147
Geometric(1e-300).log_cdf(1)  # -690.082
Cauchy(0.0, 1e-300).log_cdf(-1.0)  # -691.92
Exponential(1.0).isf(1.0)  # 0.0
```

The repair leaves a few gaps. Student t with `nu > 1e8` keeps the old route
where `t^2 < 1e-4 nu`, because the continued fraction loses digits there;
`StudentT(1e10).log_sf(40.0)` is still minus infinity. Between 1e-314 and
about 1e-280 the old value is kept even where it is poor:
`NegativeBinomial(5, 1e-12).log_sf(735000000000000)` keeps 4.6 digits. The
same corner (a tiny `p`, or `p` near one, with a shape in the billions) gives
7 to 12 digits below the threshold. A gamma law with a
shape near 1e-300 keeps minus infinity at some points. The beta survival
function with a shape below about 1e-8 already loses digits before the
threshold is reached: `Beta(1e-20, 1).sf(0.1)` returns 1.1e-16 where the exact
value is 2.3e-20, so its logarithm is wrong as well. At very large parameters
the series is slow: `Gamma(1e12).log_cdf(1e12 - 37e6)` took about 0.25 s on
one machine.

## 12. A reverse sweep through a fixed-step RK4 flow

The forward tangent of `rk4_state_sensitivity` carries one sensitivity column
per parameter through every stage, so the gradient of one scalar objective
costs more as the parameter count grows. `rk4_adjoint_gradient` works the other
way round. One forward sweep stores the states, and one backward sweep runs the
adjoint recursion `lambda_k = Phi_x' lambda_(k+1) + l_x` through the four
stages of every step. The cost of the gradient then does not grow with the
number of parameters. It is the exact derivative of the discrete objective of
the actual RK4 map, not of a continuous adjoint equation, so it equals the
forward tangent contracted with the cost gradients to rounding. The objective
is a terminal cost, a running cost at the grid points and weighted
least-squares observations at chosen grid indices. An initial state that
depends on the parameters enters through `initial_sensitivity`.

`checkpoint_interval=c` keeps only every `c`-th state and recomputes the
segments in the backward sweep with the same arithmetic, so the gradient is
identical in every bit for every `c`. The result reports the states stored,
the steps repeated and the evaluations. Events, resets and adaptive steps are
not covered here; the event derivative is `rk4_event_sensitivity`, in forward
mode.

```python
from probstat.numerics import rk4_adjoint_gradient, rk4_state_sensitivity
lv = lambda t, x, th: [th[0]*x[0] - th[1]*x[0]*x[1], -th[2]*x[1] + th[3]*x[0]*x[1]]
theta = [1.1, 0.4, 0.4, 0.1]
common = dict(step=0.1, steps=12, terminal_cost=lambda x, th: 0.5 * x[0]**2, observations={6: [12.0, 3.0]})
a1 = rk4_adjoint_gradient(lv, theta, [10.0, 5.0], checkpoint_interval=1, **common)
a4 = rk4_adjoint_gradient(lv, theta, [10.0, 5.0], checkpoint_interval=4, **common)
a1.objective  # 32.1713
a1.gradient[0]  # -12.4124
a1.gradient[3]  # 141.285
a4.gradient == a1.gradient  # True
(a1.checkpoints_stored, a4.checkpoints_stored)  # (12, 3)
a4.recomputed_steps  # 9
a4.peak_states_stored  # 6
a1.rhs_evaluations, a4.rhs_evaluations  # (84, 120)
fw = rk4_state_sensitivity(lv, theta, [10.0, 5.0], step=0.1, steps=12)
x6, s6 = fw.states[6], fw.sensitivities[6]
fw.final_state[0]*fw.final_sensitivity[0][0] + (x6[0]-12.0)*s6[0][0] + (x6[1]-3.0)*s6[1][0]  # -12.4124
```

The last line is the forward-tangent value of `a1.gradient[0]`: the terminal
cost and the two observation residuals contracted with the sensitivity column
of the first parameter.

## 13. Mergeable accumulators and log-space importance weights

Importance weights of rare-event problems are carried as logarithms, because
`exp(800)` overflows a double and `exp(-800)` underflows to zero.
`LogWeightAccumulator` consumes `log w` one value at a time. It keeps only the
count, the number of zero weights (`-inf`), the largest log-weight `m` and two
sums shifted by it, `sum exp(l - m)` and `sum exp(2 (l - m))`. From these it
reports the log of the total weight, the effective sample size
`(sum w)^2 / sum w^2` and the largest normalized weight, without forming a
weight. Two accumulators over disjoint chunks merge into the accumulator of
the concatenated stream up to rounding, in any order, so chunks can be reduced
by `foundations.merge_tree`.

By default every streaming moment accumulator refuses a NaN or an infinity.
`nonfinite="count"` excludes such a value, counts it and shows the count in
the representation of `RunningMoments`, `WeightedRunningMoments` and the
log-weight accumulator; `observed_count` gives the number of values offered.
An estimate built that way describes the finite part of the stream only.
`require_no_exclusions()` turns any exclusion into an error.

```python
import math
from probstat.statistics import LogWeightAccumulator, RunningMoments

logs = [800.0, 799.0, 797.5, -math.inf, 790.0]
acc = LogWeightAccumulator(logs)
acc.log_total_weight  # 800.372
acc.effective_sample_size  # 1.84098
acc.max_normalized_weight  # 0.68965
acc.normalized_weight(acc.log_max_weight)  # 0.68965
acc.zero_count  # 1
merged = LogWeightAccumulator(logs[:2]).merge(LogWeightAccumulator(logs[2:]))
merged.effective_sample_size  # 1.84098
LogWeightAccumulator([-800.0, -801.0, -805.0]).effective_sample_size  # 1.66426
r = RunningMoments([1e12 + 1, 1e12 + 2, math.nan, 1e12 + 4, math.inf], nonfinite="count")
r.mean - 1e12  # 2.33337
r.variance()  # 1.55556
r.count  # 3
r.observed_count  # 5
r.nonfinite_counts.total  # 2
```

`benchmarks/streaming_memory.py` streams 1e5, 1e6 and 1e7 scalar samples in
chunks of at most 65536. The `tracemalloc` peak was 4.07 to 4.08 MiB at all three sizes in
the recorded run (`benchmarks/results/streaming_memory.json`), so the memory
does not grow with the stream length.

## 14. Dataset manifests and offline ingestion

A dataset manifest records which bytes a study used: the raw files with size
and SHA-256, the source, the licence note, the parser and schema versions, the
columns with units and missing-value tokens, and the splits. The label says
whether the data are real data, a reference product, simulated or an analytic
benchmark, so a fit on synthetic data cannot be reported as real. `verify`
recomputes the sizes and hashes and refuses a changed, missing or misplaced
file. A hash shows that the bytes are the ones the manifest was written for,
not who produced them. `read_dataset_csv` hashes the bytes it parses, checks
the header against the declared schema and returns typed rows. In those rows a
missing cell (a declared token such as an empty cell or `NA`) is distinct from
a zero and from an invalid cell. Splits are made by an independent unit, here
a day, never by rows. The units are ordered by a seed derived from their
names, cut into parts by exact largest-remainder sizes and registered in the
manifest before any fit. A derived-cache key combines the raw hashes, the
column definitions, the splits, the parser version and the configuration, so
a changed file or setting gives a new key.

```python
import tempfile
from pathlib import Path

from probstat.measurement import (
    ColumnSpec, CsvFormat, DatasetManifest, RawFile, SourceInfo,
    assign_rows, derived_cache_key, plan_unit_split, read_dataset_csv, table_units,
)

root = Path(tempfile.mkdtemp())
text = "id,day,temp\nr1,d1,280.5\nr2,d1,\nr3,d2,0\nr4,d3,281.25\nr5,d4,279.0\nr6,d4,NA\n"
(root / "raw.csv").write_text(text, newline="")
cols = (ColumnSpec("id", "text"), ColumnSpec("day", "text"), ColumnSpec("temp", "float", "K", ("", "NA")))
manifest = DatasetManifest("demo", "simulated", SourceInfo(), "synthetic, no restriction", (RawFile.from_file(root, "raw.csv"),), "probstat.measurement.dataset_csv", "1", "1", cols)
table = read_dataset_csv(manifest, root, format=CsvFormat(id_column="id"))
manifest.files[0].size  # 73
table.column("temp")  # (280.5, None, 0.0, 281.25, 279.0, None)
(table.count("temp", "missing"), table.count("temp", "ok"))  # (2, 4)
units = table_units(table, "day")
units  # ('d1', 'd2', 'd3', 'd4')
decl = plan_unit_split("by-day", units, {"train": 0.75, "test": 0.25}, unit_column="day", root_seed=7)
decl.parts  # (('train', ('d1', 'd3', 'd4')), ('test', ('d2',)))
registered = manifest.with_split(decl)
assign_rows(table, registered.split("by-day"))  # {'train': ('r1', 'r2', 'r4', 'r5', 'r6'), 'test': ('r3',)}
registered.digest() != manifest.digest()  # True
k1 = derived_cache_key(registered, {"window": 5}, root=root)
(root / "raw.csv").write_text(text.replace("280.5", "280.6"), newline="")
k1 == derived_cache_key(registered, {"window": 5}, root=root)  # False
```

Reading the changed file with `read_dataset_csv`, or calling
`registered.verify(root)`, then raises `ManifestVerificationError` with the
message `'raw.csv' hash differs from the manifest`.

## 15. The exact score of a Kalman innovation likelihood

The likelihood of a linear Gaussian state-space model is the sum over the
readings of `log N(nu_t; 0, S_t)`, with the filter innovation `nu_t` and its
covariance `S_t`. Its gradient is not the gradient with the filter covariance
held fixed: `S_t` depends on the parameters through the whole covariance
recursion. The exact score (`StateSpaceObservationModel.score`) therefore
differentiates the predicted covariance, the innovation covariance, the gain
and the predicted mean along the record. A step without a reading skips the
update and adds nothing to the log-likelihood, but the derivatives of the
predicted mean and covariance still move on. `information` returns the
expected Fisher information from the same recursions, without forming the
stacked covariance.

Any of the six objects `F`, `Q`, `H`, `R`, `m_0`, `P_0` may depend on the
parameters. When they are written with arithmetic and `admath`,
`dual_matrix_derivatives` and `dual_vector_derivatives` supply exact
derivatives from dual numbers, one call of the model function per evaluation.
Without them the model uses central differences. The tests check the score
against the readings written as one Gaussian vector with exact derivatives, to
1e-12. The model is time-invariant (the matrices do not change with the step)
and has no control input in the score; nonlinear filters and smoothers are not
covered.

```python
from probstat.filtering import StateSpaceObservationModel, dual_matrix_derivatives
from probstat.numerics import admath
F = lambda th: [[admath.tanh(th[0])]]
Q = lambda th: [[admath.exp(th[1])]]
R = lambda th: [[admath.exp(th[2])]]
model = StateSpaceObservationModel(F, Q, R, [[1.0]], [0.0], [[1.0]], 3,
    transition_derivatives=dual_matrix_derivatives(F, 3),
    process_covariance_derivatives=dual_matrix_derivatives(Q, 3),
    observation_covariance_derivatives=dual_matrix_derivatives(R, 3))
central = StateSpaceObservationModel(F, Q, R, [[1.0]], [0.0], [[1.0]], 3)
theta = [0.9, -1.2, -0.7]
y = [[0.4], [0.9], None, [-0.3], [0.6]]
model.log_likelihood(theta, y)  # -4.45613
model.score(theta, y)[0]  # -0.580745
model.score(theta, y)[1]  # -0.520172
model.score(theta, y)[2]  # -0.626149
max(abs(a - b) for a, b in zip(model.score(theta, y), central.score(theta, y))) < 1e-9  # True
model.information(theta, 5, (1, 2, 4, 5))[0][0]  # 1.28951
model.score(theta, [None, None])  # (0.0, 0.0, 0.0)
```

The last line is a record without readings: the log-likelihood is zero and so
is its score.

## 16. Quantized and censored readings in the far tails

A converter, a censoring rule or a selection turns a Gaussian reading into the
mass of an interval, `Phi(b') - Phi(a')`. The likelihood needs the logarithm of
that mass and its derivatives in `mu` and `sigma`. Forming the mass as a
difference of two distribution values fails in three places:

- a bin 40 standard deviations out has a probability near `1e-350`, which is
  zero in double precision;
- a bin 1000 standard deviations out has a log mass of about -500008 and no
  representable probability at all;
- a very narrow bin is the difference of two nearly equal numbers.

`log_bin_mass` returns the log mass and the derivatives of the log mass (of the
mass of the bin, never of the integer code) for every placement: one tail,
saturation bins with an infinite edge, bins that straddle the mean, narrow
bins. A bin wider than the standardized double range, such as `(5, 1e308)` or
a scale of `1e-300`, is handled. A bin of zero width has status `"empty"`, and
a standardized edge beyond 1.8e154, whose log mass is below the smallest
double, has status `"unrepresentable"`; neither is a silent `log 0`.
`code_log_bin_mass` does the same for the code of a clipped converter.

`censored_log_likelihood` adds the log probability of each interval; an exact
reading contributes its log density. `truncated_log_likelihood` also
subtracts the log probability of the selection window, so for `n` readings in
one window the two differ by `n log P(selection)` and by `n` times its
gradient. Which one is right depends on how the data were obtained: a reading
clipped at a limit is censored, and a sample that exists only because it
passed a threshold is truncated.

```python
import math

from probstat.design import (
    censored_log_likelihood, code_log_bin_mass, log_bin_mass, truncated_log_likelihood,
)
from probstat.measurement import Quantizer

far = log_bin_mass(40.0, 41.0, 0.0, 1.0)
far.log_mass  # -804.608
far.d_mu  # 40.025
far.d_sigma  # 1601.0
log_bin_mass(1000.0, 1001.0, 0.0, 1.0).log_mass  # -500007.8
log_bin_mass(1000.0, 1001.0, 0.0, 1.0).mass  # 0.0
log_bin_mass(-math.inf, -40.0, 0.0, 1.0).log_mass  # -804.608
log_bin_mass(-1e-9, 2e-9, 0.0, 1.0).log_mass  # -20.5436
log_bin_mass(2.0, 2.0, 0.0, 1.0).status  # 'empty'
log_bin_mass(1e200, 2e200, 0.0, 1.0).status  # 'unrepresentable'
code_log_bin_mass(5, 0.0, 1.0, 1.0, code_max=5).log_mass  # -12.5924
Quantizer(step=1.0).log_likelihood([30], 0.3, 1.0)  # -430.614
censored_log_likelihood([(0.0, 1.0)], 0.0, 1.0).log_likelihood  # -1.07486
truncated_log_likelihood([(0.0, 1.0)], (0.0, math.inf), 0.0, 1.0).log_likelihood  # -0.381715
censored_log_likelihood([(0.0, 1.0)], 0.0, 1.0).d_mu  # 0.459862
truncated_log_likelihood([(0.0, 1.0)], (0.0, math.inf), 0.0, 1.0).d_mu  # -0.338022
```

The log mass of the bin at 1000 standard deviations is -500007.826695 to 12
digits. `design.quantized_score` and `measurement.Quantizer.log_likelihood` and
`code_probabilities` use the same kernel where the old route lost digits:
an edge at least 25 standard deviations out in one tail (the nearer edge, or a
finite farther edge), or a narrow bin. Everywhere else their values are
unchanged bit for bit.

## 17. Batch Gaussian log densities with one factorization

`MultivariateNormal.log_pdf` evaluates one point per call. For a sample or a
design of `n` points, `batch_log_pdf(law, points)` evaluates the whole set in
one call:

- It reads the Cholesky factor the law already holds, so the covariance is
  factored once whatever `n`.
- It forms the constant `d log(2 pi) + log det Sigma` once.
- It whitens the centred points `L^-1 (x - mu)` in blocks of at most
  `max_block` and adds the squared whitened components of each point with
  `math.fsum`.

No `(n, d, d)` array is formed: the largest intermediate holds
`max_block * d` numbers, and a generator of points is accepted. The result
keeps the input order and the labels, if given.

Under the default Python backend each value equals `law.log_pdf(point)` bit
for bit, because both routes run the same operations in the same order. Under
the NumPy backend (build the law inside `use_backend("numpy")`) the block sweep
sums in another order. The two then agree to rounding, a relative `1e-13` in
the tests, and the values also depend on `max_block` by rounding.

The law refuses an indefinite or singular covariance. A non-finite point or a
wrong dimension is refused with the index of the row. A point 40 standard
deviations out has a log density near -800 and stays finite.

```python
from probstat.multivariate import MultivariateNormal, batch_log_pdf
law = MultivariateNormal((0.0, 0.0), ((2.0, 1.0), (1.0, 2.0)))
points = [(0.0, 0.0), (1.0, 1.0), (2.0, -1.0), (0.5, 0.25)]
result = batch_log_pdf(law, points, labels=["a", "b", "c", "d"], max_block=2)
result.values[0]  # -2.38718
result.values[1]  # -2.72052
result.values[2]  # -4.72052
result.labelled()[2][0]  # c
result.blocks  # 2
result.values == tuple(law.log_pdf(p) for p in points)  # True
```

The first value is `-log(2 pi sqrt(3))`, the closed form at the mean when
`det Sigma = 3`. `benchmarks/batch_gaussian.py` records the gain over a loop of
`log_pdf` on one machine: 1.3 to 2.4 times on the Python backend and 4.4 to 11
times on NumPy, for dimensions 3, 10 and 50 and 1e3 or 1e4 points.

## 18. Retrying and cancelling block runs

A long block run meets two kinds of trouble: a block that fails for a reason
that may go away (a shared disk that hiccups), and a run the user wants to
stop. `run_blocks` handles both between blocks, never inside one.

With `retries=n`, a block that raised one of the types in `retry_on` is rerun
up to `n` times:

- The default is `retry_on=(OSError,)`. `TypeError` and other programming
  errors are not retried, and `KeyboardInterrupt` cannot be declared.
- Each rerun starts from the block's original stream, so a block that
  succeeds on attempt 2 returns the same numbers as one that succeeded at
  once.
- Every failed attempt, and the success that ended a failure, is listed in
  `run.attempts` and stored in the checkpoint.
- In a pool the worker decides whether to retry, on the original exception,
  so an exception that cannot be pickled is still retried and recorded under
  its own class name.
- There is no delay between attempts, and a block that hangs is not stopped:
  the executor has no timeout. Retrying a task with side effects repeats them.

`cancel=` takes a `CancelToken`, or any callable that returns true. It is read
before every start of a block, a rerun after a failure included, in every
executor. When it is true, every block already submitted (up to
`max_in_flight`) finishes and `BlockRunCancelled` is raised. The exception
lists the finished and the unfinished blocks and carries no merged total, so a
partial run cannot be mistaken for a full one. With a `checkpoint`, the next
call with the same settings runs only the unfinished blocks.

`checkpoint_status(path)` reads a manifest and reports its finished blocks,
its gaps, the stored attempts and any leftover `.tmp` files. A manifest that
lists a block id twice is refused with the ids named. If a run was killed
after a complete temporary file was written but before it replaced the
manifest, and the manifest is gone, a call with `recover_temp=True` adopts
that file. By default a leftover temporary file is ignored; to restart from
scratch, delete the manifest and its `.tmp` files.

```python
import os
import tempfile

from probstat.foundations import BlockRunCancelled, CancelToken, checkpoint_status, run_blocks


def total(index, stream):
    g = stream.generator()
    return sum(g.random() for _ in range(1000))


tries = []


def flaky(index, stream):
    value = total(index, stream)
    if index == 3 and not tries:
        tries.append(index)
        raise OSError("disk hiccup")
    return value


path = os.path.join(tempfile.mkdtemp(), "study.json")
token = CancelToken()


def stopper(index, stream):
    if index == 2:
        token.cancel()
    return total(index, stream)


full = run_blocks(total, 8, root_seed=2024)
retried = run_blocks(flaky, 8, root_seed=2024, retries=1)
retried.results == full.results  # True
[(a.block, a.attempt, a.outcome) for a in retried.attempts]  # [(3, 1, 'failed'), (3, 2, 'ok')]
retried.attempts[0].error_type  # 'OSError'

settings = dict(root_seed=2024, checkpoint=path, config_digest="demo")
try:
    run_blocks(stopper, 8, cancel=token, **settings)
except BlockRunCancelled as exc:
    stopped = exc
stopped.complete  # False
stopped.finished  # (0, 1, 2)
stopped.unfinished  # (3, 4, 5, 6, 7)
checkpoint_status(path).gaps  # (3, 4, 5, 6, 7)

resumed = run_blocks(total, 8, **settings)
resumed.resumed  # (0, 1, 2)
resumed.computed  # (3, 4, 5, 6, 7)
resumed.results == full.results  # True
checkpoint_status(path).gaps  # ()
```

Process workers and BLAS. A NumPy or SciPy routine inside a process worker may
start as many threads as there are cores, and `workers` such processes then
oversubscribe the machine. The library never changes a global setting. Set the
caps in the environment of the calling process before the pool is created:
`OMP_NUM_THREADS=1`, and also `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and `BLIS_NUM_THREADS`, in the
shell or in `os.environ` before any BLAS library is loaded. Spawned workers
inherit them. `run.thread_caps` shows the variables that were set (a tuple of
name and value pairs, so the run stays hashable), and a run with `retries` or
`cancel` stores them in the manifest.

Not covered: timeouts that kill workers, cluster submission, MPI and a Slurm
template.

## 19. Stopping a Monte Carlo run without losing coverage

A 95 percent interval covers the mean 95 percent of the time at a sample size
fixed before the data. A run that looks after every batch and stops at the
first interval that is narrow enough lets the data choose the sample size, and
the coverage of its final interval is then not guaranteed. (A classical result
gives the nominal level only asymptotically as the goal shrinks; classical,
not read.)

`design.sequential_bounded_mean` stops on a confidence sequence instead: an
interval that covers the mean at every sample size at once, so its coverage
holds at any stopping time that depends only on the draws seen so far.

- The draws must be independent with a common mean. An MCMC chain or another
  dependent sampler is not covered, and a sequence that becomes empty raises
  `ValueError`.
- The caller declares bounds `[a, b]` for the draws; a draw outside them
  raises.
- The goal is a half-width, absolute or a fraction of the absolute sample
  mean. The run stops at the first look that reaches it, or at
  `max_samples`.
- The result gives the estimate, the interval at stopping, the number of
  draws, whether the goal was met and the method name.

The price is draws. `benchmarks/sequential_stopping.py` ran 1000 replicates of
the sequence and 10000 of each nominal rule, in batches of 20. The sequence
covered 0.986 to 1.000 in all four cases and needed 3.2 to 3.8 times as many
draws as a rule that stops on the nominal normal interval. That rule covered
0.9445 (Bernoulli 0.3), 0.9406 (Beta(2, 5)) and 0.9242 (`U^8`), each with a
Wilson upper limit below 0.95. For a relative goal on the Bernoulli case no
shortfall was detected (0.9493). The nominal rule thus fell below 0.95 in
three of four cases here; that is a measurement, not a law, and the benchmark
makes no claim for other batch sizes or goals.

Part of the shortfall comes from stops at the first look (20 draws) on a
degenerate sample with a zero-width interval, all of which miss; for `U^8`
there were 106 such replicates under the normal rule and 91 under the Student
rule. Without them the Bernoulli shortfall survives only narrowly (0.9454,
Wilson upper limit 0.9497), and the `U^8` one remains (0.9341 and 0.9360). The
sample mean can lie outside the reported interval (2 of 1000 replicates in two
cases).

```python
import random
from probstat.design import sequential_bounded_mean

rng = random.Random(2026)
run = sequential_bounded_mean(
    lambda: 1.0 if rng.random() < 0.3 else 0.0,
    bounds=(0.0, 1.0),
    target_half_width=0.05,
    max_samples=20000,
    batch_size=20,
)
run.n  # 1180
run.estimate  # 0.279661
run.lower  # 0.21849
run.upper  # 0.317856
run.half_width  # 0.0496831
run.target_met  # True
run.method  # 'prpl-eb'
run.looks  # 59
```

The interval is not centred on the estimate, because the sequence is built
from weighted sums and clipped to the bounds.

## 20. Release evidence and the public signature snapshot

`docs/api-reference.md` lists the public names; `docs/api-signatures.json`
records how each one is called. For every name in the `__all__` of every
package it stores the kind (class, function, module, constant), the stability
label and the call signature as text, one name per line. The text is written
so that it does not depend on the platform:

- annotations are not recorded;
- a float default is written with ten significant digits, because a default
  such as `erf(1/sqrt(2))` is computed at import and differs in the last bit
  between C libraries;
- an enumeration class is written `(value)`, because its signature differs
  between Python 3.11 and 3.12;
- an object default is written as its type name;
- a function wrapped by `functools.cache` is recorded with the signature of the
  wrapped function.

The file was identical on Windows and Linux and on Python 3.11 to 3.13 when
checked. Python 3.14 is untested, and the private `typing` class names that
the file records for constants may differ there.

`tests/test_release_evidence.py` compares the file with the code. A changed,
removed or added stable or provisional name fails. The message for a removal
or a change quotes the deprecation rule (keep the old name working behind
`deprecated(...)` and record it in the changelog) and ends with the
regeneration command. A name defined in a module that `MODULE_STABILITY`
labels experimental is experimental even when its package is not, and adding,
changing or removing an experimental name does not fail a test. After an
intended change, run `PYTHONPATH=src python tools/generate_api_signatures.py`
and commit the file; add `--check` to compare without writing. The file does
not detect a change of an object default (only its type name is recorded), the
value of a constant, a float default below ten significant digits, or the
methods of classes.

`tools/release_evidence.py` writes `manifest.json` and `manifest.md` for the
checkout:

- the commit, and the diff against `--baseline`;
- the Python, platform and package versions;
- the counts of public names, equations, tests, references and ADRs, read
  through `tools/build_presentation_data.py`;
- the stability matrix;
- the SHA-256 of every JSON file in `benchmarks/results/`, with the environment
  the file records;
- the status of each queue item of the progress ledger;
- for each `--test-log LABEL=PATH`, the outcome counts of a pytest or unittest
  log.

It does not run tests or benchmarks, does not use the network and records no
user name, host name or path. A digest shows that bytes are unchanged, not who
produced them; the manifest is evidence of what was checked, not a
certification. A file checked out on Windows with `core.autocrlf` has other
bytes than on Linux, so each benchmark file carries a second digest taken
after `CRLF` becomes `LF`.

```python
import copy
import importlib.util
import json
from pathlib import Path

import probstat

root = Path(probstat.__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, root / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


signatures = load("generate_api_signatures")
evidence = load("release_evidence")
text = (root / "docs" / "api-signatures.json").read_text(encoding="utf-8")
committed = json.loads(text)
committed["modules"]["probstat.statistics"]["variance"]["signature"]  # (values, *, ddof=0)
committed["public_names"] > 6000  # True
signatures.render_default(0.6826894921370857)  # 0.6826894921
signatures.render_default(0.6826894921370857) == signatures.render_default(0.6826894921370859)  # True
changed = copy.deepcopy(committed)
changed["modules"]["probstat.statistics"]["variance"]["signature"] = "(values, *, ddof=1)"
problems = signatures.compare_snapshots(committed, changed)
len(problems)  # 1
problems[0].split(" changed from ")[0]  # probstat.statistics.variance (stable)
del changed["modules"]["probstat.statistics"]["variance"]
signatures.compare_snapshots(committed, changed)[0].split(". ")[0]  # probstat.statistics.variance (stable) is no longer exported
evidence.parse_test_log("Ran 74 tests in 3.2s\n\nOK (skipped=2)\n")["counts"]  # {'run': 74, 'skipped': 2}
{i["id"]: i["status"] for i in evidence.ledger_queue(root)["items"]}["Q00"]  # verified
len(evidence.sha256_file_lf(root / "benchmarks" / "results" / "quick.json"))  # 64
```

## 21. Posterior covariance of a few quantities without the full covariance

Decisions rarely need the whole posterior covariance of a linear inverse
problem. They need the covariance of a few quantities `G x`, such as a regional
mean or a point value, as a `q x q` matrix with its cross covariances.

`qoi_posterior_covariance` returns that matrix from operator actions only. In
the prior-whitened coordinates of `low_rank_posterior` the posterior precision
is `I + K'K` with `K = W A P`, and the matrix is `B' (I + K'K)^-1 B` with
`B = P' G'`. The routine runs one conjugate-gradient solve per quantity on that
operator. Its eigenvalues are at least one, so the prior acts as the
preconditioner and the solves are short.

- The result reports the iterations of every solve, its true relative residual
  (recomputed from the returned solution), the applications of `A`, `P` and
  `G`, and the prior covariance of the quantities.
- A solve that stops on a non-positive curvature, does not converge or fails
  the true-residual check raises; the matrix is never returned unconverged.
- A wrong adjoint can cause a non-positive curvature, but a transpose scaled by
  2 gives a wrong matrix without an error. Check an operator pair with
  `linalg.adjoint_test`.
- The entries are accurate to about `10 tol sqrt(C0_ii C0_jj)`, where `C0` is
  the reported prior covariance of the quantities. Relative to a small
  posterior entry the error can be larger.
- A Jacobian wrapped by `jvp_vjp_operator` gives the linearized (Gauss–Newton)
  posterior at one point. Nonlinear posteriors beyond that are not covered.

`qoi_low_rank_covariance` starts from the eigenpairs of a
`LowRankGaussianPosterior` or a converged `MatrixFreeLIS`, and needs no solve
and no application of `A`. The low-rank matrix keeps the prior variance in the
omitted directions. For exact leading eigenpairs it therefore lies above the
exact matrix, and the excess is at most `tau B'(I - V V')B` with
`tau = lambda_r/(1 + lambda_r)` (derived in ADR-0362).

- The result reports the rank, the smallest retained eigenvalue, `tau`, the
  bound matrix and its diagonal, and the largest eigenpair residual as a
  diagnostic.
- The bound needs the retained pairs to be the leading eigenpairs. A small
  residual does not show that, because Lanczos can miss a repeated eigenvalue,
  and no bound for approximate pairs is derived.
- The bound uses `lambda_r` for every omitted direction, so it can be loose.
- A `MatrixFreeLIS` built from several Jacobians is refused.

Both routes take an optional covariance of `q` new readings. The latent
covariance `G C_post G'` and the predicted measurement covariance
`G C_post G' + R_new` are separate fields.

```python
from probstat import inverse, linalg

a = ((1.0, 0.0), (1.0, 0.0))
noise = linalg.DenseCovariance(((2.0, 1.0), (1.0, 2.0)))
prior = linalg.DenseCovariance(((1.0, 0.0), (0.0, 1.0)))
goals = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
r_new = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))
exact = inverse.qoi_posterior_covariance(a, noise=noise, prior_factor=prior, qoi=goals, new_noise=r_new)
round(exact.latent_covariance[0][0], 6)  # 0.6
round(exact.latent_covariance[2][2], 6)  # 1.6
round(exact.latent_covariance[0][2], 6)  # 0.6
round(exact.predicted_measurement_covariance[2][2], 6)  # 2.1
exact.iterations  # (1, 1, 2)
max(exact.relative_residuals) < 1e-9  # True
exact.solves, exact.qoi_counts.transpose  # (3, 3)
post = inverse.low_rank_posterior(a, (1.0, 2.0), noise=noise, prior_factor=prior, rank=1, method="lanczos")
low = inverse.qoi_low_rank_covariance(post, qoi=goals)
low.rank, round(low.smallest_retained_eigenvalue, 6), round(low.omitted_shrinkage_bound, 6)  # (1, 0.666667, 0.4)
[round(x, 6) for x in low.variance_error_bound]  # [0.0, 0.4, 0.4]
abs(low.latent_covariance[1][1] - exact.latent_covariance[1][1]) < 1e-9  # True
```

The exact values (0.6, 1.6, 0.6 and 2.1) and the 0.4 bound come from the AF-05
problem. The actual excess of the rank-1 matrix is zero, because the second
eigenvalue of `K'K` is zero, while the bound, built from `lambda_1` alone, is
0.4. At `n = 4000`, with 40 readings and four quantities, the exact route took
about 1 s in `benchmarks/results/qoi_covariance.json` and allocated about 2 MB
at peak, against 128 MB for one `n x n` array of floats.

## 22. Traces and log-determinants of large SPD operators

A symmetric positive-definite operator `M` that is available only as a product
`v -> M v` has a trace and a log-determinant that cannot be read off a
factorization. `hutchinson_trace` averages `z'Mz` over Rademacher probes `z`.
`stochastic_lanczos_logdet` (module `linalg.stochastic_quadrature`,
experimental) uses `log det(M) = tr(log M) = E[z' log(M) z]`
and approximates each `z' log(M) z` by `m` steps of the Lanczos recurrence
started at `z / sqrt(n)`: the eigenvalues of the tridiagonal matrix are the
nodes and the squared first components of its eigenvectors the weights of a
Gauss rule (the method is classical; it was not read here). Both estimators
return the mean over the probes and its standard error, the standard
deviation of the per-probe values over `sqrt(s)`. That standard error covers
the probe sampling only. For the log-determinant the quadrature has a second
error, from truncating at `m` steps, which the standard error does not
contain. The result therefore reports it apart, as the change between `m`
and `m // 2` steps on the same probes (`truncation_indicator`). It is a
diagnostic and not a bound: on `tridiag(-1, 2, -1)` with `n = 1000` and 20
steps the indicator is about 34 and the mean error 30, while the standard
error says 9 and 64-probe intervals cover the exact `log(1001)` in 8 percent
of the replicates. With `steps = n` each probe value equals `z' log(M) z`
exactly (rounding aside) and the indicator is small. An operator that is not
positive definite is refused when a Ritz value is not positive or is
numerically zero; the check sees only the Krylov space of the probes, so it
detects and does not certify. `conjugate_gradient` can now confirm its stopping
test against the true residual (`verify_residual=True`): in rounding
arithmetic the recursive residual can fall below the tolerance while
`b - M x` is above it, and a verified run then replaces the residual,
restarts and continues. When two successive checks show no decrease of the
true residual it stops with `"stagnation"` and returns the checked iterate
with the smallest true residual; that usually means the tolerance is below
the attainable accuracy, but it is a heuristic and not a proof. `raise_on_breakdown=True` raises at a
non-positive curvature instead of returning `"breakdown"`. Defaults are
unchanged.

```python
import math

from probstat.linalg import (
    CallbackOperator,
    conjugate_gradient,
    hutchinson_trace,
    stochastic_lanczos_logdet,
)


def laplacian(n):
    def apply(v):
        return tuple(
            2 * v[i] - (v[i - 1] if i else 0) - (v[i + 1] if i < n - 1 else 0)
            for i in range(n)
        )

    return CallbackOperator((n, n), apply, apply)


op = laplacian(100)
trace = hutchinson_trace(op, probes=64, seed=1)
trace.estimate  # 202.562
trace.standard_error  # 2.62749
slq = stochastic_lanczos_logdet(op, probes=64, steps=20, seed=1)
math.log(101)  # 4.61512
slq.estimate  # 6.30566
slq.standard_error  # 2.85987
slq.truncation_indicator  # 2.566
slq.counts.forward  # 1280
full = stochastic_lanczos_logdet(op, probes=64, steps=100, seed=1)
full.estimate  # 5.3057
full.truncation_indicator  # 0.0487692
diag = CallbackOperator(
    (40, 40),
    lambda v: tuple((i + 1) ** 5 * x for i, x in enumerate(v)),
    lambda v: v,
)
plain = conjugate_gradient(diag, [1.0] * 40, tolerance=1e-13, max_iterations=800)
checked = conjugate_gradient(
    diag, [1.0] * 40, tolerance=1e-13, max_iterations=800, verify_residual=True
)
plain.true_residual_norm > 1e-13 * math.sqrt(40)  # True
checked.true_residual_norm <= 1e-13 * math.sqrt(40)  # True
(plain.iterations, checked.iterations)  # (195, 196)
```

## 23. The oracle registry and what it certifies

`docs/oracle-registry.json` lists every reference the engineering checks
compare against: the acceptance fixtures `AF-01` to `AF-15` and seven stored-data
fixtures (the distribution tail records, the quantized tail records, the batch
Gaussian records, the R parity file, and the stochastic calibration,
sequential stopping and trace and log-determinant records). Each entry names the estimand, the type of
reference (exact or closed form, arbitrary precision, published reference,
external library, statistical, metamorphic), the producer, the consumer tests,
the stored data files with their SHA-256, the tolerance as the consumer writes
it, what the producer imports, and the ADR. Where the code does not show a
value, the entry says `not recorded`; no fixture is tagged as a published
reference, because nothing in the code records how much of a source was read.

The registry is built by `tools/generate_oracle_registry.py` from a
hand-written table (`tools/oracle_registry_metadata.py`) and from facts read in
the repository. `tests/test_oracle_registry.py` fails on an unknown fixture ID
used by a consumer, a registered fixture with no consumer, a duplicate ID, a
data file whose digest differs from the registry (the message quotes the
regeneration command), a producer that imports `probstat` where the registry
says it does not (read from the syntax tree, following imports of repository
modules, not from text), a producer that imports an unlisted third-party
module, a tolerance or evidence text that has gone from its file, and a stored JSON file that is
neither registered nor excused. The digest is that of the bytes after `CRLF`
becomes `LF`, as in the release evidence manifest, so Windows and Linux
checkouts agree. A reference refresh is explicit: `--write` refuses to change a
digest without `--reason`, and the registry then keeps the previous digest.

The [coverage matrix](../oracle-coverage.md) is generated from the registry:
oracle types against packages, and for each fixture the axes E1 to E4 of the
certification ladder. An axis appears only when a tag shows it (the evidence
for a tag is matched inside the named test function); a check that is
skipped without NumPy or SciPy gives the axis with a `*`, and a Monte Carlo
window around one fixed seed gives no E4. The matrix is a list of what is
checked against what; it does not rank fixtures and does not certify a method.

To register a new benchmark or data file: if a test compares code with it as
an expected value, add an entry to `DATA_ENTRIES` in
`tools/oracle_registry_metadata.py` (type tags, producer with
`allowed_third_party`, consumer file with the text that shows it reads the
file, the data file with the counts and environment keys, the tolerance text and
the regeneration command); if not, add a line with the reason to
`UNREGISTERED_DATA_FILES`. Then run `python tools/generate_oracle_registry.py
--write`. A new test named `test_af_NN_*` for an existing fixture needs only the
`--write` run. The failure messages name the table and the command.

Three known scientific defects are installed in memory and the matched existing
tests must fail: the log-determinant omitted, the sign of an adjoint flipped
(an implicit-solve adjoint and a vector-Jacobian product), and a shared
covariance diagonalized (dense and structured). All five variants were caught,
each with a clean control run. The defects are applied with `unittest.mock`;
the source is never edited. Their outcome is stored in the registry.

```python
import importlib.util
import json
from pathlib import Path

import probstat

root = Path(probstat.__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "generate_oracle_registry", root / "tools" / "generate_oracle_registry.py"
)
oracles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracles)
registry = json.loads((root / "docs" / "oracle-registry.json").read_text(encoding="utf-8"))
entries = {e["id"]: e for e in registry["entries"]}
len(entries)  # 22
entries["AF-05"]["evidence_axes"]  # ['E1', 'E2', 'E3*']
entries["AF-14"]["evidence_axes"]  # ['E1']
entries["CALIB-SC-01"]["evidence_axes"]  # ['E4']
entries["TAIL-DIST-01"]["data_files"][0]["counts"]  # {'records': 3278}
entries["RPARITY-01"]["data_files"][0]["counts"]["cases"]  # 155
entries["AF-01"]["producer"]["imports_probstat"]  # False
entries["AF-07"]["producer"]["imports_probstat"]  # True
len(entries["TAIL-DIST-01"]["data_files"][0]["sha256_lf"])  # 64
oracles.import_scan(root / "tests" / "engineering_oracles.py")["imports_probstat"]  # False
[m["key"] for m in registry["mutation_checks"] if m["caught"]][:2]  # ['omit-logdet', 'flip-implicit-adjoint']
oracles.validate(registry, root)  # []
```

## Common pitfalls

- `linalg.cholesky`, `solve_spd` and the dense backends read only the lower
  triangle unless `symmetry_tolerance` is given. The matrix `[[4, 1], [2, 3]]`
  is factored as `[[4, 2], [2, 3]]` without an error, and `log_det_spd`
  (which has no symmetry check) returns ln 8 for it. `DenseCovariance`,
  `MultivariateNormal` and `symmetrize` refuse it. The tolerance is relative
  to the largest entry, not to each pair; `symmetry_tolerance=0.0` demands
  exact symmetry.
- `solve_many` is not faster than `solve` for a single column. On the NumPy
  backend it was slower at n = 32, 128 and 512 (median ratios 0.56, 0.52 and
  0.51, each interval excluding 1) and not distinguishable at n = 2048. Its
  gain is on the NumPy backend with many columns: 10 to 12 times at 32
  columns on one machine. On the reference backend no gain over a loop of
  `solve` calls was shown.
- `scaled_residual` takes the matrix that was factorized, without the jitter;
  the factorization adds its recorded shift itself.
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
- Never compute an upper-tail probability as `1 - cdf(x)`: it is exactly zero
  for tail masses below about 1e-16, while `sf(x)` keeps its digits.
- A zero from `pdf`, `cdf` or `sf` may be underflow, not an exact zero. Do
  not take the logarithm of `cdf` or `sf` yourself in a far tail; ask the law
  for `log_cdf` or `log_sf` (section 11). Check the gaps listed there.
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
- The RK4 adjoint differentiates the discrete objective. It therefore matches
  a finite difference of the same discrete objective, with an error that
  shrinks like the square of the difference step. It does not match a
  derivative of the exact continuous solution; the two differ by the global
  error of the method.
- A right-hand side that calls `math.exp` (or any `math` function) on its
  arguments cannot be traced by the tape. `rk4_adjoint_gradient` refuses it
  with `AutodiffUnsupportedError`; write it with `admath` or pass both `vjp_y`
  and `vjp_theta`. A `vjp_y` that forgets the transpose gives a wrong gradient
  with no error. Check it with the dot-product identity.
- A matching hash is integrity, not authenticity, and the manifest holds only
  what was declared. Units are compared with the file's units row but never
  converted. `0` and `0.0` are values, not missing cells, unless that text is
  listed in the column's `missing_tokens`.
- The text-format settings (delimiter, decimal mark, id column) are not part
  of the manifest. When derived data depend on them, pass
  `parse_format=CsvFormat(...).as_dict()` to `derived_cache_key`.
- Register the split before any fit and never edit it. `with_split` returns a
  new manifest with a new digest, and a unit that is not in the declaration
  makes `assign_rows` refuse. `order_free_digest` identifies rows by their id,
  so a file without an `id_column` (rows numbered `row-<n>` in file order)
  cannot be compared across row orders.
- Pushing `exp(l)` instead of `l` defeats the log-weight accumulator: a weight
  of `exp(800)` is already `inf` before it arrives. Push the log-weight, or use
  `push_weight` only for weights that fit in a double.
- `nonfinite="count"` hides nothing in the object, but it can hide something
  in a report, because the result describes the finite sub-stream. Print the
  accumulator, whose representation names the excluded count, or call
  `require_no_exclusions()` before quoting a number.
- `batch_log_pdf` uses the factor the law was built with. A law constructed
  under the Python backend stays on it even inside `use_backend("numpy")`, so
  build the law inside the block to get the NumPy sweep.
- Rebuilding `MultivariateNormal(mean, covariance)` for every point pays one
  factorization per point. Build it once and pass the points to
  `batch_log_pdf`.
- An overflow is not always `-inf`. One huge component whose square overflows
  gives `-inf`. Finite squares whose sum overflows make `math.fsum` raise
  `OverflowError`. An overflow inside the forward solve gives `nan`. `log_pdf`
  behaves the same way.
- Holding the filter covariance fixed while differentiating the innovations
  is wrong: `S_t` and the gain depend on the parameters. The score of
  section 15 is the gradient of the number the filter returns, so it agrees
  with central differences of `log_likelihood` (the error shrinks like the
  square of the step) and with the exact derivative of the stacked Gaussian.
- A model function that calls `math.exp` (or any `math` function) cannot take
  dual numbers and raises `AutodiffUnsupportedError`. Write it with `admath`,
  or give hand-written derivatives. An overflow in the log-density is refused
  with the step number, as an overflow; the model validation already excludes
  an indefinite `R`, `Q` or `P_0`.
- Looking at a fixed-sample 95 percent interval after every batch and
  stopping when it is narrow enough does not guarantee 95 percent coverage; in
  the benchmark of section 19 it fell below in three of four cases. Use
  `design.sequential_bounded_mean` (draws in declared bounds, a wider interval,
  more draws), or fix the sample size from an independent pilot.
- `sequential_bounded_mean` assumes independent draws with a common mean. An
  MCMC chain is not covered and is not detected; only an empty sequence
  raises.
- `sequential_bounded_mean` re-evaluates the sequence on all draws at every
  look, so a small `batch_size` with a large `max_samples` costs time
  quadratic in the number of looks: 1000 runs of about 1300 draws in batches
  of 20 took 190 s. A relative goal never ends before `max_samples` when the
  sample mean is zero.
- A retry reruns the whole task body from the original stream, so its side
  effects (files written, counters, network calls) happen again. The default
  `retry_on=(OSError,)` does not retry a `ValueError` or `TypeError`; declare
  only exceptions that are really transient. In process mode the classes in
  `retry_on` must be picklable.
- `recover_temp=True` adopts a complete `.tmp` file when the manifest is
  missing, and a stale `.tmp` left by an older run can be adopted too. Use it
  only for a run you are recovering, and delete the manifest and its `.tmp`
  files to restart from scratch.
- `BlockRunCancelled` is an exception on purpose: a cancelled run has no
  total. Catch it, read `finished` and `unfinished`, and rerun with the same
  `checkpoint` and `config_digest` to complete it. In a thread or process pool
  the blocks already submitted when the request was noticed still finish, so
  more blocks can be finished than the one at which you cancelled.
- In process mode with the default `retries=0`, an exception that cannot be
  pickled still surfaces as a pickling error or a broken pool, as before
  ADR-0359. Pass `retries` to get the worker-side classification.
- `d_mu` and `d_sigma` of `log_bin_mass` are derivatives of the log mass;
  multiply by the mass for the derivative of the probability, and do not
  differentiate the integer code. For a bin whose edges are symmetric about
  `mu`, `d_mu` crosses zero, so a relative error there means little.
- A censored and a truncated likelihood of the same interval differ by the log
  probability of the selection window. A log-likelihood that mixes exact
  readings (densities) with intervals (probabilities) compares models for the
  same data only.
- The quantizer routes keep the old values bit for bit outside the repaired
  regimes, so just outside them they are not a few ulp off: the absolute log
  mass error is 2.2e-13 at a nearer edge of 10 standard deviations, 2.6e-12 at
  20 and 7.7e-12 at 24, and the score is 4.0e-13 off relative at 9.
- `Quantizer(step=1e-3).code_probabilities` takes about 2.2 times as long as
  before ADR-0357 (0.55 s against 0.24 s on one machine), because about 48000
  of its 78000 codes fall in the repaired regimes.
- The signature snapshot guards how a name is called, not what it returns.
  Methods of public classes, dataclass fields, return annotations and a float
  default that changes below ten significant digits are not compared, so a
  behaviour change behind an unchanged signature still needs its own test.
- Names of experimental packages and modules are in the signature snapshot
  but are not compared. A promotion to provisional or stable is a difference
  and needs a regenerated file in the same commit.
- A benchmark digest taken on Windows differs from the same file's digest on
  Linux when `core.autocrlf` rewrites line endings. Compare `sha256_lf` across
  platforms, and `sha256` only within one checkout.
- The bound of `qoi_low_rank_covariance` needs the retained pairs to be the
  leading eigenpairs. Small residuals do not show that: Lanczos can miss a
  repeated eigenvalue, and the bound is then exceeded.
- `DiagonalCovariance` takes variances, not standard deviations. A standard
  deviation in its place changes the noise and therefore the QoI variances.
- The standard error of `stochastic_lanczos_logdet` is the sampling error of
  the probe mean. It does not contain the Lanczos truncation: on an
  ill-conditioned operator with few steps the interval `estimate +/- 2 SE`
  can miss the exact value in most replicates (Laplacian, `n = 1000`, 20
  steps: coverage 0.08 at 64 probes). Read `truncation_indicator`, raise
  `steps`, and treat a large indicator as a warning, not as a bound.
- A recursive-residual stopping test can declare `"residual_tolerance"` while
  the true residual `b - M x` is above the tolerance (condition number near
  `1e8` and tolerance `1e-13`). Use `verify_residual=True` when the answer is
  used downstream; a `"stagnation"` stop is a heuristic signal that the
  tolerance may be below the attainable accuracy.
- A tag in the registry is a claim about what the consumer compares. A stored
  SciPy value that no test compares is not an external-library oracle, and a
  Monte Carlo check that calls no library function is not a check of the
  library; the registry test requires evidence text for every tag after the
  first.
- After an intended refresh of a stored data file, regenerate it with the
  command in its entry, then run
  `python tools/generate_oracle_registry.py --write --reason "<why>"`; the
  digest history keeps the previous value. Run `--write` also after adding a
  fixture, a test or a stored benchmark file, so the stored facts and the
  matrix stay current.
