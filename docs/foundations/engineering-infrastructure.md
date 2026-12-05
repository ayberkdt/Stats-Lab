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
from uncertis import uq
from uncertis.engineering import aerospace
from uncertis.measurement import design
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
from uncertis.numerics import (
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
from uncertis.numerics import (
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

from uncertis.numerics import rk4_event_sensitivity, rk4_state_sensitivity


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
probability is zero. `stats.inference.clopper_pearson_bound` gives the exact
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
from uncertis.stats.inference import clopper_pearson_bound, clopper_pearson_interval
from uncertis.uq.monte_carlo import (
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
from uncertis.uq import (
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

`numerics.linalg.scaled_residual` reports how well a computed solution solves its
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
from uncertis.numerics.linalg import PythonBackend, cholesky, lu_solve, scaled_residual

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
not import `uncertis`, and SciPy's value is stored beside each record as a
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

from uncertis.stats.distributions import Binomial, Exponential, Normal, Poisson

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
`core.run_blocks` runs `task(block_index, stream)` serially, on threads
or in a spawn-context process pool. It returns the results in block order and
can reduce them with a fixed pairwise tree (`merge_tree`).

With a `checkpoint` path, each finished block is written to a manifest that is
replaced atomically, and a later call with the same seed, sizes and
`config_digest` runs only the missing blocks. Results must then be plain finite
JSON data. A block that raises stops the run with `BlockExecutionError` naming
the block.

```python
from uncertis.core import block_ranges, block_seed, merge_tree, run_blocks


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
from uncertis.stats.inference import wilson_score_interval
from uncertis.methodlab import interval_verdict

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

from uncertis.stats.distributions import (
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
function with a shape below about 1e-8 lost digits before the threshold was
reached: `Beta(1e-20, 1).sf(0.1)` returned 1.1e-16 where the exact value is
2.3e-20. Section 24 repairs this case for a unit second shape; a tiny shape
paired with any other shape is still open. At very large parameters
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
from uncertis.numerics import rk4_adjoint_gradient, rk4_state_sensitivity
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
by `core.merge_tree`.

By default every streaming moment accumulator refuses a NaN or an infinity.
`nonfinite="count"` excludes such a value, counts it and shows the count in
the representation of `RunningMoments`, `WeightedRunningMoments` and the
log-weight accumulator; `observed_count` gives the number of values offered.
An estimate built that way describes the finite part of the stream only.
`require_no_exclusions()` turns any exclusion into an error.

```python
import math
from uncertis.stats.descriptive import LogWeightAccumulator, RunningMoments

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

from uncertis.measurement import (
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
from uncertis.inverse.filtering import StateSpaceObservationModel, dual_matrix_derivatives
from uncertis.numerics import admath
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

from uncertis.measurement.design import (
    censored_log_likelihood, code_log_bin_mass, log_bin_mass, truncated_log_likelihood,
)
from uncertis.measurement import Quantizer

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
digits. `measurement.design.quantized_score` and `measurement.Quantizer.log_likelihood` and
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
from uncertis.stats.multivariate import MultivariateNormal, batch_log_pdf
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
- There is no delay between attempts, and a block that hangs is not stopped
  unless you pass `timeout` in process mode (section 33). Retrying a task with
  side effects repeats them.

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

from uncertis.core import BlockRunCancelled, CancelToken, checkpoint_status, run_blocks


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

Timeouts that stop a stuck process worker are in section 33. Not covered:
cluster submission, MPI and a Slurm template.

## 19. Stopping a Monte Carlo run without losing coverage

A 95 percent interval covers the mean 95 percent of the time at a sample size
fixed before the data. A run that looks after every batch and stops at the
first interval that is narrow enough lets the data choose the sample size, and
the coverage of its final interval is then not guaranteed. (A classical result
gives the nominal level only asymptotically as the goal shrinks; classical,
not read.)

`measurement.design.sequential_bounded_mean` stops on a confidence sequence instead: an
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
from uncertis.measurement.design import sequential_bounded_mean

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
certification. A file checked out on Windows with the git setting `core.autocrlf=true` has other
bytes than on Linux, so each benchmark file carries a second digest taken
after `CRLF` becomes `LF`.

```python
import copy
import importlib.util
import json
from pathlib import Path

import uncertis

root = Path(uncertis.__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, root / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


signatures = load("generate_api_signatures")
evidence = load("release_evidence")
text = (root / "docs" / "api-signatures.json").read_text(encoding="utf-8")
committed = json.loads(text)
committed["modules"]["uncertis.stats.descriptive"]["variance"]["signature"]  # (values, *, ddof=0)
committed["public_names"] > 6000  # True
signatures.render_default(0.6826894921370857)  # 0.6826894921
signatures.render_default(0.6826894921370857) == signatures.render_default(0.6826894921370859)  # True
changed = copy.deepcopy(committed)
changed["modules"]["uncertis.stats.descriptive"]["variance"]["signature"] = "(values, *, ddof=1)"
problems = signatures.compare_snapshots(committed, changed)
len(problems)  # 1
problems[0].split(" changed from ")[0]  # uncertis.stats.descriptive.variance (stable)
del changed["modules"]["uncertis.stats.descriptive"]["variance"]
signatures.compare_snapshots(committed, changed)[0].split(". ")[0]  # uncertis.stats.descriptive.variance (stable) is no longer exported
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
  `numerics.linalg.adjoint_test`.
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
from uncertis import inverse
from uncertis.numerics import linalg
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
`stochastic_lanczos_logdet` (module `numerics.linalg.stochastic_quadrature`,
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

from uncertis.numerics.linalg import (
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

`docs/oracle-registry.json` lists the references the engineering checks
compare against under `entries`: the acceptance fixtures `AF-01` to `AF-15` and
ten stored-data fixtures (the distribution tail records, the quantized tail
records, the dithered tail records, the batch Gaussian records, the R parity file, and the stochastic calibration,
sequential stopping, trace and log-determinant, MCMC and multilevel, and adaptive
importance sampling calibration records). Each entry names the estimand, the type of
reference (exact or closed form, arbitrary precision, published reference,
external library, statistical, metamorphic), the producer, the consumer tests,
the stored data files with their SHA-256, the tolerance as the consumer writes
it, what the producer imports, and the ADR. The 128 `FX-`
measurement fixtures are listed under `measurement_fixtures` (section 35). Where
the code does not show a value, the entry says `not recorded`; no entry under
`entries` is tagged as a published reference, because nothing in the code
records how much of a source was read. The measurement fixtures carry a
reference kind copied from their catalogue, 65 of them `published_example`; the
registry does not check that class against the source.

The registry is built by `tools/generate_oracle_registry.py` from a
hand-written table (`tools/oracle_registry_metadata.py`) and from facts read in
the repository. `tests/test_oracle_registry.py` fails on an unknown fixture ID
used by a consumer, a registered fixture with no consumer, a duplicate ID, a
data file whose digest differs from the registry (the message quotes the
regeneration command), a producer that imports `uncertis` where the registry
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

Eight defects are installed in memory and the matched existing tests must fail.
Five are in the engineering code: the log-determinant omitted, the sign of an
adjoint flipped (an implicit-solve adjoint and a vector-Jacobian product), and a
shared covariance diagonalized (dense and structured). Three are in measurement
fixtures: a doubled Welch-Satterthwaite degrees of freedom, a Type A uncertainty
without the square root, and a swapped weighted-kappa scheme. All eight were
caught, each with a clean control run. The defects are applied with `unittest.mock`;
the source is never edited. Their outcome is stored in the registry.

```python
import importlib.util
import json
from pathlib import Path

import uncertis

root = Path(uncertis.__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "generate_oracle_registry", root / "tools" / "generate_oracle_registry.py"
)
oracles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracles)
registry = json.loads((root / "docs" / "oracle-registry.json").read_text(encoding="utf-8"))
entries = {e["id"]: e for e in registry["entries"]}
len(entries)  # 25
entries["AF-05"]["evidence_axes"]  # ['E1', 'E2', 'E3*']
entries["AF-14"]["evidence_axes"]  # ['E1']
entries["CALIB-SC-01"]["evidence_axes"]  # ['E4']
entries["TAIL-DIST-01"]["data_files"][0]["counts"]  # {'records': 3278}
entries["RPARITY-01"]["data_files"][0]["counts"]["cases"]  # 155
entries["AF-01"]["producer"]["imports_uncertis"]  # False
entries["AF-07"]["producer"]["imports_uncertis"]  # True
len(entries["TAIL-DIST-01"]["data_files"][0]["sha256_lf"])  # 64
oracles.import_scan(root / "tests" / "engineering_oracles.py")["imports_uncertis"]  # False
[m["key"] for m in registry["mutation_checks"] if m["caught"]][:2]  # ['omit-logdet', 'flip-implicit-adjoint']
oracles.validate(registry, root)  # []
```

## 24. Five recorded defects and their repairs

Five rows of the findings table were repaired or settled. A tail of
`Beta(a, 1)` or `Beta(1, b)` for a tiny shape is now computed from its closed
form `-expm1(s log b)` where the reflected continued fraction would subtract two
numbers near one; other shapes and points return the same doubles as before.
A CUSUM or EWMA delay under AR(1) readings raises `ValueError` when the
discretised system gives a run length below one (the exact value is at least
one), instead of returning a negative number; this is a necessary check, so a
grid that passes it still needs a refinement sweep. It is wider than a check
for negative results: a default-grid call with strong autocorrelation or a
large limit that returned an unconverged value now raises too. The standardization helper behind `Normal`
returns the signed infinity with a zero remainder when `(x - mu) / sigma`
overflows, so `Normal` with a tiny scale gives the limiting probabilities rather
than NaN. `design_information` still refuses zero repeats while
`calibration_information_gain` returns zero for zero readings: both are
documented and tested, the first has no corrected mean to describe and the
second is the limit of the gain; for `n >= 1` they agree. The module docstring
of `numerics/linalg/krylov.py` now carries the stable label of its registry entry.

```python
from uncertis.measurement import design
from uncertis.stats.distributions import Beta, Normal
from uncertis.measurement.quality_control.monitor_delay_ar1 import cusum_arl_ar1

def refused(**grid):
    try:
        cusum_arl_ar1(0.5, 12.0, phi=0.3, **grid)
    except ValueError:
        return True
    return False

model = design.SharedNuisanceModel(1.0, 1.0, 0.25, 0.25)
Beta(1e-20, 1.0).sf(0.1)  # 2.30259e-20
Beta(1.0, 1e-20).cdf(0.9)  # 2.30259e-20
abs(Beta(1e-20, 1.0).isf(Beta(1e-20, 1.0).sf(0.1)) - 0.1) < 1e-12  # True
Beta(2.0, 1.0).sf(0.1)  # 0.99
refused(n_states=2, n_z=2, quad=8)  # True
cusum_arl_ar1(0.5, 12.0, phi=0.3, n_states=26, n_z=6, quad=12) > 5e3  # True
Normal(0.0, 1e-300).cdf(1e300)  # 1.0
Normal(0.0, 1e-300).log_sf(-1e300)  # 0.0
design.calibration_information_gain(1.0, 0.25, 1.0, 0, 0.25, 2)  # 0.0
abs(design.design_information(model, 1, 2).information_gain - design.calibration_information_gain(1.0, 0.25, 1.0, 1, 0.25, 2)) < 1e-12  # True
```

## 25. Saving, merging and resuming streaming accumulators

A long study keeps its summaries in accumulators that merge: the count, the
mean and the central sums of `RunningMoments`, the co-moments of
`RunningCovariance`, the weighted sums, the exceedance counts, the log-weight
sums, and now the exact minimum and maximum and a counter of model calls.
Two accumulators over disjoint chunks combine into the accumulator of the
whole stream, so the blocks of `run_blocks` can be summarized apart and merged
in any order. `RunningMoments.minimum` and `.maximum` are observations, not
estimates: the merge takes `min` and `max`, so any split gives the same bits.
An empty accumulator has no extremes and says so; an excluded NaN or infinity
(`nonfinite="count"`) never enters them.

`ModelCallCounter` records every call of a model in exactly one place: a
success (a finite real result), a failure of a class you declared, a failure of
any other class (the bucket `undeclared`), or a non-finite result. Its
`evaluate` method runs the model and counts an exception even when you swallow
it later, so a failed sample cannot be omitted without leaving a trace. The
counts add exactly under `merge`. The counter says how many calls failed; it
does not say that leaving them out is harmless, and an estimate computed from
the successes describes the successful sub-population.

Every mergeable accumulator writes its state with `to_state()` as plain JSON
data and reads it with `from_state(state)`; there is no pickle. Floats are
written as the exact text of `float.hex`, so a restored accumulator has the
bits of the saved one, and updating it gives the bits of an accumulator that
was never saved. `from_state` refuses a state of the wrong type, version or
shape, and a state that pushes and merges cannot produce (for example a
negative count, a centred second moment below zero, a minimum above the first
observation, a count above 2**63, a negative zero where only +0.0 occurs); the
message names the field. A sum that overflowed (`RunningMoments([1e80, -1e80,
3.0])` has an infinite fourth sum) is written as `"inf"` or `"nan"` and
restores as such. A pickle written before the extremes existed still loads,
but its extremes are unknown and stay unknown; the other direction does not
work: a pickle written by this version cannot be read by an earlier one. The state is not a
signature: it has no checksum, and a hand-edited state that passes every
check is accepted.

A block of `run_blocks` can return its states. After a cancelled run, the
resumed run reads the finished blocks back from the checkpoint and the merged
totals equal those of an uninterrupted run bit for bit. Not covered: states of
`P2Quantile` and `ReservoirSampler`, HDF5 or Parquet adapters, and exact
streaming quantiles.

```python
import json
import random
import tempfile
from pathlib import Path

from uncertis.core import BlockRunCancelled, checkpoint_status, run_blocks
from uncertis.stats.descriptive import AccumulatorStateError, ModelCallCounter, RunningMoments


def block(index, stream):
    rng = stream.generator()
    moments = RunningMoments()
    calls = ModelCallCounter(("ValueError",))
    for _ in range(100):
        u = rng.random()
        value = calls.evaluate(model, u, catch=(ValueError,))
        if value is not None:
            moments.push(value)
    return {"moments": moments.to_state(), "calls": calls.to_state()}


def model(u):
    if u > 0.9:
        raise ValueError("model did not converge")
    return 5.0 * u - 1.0


def combine(left, right):
    return {
        "moments": RunningMoments.from_state(left["moments"])
        .merge(RunningMoments.from_state(right["moments"]))
        .to_state(),
        "calls": ModelCallCounter.from_state(left["calls"])
        .merge(ModelCallCounter.from_state(right["calls"]))
        .to_state(),
    }


rng = random.Random(2026)
data = [10.0 * rng.random() - 5.0 for _ in range(1000)]
first, second = RunningMoments(data[:600]), RunningMoments(data[600:])
whole = first.merge(second)
def refusal(state):
    try:
        RunningMoments.from_state(state)
    except AccumulatorStateError as error:
        return str(error)


whole.count  # 1000
whole.minimum  # -4.99786
whole.maximum  # 4.99656
whole.minimum == min(data)  # True
whole.maximum == max(data)  # True
saved = json.dumps(first.to_state())
restored = RunningMoments.from_state(json.loads(saved))
restored.extend(data[600:])
restored.to_state() == RunningMoments(data).to_state()  # True
first.to_state()["minimum"]  # '-0x1.3fdcf17be6cdap+2'
refusal({**json.loads(saved), "count": -1})  # "state['count'] must be at least 0, got -1"
refusal({**json.loads(saved), "m2": "1.5"}).endswith("got '1.5'")  # True
reference = run_blocks(block, 6, root_seed=7, combine=combine)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "run.json"

    def stop():
        return path.exists() and len(checkpoint_status(path).finished) >= 3

    try:
        run_blocks(block, 6, root_seed=7, checkpoint=path, config_digest="v1", cancel=stop)
    except BlockRunCancelled as stopped:
        done = stopped.finished
    resumed = run_blocks(block, 6, root_seed=7, checkpoint=path, config_digest="v1", combine=combine)
done  # (0, 1, 2)
resumed.resumed  # (0, 1, 2)
resumed.reduced == reference.reduced  # True
calls = ModelCallCounter.from_state(resumed.reduced["calls"])
calls.calls  # 600
calls.failure_counts  # {'ValueError': 70, 'undeclared': 0}
calls.successes  # 530
total = RunningMoments.from_state(resumed.reduced["moments"])
total.count == calls.successes  # True
```

## 26. Preconditioned solves and the trace term of the Gaussian information

`conjugate_gradient` takes an optional `preconditioner`, an SPD operator `P`
that approximates the inverse of the system operator and is applied to a
residual. The stopping test stays on the recursive unpreconditioned residual
`||r|| <= tol ||b||`, so the tolerance means the same with and without `P`;
`verify_residual` keeps its meaning. `jacobi_preconditioner` takes the diagonal
of the system (from the caller, or from an operator that exposes it) and
`block_jacobi_preconditioner` takes dense diagonal blocks; both refuse a
non-positive diagonal entry or a block that is not symmetric positive definite,
and both carry a `setup_cost` of operation counts. A run with a preconditioner
returns a `PreconditionedKrylovResult`, which adds `preconditioner_applications`;
a call without one returns the plain `KrylovResult` unchanged. A residual product
`r'P r` that is not positive means that `P` is not positive definite: the run
stops with `"preconditioner_breakdown"` (or raises with `raise_on_breakdown`).
Jacobi helps when the spread of the diagonal causes the ill-conditioning; it does
nothing for a constant diagonal.

`minres` solves a symmetric system that may be indefinite, where CG breaks down at
the first non-positive curvature. It computes the minimum-residual iterate over
the Krylov space (derived here from the Lanczos recurrence; the published method
of that name was not read, so no equivalence of numerical behaviour is claimed);
the recursive residual estimate never increases, the true residual need not. It
returns the same `KrylovResult`. When the recursive test fires, the true residual
is computed and compared with `10 tol ||b||`; otherwise the stop reason is
`"true_residual_check"` and `converged` is false. It probes symmetry with two
products and refuses a visibly nonsymmetric operator (`check_operator_symmetry`);
the probe cannot certify symmetry. A singular operator with an inconsistent
right-hand side has no reliable stopping signal: `"breakdown"` is caught only
for an almost exactly vanishing rotation radius (an exactly diagonal singular
operator); a rotated one generally runs to the iteration cap with a growing
iterate and `converged` is false.

The second term of the Gaussian Fisher information, `1/2 tr(R^-1 R_i R^-1 R_j)`,
needs `R^-1`. `gaussian_fisher_trace_term` estimates it from operators of `R` and
`R_i` with Rademacher probes: per probe `z`, `u = R^-1 z`, `y_j = R^-1 R_j z` and
the sample `(R_i u)' y_j`, that is `p + 1` CG solves for `p` parameters. The
result has the standard error over the probes for every entry, the solve
counts and the operator counts. The estimate is symmetric in `i, j` by
construction; the difference of the two orderings has mean zero and is reported as
a diagnostic only: it is neither a test of derivative symmetry (symmetry of `R` and
`R_i` is probed up front) nor a reliable flag of unfinished solves
(`require_converged` is the guard). For a diagonal `R` and diagonal `R_i` the estimator is exact:
`R^-1 R_i R^-1 R_j` is then diagonal and `z_a^2 = 1`.
`matrix_free_gaussian_fisher_information` adds the mean term and returns the type of
the dense `gaussian_fisher_information`.

```python
import math

from uncertis.measurement.design import gaussian_fisher_information, gaussian_fisher_trace_term
from uncertis.numerics.linalg import (
    DenseOperator,
    DiagonalOperator,
    block_jacobi_preconditioner,
    conjugate_gradient,
    jacobi_preconditioner,
    minres,
)

n = 60
A = [[0.0] * n for _ in range(n)]
for i in range(n):
    A[i][i] = 2.0 + 1.0e6 ** (i / (n - 1))
    if i + 1 < n:
        A[i][i + 1] = A[i + 1][i] = -1.0
b = [1.0] * n
op = DenseOperator(A)
pre = jacobi_preconditioner([A[i][i] for i in range(n)])
plain = conjugate_gradient(op, b, tolerance=1e-10, max_iterations=2000)
fast = conjugate_gradient(op, b, tolerance=1e-10, max_iterations=2000, preconditioner=pre)
plain.iterations > 10 * fast.iterations  # True
fast.iterations < 20  # True
fast.preconditioner_applications == fast.iterations  # True
fast.counts.forward == fast.iterations + 2  # True
fast.stop_reason  # 'residual_tolerance'
fast.true_residual_norm < 1e-8 * math.sqrt(n)  # True
blocks = [[[4.0, 1.0], [1.0, 3.0]], [[2.0, -0.5, 0.0], [-0.5, 2.0, 0.5], [0.0, 0.5, 5.0]]]
block_jacobi_preconditioner(blocks).setup_cost.factor_terms  # 5
m = 8
T = [[0.0] * m for _ in range(m)]
for i in range(m):
    T[i][i] = (-1) ** i * (i + 1) / 2.0
    if i + 1 < m:
        T[i][i + 1] = T[i + 1][i] = 0.5
conjugate_gradient(DenseOperator(T), [1.0] * m).stop_reason  # 'breakdown'
sol = minres(DenseOperator(T), [1.0] * m, tolerance=1e-12)
sol.stop_reason  # 'residual_tolerance'
sol.iterations <= m + 2  # True
sol.counts.forward == sol.iterations + 5  # True
sol.true_residual_norm < 1e-10  # True
pts = [0.0, 0.3, 0.7, 1.1, 1.8, 2.0]
ell, s2, nug = 0.8, 2.0, 0.3
K = [[math.exp(-abs(x - y) / ell) for y in pts] for x in pts]
dK = [[abs(x - y) / ell**2 * K[i][j] for j, y in enumerate(pts)] for i, x in enumerate(pts)]
R = [[s2 * K[i][j] + (nug if i == j else 0.0) for j in range(6)] for i in range(6)]
dR = [K, [[s2 * v for v in row] for row in dK]]
dense = gaussian_fisher_information([[0.0] * 6, [0.0] * 6], R, dR).variance_term
est = gaussian_fisher_trace_term(DenseOperator(R), [DenseOperator(d) for d in dR], probes=400, seed=11, tolerance=1e-12)
round(dense[0][1], 6)  # -0.381529
round(est.variance_term[0][1], 6)  # -0.376208
round(est.standard_error[0][1] / 2, 7)  # 0.0170947
abs(est.variance_term[0][1] - dense[0][1]) < 4 * est.standard_error[0][1] / 2  # True
est.solves  # 1200
est.unconverged_solves  # 0
d = [2.0, 0.5, 4.0, 1.5]
exact = gaussian_fisher_trace_term(
    DiagonalOperator(d), [DiagonalOperator([1.0, 0.25, -2.0, 0.5])], probes=3, seed=1,
    preconditioner=jacobi_preconditioner(d),
)
exact.standard_error[0][0] < 1e-12  # True
```

## 27. Checking the uncertainty that MCMC and multilevel estimators report

A Monte Carlo standard error is a claim: `estimate +/- 2 SE` should contain the
exact value about 95.45 percent of the time. `benchmarks/mcmc_mlmc_calibration.py`
measures that claim on targets with a known mean, with a protocol written before the
recorded run and stored results under `benchmarks/results/`. For the posterior
mean of `adaptive_metropolis` (four chains, 1000 warm-up iterations, discarded
and not counted) the interval covered between 0.927 and 0.968 of 400 replicates in
12 cases (a normal, a correlated bivariate normal and a skewed gamma, 200, 1000 and
5000 draws per chain), and the spread of the estimates matched the reported MCSE
(ratio 0.92 to 1.05). One case, the gamma at 200 draws per chain, was below nominal
by the Wilson rule (0.927); 200-draw chains are also where split R-hat is above 1.01
in 69 to 96 percent of the runs. A sampler with a wrong acceptance rule or a
misspecified target has just as good an MCSE and a wrong mean: it fails the
coverage check (0.000 to 0.475). R-hat does not detect the misspecified target
and, at 5000 draws, neither control (at most 1.008); it separates the wrong-rule
sampler only at 200 and 1000 draws, because that chain also mixes worse. R-hat
tells whether chains agree, not whether they sample the right law. Simulation-based
calibration is the check that finds it without a known mean: the pooled rank test of
20 runs rejects both controls and does not reject the thinned library chain. Dependence
matters: the same chain without thinning (`ESS / L` 0.27) is rejected too.

For multilevel Monte Carlo the standard error of `multilevel_monte_carlo` is
about the finest-level mean `E[P_L]`, not the continuum limit. On Euler paths of
geometric Brownian motion the level means are `(1 + mu / 2^l)^(2^l)` exactly,
so both are known: the interval covered `E[P_L]` in 0.948 to 0.963 of the
replicates but the continuum limit in 0.000 to 0.542. Widening by
`rmse_estimate` restores coverage of the limit (0.983 to 1.000), but the
`bias_estimate` behind it is about twice the exact bias at these levels: the weak
rate fitted to the first levels is 0.5 to 0.7 and not the asymptotic 1.

The block below repeats the study in miniature with the public API (60
replicates; the stored benchmark uses 400).

```python
import math
from fractions import Fraction

from uncertis.stats.inference import (
    adaptive_metropolis,
    monte_carlo_standard_error,
    split_rhat,
    wilson_score_interval,
)
from uncertis.uq.monte_carlo import multilevel_monte_carlo


def gamma_density(rate):
    def log_density(x):
        return -math.inf if x[0] <= 0 else 2 * math.log(x[0]) - rate * x[0]

    return log_density


def replicate(seed, density, draws=500):
    result = adaptive_metropolis(
        density,
        [[0.5], [1.0], [3.0], [5.0]],
        draws=draws,
        warmup=500,
        chains=4,
        seed=seed,
        check_convergence=False,
    )
    columns = [chain.column(0) for chain in result.chains]
    mean = math.fsum(v for column in columns for v in column) / (4 * draws)
    return mean, monte_carlo_standard_error(columns), split_rhat(columns)


right = [replicate(seed, gamma_density(1.5)) for seed in range(100, 160)]
wrong = [replicate(seed, gamma_density(1.65)) for seed in range(100, 160)]
covered = sum(abs(m - 2.0) <= 2 * se for m, se, _ in right)
covered  # 59
wilson_score_interval(covered, 60).lower  # 0.911449
wilson_score_interval(covered, 60).upper  # 0.997052
sum(abs(m - 2.0) <= 2 * se for m, se, _ in wrong)  # 12
max(r for _, _, r in wrong) < 1.1  # True


def level_sampler(level, count, stream):
    generator = stream.generator()
    steps, mu, sigma = 2**level, 1.0, 0.5
    h = 1.0 / steps
    fine_out, coarse_out = [], []
    for _ in range(count):
        fine = coarse = 1.0
        pair = 0.0
        for k in range(steps):
            dw = math.sqrt(h) * generator.gauss(0.0, 1.0)
            fine *= 1.0 + mu * h + sigma * dw
            pair += dw
            if level > 0 and k % 2 == 1:
                coarse *= 1.0 + 2.0 * mu * h + sigma * pair
                pair = 0.0
        fine_out.append(fine)
        coarse_out.append(coarse if level > 0 else 0.0)
    return fine_out, coarse_out


finest = float((1 + Fraction(1, 8)) ** 8)
runs = [
    multilevel_monte_carlo(level_sampler, (500, 250, 125, 62), seed=s)
    for s in range(60)
]
finest  # 2.56578
math.e - finest  # 0.152497
sum(abs(r.estimate - finest) <= 2 * r.standard_error for r in runs)  # 54
sum(abs(r.estimate - math.e) <= 2 * r.standard_error for r in runs)  # 12
sum(abs(r.estimate - math.e) <= 2 * r.rmse_estimate for r in runs)  # 59
sorted(r.bias_estimate for r in runs)[30] / (math.e - finest)  # 2.37586
```

The block takes about 5 s. At 60 replicates the multilevel count 54 of 60 for
the finest-level mean has a Wilson upper limit of 0.953, below 0.9545, so the
protocol's own rule would refute this miniature: 60 replicates are too few to
judge coverage, and the stored run with 400 replicates gives 0.963 for the same
allocation.

## 28. Gradients through an event time in reverse mode

`rk4_event_sensitivity` differentiates the located event of the fixed-step RK4
flow in forward mode: it carries one sensitivity column per parameter, so its
cost grows with the parameter count. `rk4_event_adjoint_gradient` returns the
gradient of a scalar cost `phi(t*, x(t*), theta)` at the first crossing of an
event function from positive to non-positive by one reverse sweep, with a number
of right-hand-side evaluations and vector-Jacobian products that does not depend
on the number of parameters (the work of each product still grows with it, so
this is a statement about counts, not wall time).

What it differentiates must be said exactly: the located event of the discrete
flow. The grid, the step that holds the crossing, and the cubic Hermite
interpolant of that step are fixed, and `t*` is the root of the event function
on the interpolant, found by the same locator as the forward routine. The
gradient is the implicit-function derivative of the exact root of the event
equation on the cubic, evaluated at the located iterate (which agrees with the
root to rounding); it is not the derivative of the event time of the exact
flow; the two differ by the discretisation error of the method and
of the interpolant (third order in the step, because the time slope of a cubic
Hermite interpolant is third-order accurate). Besides the smooth sweep through
the steps before the event step, the gradient has a jump term: the cost depends
on `theta` through the event time, and the event time through the event
equation. Writing `r = g_t + g_x v` for the rate of the event function along
the interpolant and `mu = (phi_t + phi_x v) / r`, the cotangent of the event
state is `phi_x - mu g_x` and the explicit parameter term is
`phi_theta - mu g_theta`; the cotangent is pulled back through the Hermite
weights and the four stages of the event step into the checkpointed sweep of
`rk4_adjoint_gradient`.

A crossing that is not clearly transversal, a touch of zero without a crossing,
two crossings in one step and the absence of a crossing within `steps` steps
are refused, never reported as a zero gradient. A reset map is not provided
(the signature has no way to express one). `max_steps` is the horizon, as in
`rk4_event_sensitivity`, not an exact count. `checkpoint_interval` applies to the steps
before the event step and does not change a bit of the result.

```python
import math
from uncertis.numerics import rk4_event_adjoint_gradient, rk4_event_sensitivity
fall = lambda t, x, th: [x[1], -th[0]]
ground = lambda t, x, th: x[0]
decay = lambda t, x, th: [-th[0] * x[0]]
half = lambda t, x, th: x[0] - 0.5
r = rk4_event_adjoint_gradient(fall, ground, lambda t, x, th: t, [9.81, 20.0, 3.0], [20.0, 3.0], step=0.1, max_steps=100, initial_sensitivity=[[0, 1, 0], [0, 0, 1]])
r.event_time  # 2.34811
r.steps  # 24
r.gradient[0]  # -0.1376
r.gradient[1]  # 0.0499127
r.event_rate  # -20.035
d = math.sqrt(3.0**2 + 2*9.81*20.0)
(3.0 + d) / 9.81  # 2.34811
1.0 / d  # 0.0499127
r1 = rk4_event_adjoint_gradient(decay, half, lambda t, x, th: t, [2.0], [1.0], step=0.05, max_steps=100)
r4 = rk4_event_adjoint_gradient(decay, half, lambda t, x, th: t, [2.0], [1.0], step=0.05, max_steps=100, checkpoint_interval=4)
r4.gradient == r1.gradient  # True
(r1.checkpoints_stored, r4.checkpoints_stored)  # (6, 2)
r4.recomputed_steps  # 4
f = rk4_event_sensitivity(decay, half, [2.0], [1.0], step=0.05)
abs(r1.gradient[0] - f.time_sensitivity[0]) < 1e-10  # True
r1.gradient[0]  # -0.173287
-math.log(2.0) / 4.0  # -0.173287
w = rk4_event_adjoint_gradient(decay, half, lambda t, x, th: th[0] * t, [2.0], [1.0], step=0.05, max_steps=100)
abs(w.gradient[0]) < 1e-6  # True
abs(w.objective - math.log(2.0)) < 1e-5  # True
r1.rhs_evaluations, r1.vjp_evaluations  # (81, 30)
```

The falling body is a quadratic, which RK4 and the Hermite interpolant
reproduce, so its discrete event is the exact one. The decay event is not, and
`phi = theta t*` has the continuum gradient zero: the small value is the
discretisation error of the jump term, stated as a bound.

## 29. Time-varying models and controls in the state-space score

The matrices of a linear Gaussian state-space model often change with time: a
sensor whose gain drifts, a noise level that follows a schedule, a model with a
commanded input. `StateSpaceObservationModel` takes such an object as a
`PerStep`: either one entry per step, or a function of the parameter and the
step `k = 1, ..., T`. The transition `F`, the two covariances `Q` and `R`, the
observation matrix `H` and the control matrix `B` may each be one; the prior
`m_0`, `P_0` belongs to `x_0` and does not change. Known control inputs `u_k`
are passed to `log_likelihood`, `score` and `information` with the keyword
`controls`, one vector or `None` per step, as for `kalman_filter`. The score
and the information are exact for the model that is run: the covariance
recursion uses the matrices of step `k` at step `k`, and a control moves the
filter mean and the derivative of the filter mean by `B u` and `dB u`, not the
covariances. A parameter that enters only `B` therefore has information only
through a nonzero control. A model with no `PerStep` and no controls is evaluated as
before, number for number. The number of entries of a `PerStep` must equal
the number of readings, and a matrix of the wrong shape or an innovation
covariance that is not positive definite is refused with its step.

```python
from uncertis.inverse.filtering import PerStep, StateSpaceObservationModel

model = StateSpaceObservationModel(
    [[0.9]], [[0.1]], [[0.2]],
    PerStep(function=lambda th, k: [[th[0] * k]]),  # H_k = k * theta_0
    [0.0], [[1.0]], 2,
    control_matrix=lambda th: [[th[1]]],  # B = theta_1
)
theta = (0.5, 0.25)
record = [[0.4], [0.9], None, [1.9]]
controls = [[1.0], [0.0], None, [2.0]]
model.is_time_varying  # True
model.at(theta, 3).observation_matrix[0][0]  # 1.5
model.log_likelihood(theta, record, controls=controls)  # -2.50609
model.log_likelihood(theta, record)  # -2.82402
model.score(theta, record, controls=controls)  # (-2.70872, -0.559706)
model.information(theta, 4, (1, 2, 4), controls=controls)  # ((12.9932, 7.32567), (7.32567, 14.6513))
model.information(theta, 4, (1, 2, 4))  # ((9.33037, 0.0), (0.0, 0.0))
```

## 30. Choosing sensors for a few quantities of interest

When a decision rests on a handful of linear quantities `G x`, the object to
make small is the posterior covariance `G C_S G'` of those quantities, and the
question is which rows `S` of a forward operator `A` (candidate sensors) to
use. `greedy_goal_sensor_design` adds sensors one at a time: in every round it
scores `J(S + {j}) = sum_i w_i (G C_{S+j} G')_ii` for each remaining candidate
`j` and keeps the smallest. The scores come from `qoi_posterior_covariance`
(conjugate-gradient solves on `I + K'K`, no `n x n` array). With `u = G C_S a_j`
and `d = a_j' C_S a_j`, the Sherman-Morrison update gives
`G C_{S+j} G' = G C_S G' - u u'/(s_j^2 + d)`; one call per round with the
quantities `[G; remaining candidate rows]` returns the matrix and every `u` and
`d` in `q + |R|` solves instead of `q |R|` (no solve in the first round).
`method="recompute"` evaluates every `S + {j}` separately and is the reference
route. `A` may be an operator given only by its actions; the weights `w`
default to one.

The result reports the criterion path, the margin between the winner and the
runner-up of every round, the solve and application counts, and error bounds
of every computed `J`. They follow from the entry bound of the QoI covariance
and the measured true residuals of the solves (a posteriori, per candidate);
the a priori bound, from the tolerance alone, is `value_error_bound`. A round
is `resolved` when every other candidate exceeds the winner by more than the
sum of the two a posteriori bounds: then the winner is the exact minimiser
among the evaluated candidates. `resolved = False` means that the bounds do
not certify the choice, not that the values are inaccurate; the bounds
are conservative, because the solves end after at most `|S| + 1` iterations.
Exact ties go to the lowest index. A round whose best gain is not above its
bound adds no sensor and ends the run (`"no_resolved_gain"`), so the routine
can return fewer sensors than the budget where `greedy_linear_design` would
take any positive gain; the sweep that ended the run is the last entry of the
per-round fields.

Greedy selection is not optimal. In the example below the first sensor measures
the quantity directly (`J = 2` against the prior `4`), but two other rows,
each worse alone (`20/9`), give together `4/9` against `10/7` for the greedy
pair. `exhaustive_linear_design` finds the optimum when
the problem is small enough to form the posterior; the two second-round
candidates of the greedy run tie exactly, so that round is reported
unresolved. A sensor restriction of `A` still applies all of `A`, so the cost
per application does not depend on how many rows are selected; the cost of a
run is `q` solves for each remaining candidate in each round.

```python
from uncertis.measurement import design
a = [[1, 0], [-2, -2], [2, -2]]
eye = [[1, 0], [0, 1]]
r = design.greedy_goal_sensor_design(a, [1, 1, 1], prior_factor=eye, qoi=[[2, 0]], budget=2)
r.indices  # (0, 1)
r.initial_value  # 4.0
r.values  # (2.0, 1.42857)
r.resolved  # (True, False)
(r.step_evaluations, r.solves)  # ((3, 2), 3)
r.value_error_bound < 1e-6  # True
e = design.exhaustive_linear_design(a, [1, 1, 1], prior_covariance=eye, size=2, criterion="goal", goal=[[2, 0]])
e.indices  # (1, 2)
e.value  # 0.444444
r.values[-1] > e.value  # True
r.max_relative_residual < 1e-9  # True
A = [[3, 0, -2, 2, -2, -1], [-2, 3, 1, -2, 2, -2], [-2, 2, 2, 1, -2, 2], [0, 0, 1, -3, 0, -3], [-3, -3, -3, 1, -1, -2], [2, 2, 0, -1, 0, 3], [1, 0, -1, 1, -2, 2], [-3, -2, -2, 0, 1, 2]]
P = [[3, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, -1, 3, 0, 0], [0, 0, 0, -1, 1, 0], [0, 0, 0, 0, 0, 2]]
G = [[1, -1, -2, -2, -1, 0], [0, 2, 2, -1, -2, 0], [-1, 1, 0, 2, 2, -1]]
s = design.greedy_goal_sensor_design(A, [4, 1, 1, 2, 2, 4, 2, 1], prior_factor=P, qoi=G, budget=4, weights=[1, 2, 1])
s.indices  # (4, 3, 2, 7)
s.initial_value  # 108.0
s.values  # (68.4265, 48.3461, 32.6451, 20.0466)
(s.step_evaluations, s.solves)  # ((8, 7, 6, 5), 27)
s.resolved  # (True, True, True, True)
s.cg_iterations + 2 * s.solves == s.precision_applications  # True
```

The `(0, 1)` greedy pair against the `(1, 2)` optimum is exact: `2`, `10/7`
and `4/9` are the `Fraction` values of the test. On the six-state case the
exhaustive optimum for weights 1, 2, 1 is 15.5386 on `(2, 3, 5, 7)`, against
20.0466 for greedy; that value is not in the block because the exhaustive call
needs the dense prior covariance `P P'`. With `method="recompute"` the same run
takes 78 solves instead of 27.

## 31. Campaign data with a manifest and a provenance report

`ExperimentCampaign.ingest` takes CSV text, so the campaign record cannot say
which file the numbers came from. `ingest_manifest` takes a `DatasetManifest`
and a data directory instead. It refuses a manifest whose label is missing, a
file whose size or SHA-256 differs from the manifest, a file that changes
after the check (the bytes are hashed again when they are read), a column or
unit that does not fit the campaign, and a split that puts one unit in two
parts or leaves a unit of the data out. A refusal is recorded as a `blocked`
event and adds no observation. What passes goes through the unchanged
indication reader, and the `ingest` event also keeps the manifest, its digest,
the label, the file hash, the transformation steps, the rows per split part
and a derived-cache key. The raw-text route is untouched. The data report is
built from the campaign record alone: for every dataset its provenance,
label, split declaration and cache key, plus the analysis steps. It is a
record of what was done, not a validation, and a hash shows integrity, not
who produced the file. Simulated and analytic-benchmark data are never
reported as real data; asking for `claim="real_data"` raises
`DataClaimError` unless every batch is labelled `real_data`.

```python
import tempfile
from pathlib import Path

from uncertis.measurement import ColumnSpec, DatasetManifest, RawFile, SourceInfo, plan_unit_split
from uncertis.workflow import (
    ExperimentCampaign, campaign_data_report, campaign_data_report_markdown,
)

root = Path(tempfile.mkdtemp())
campaign = ExperimentCampaign("demo", objective={"target_u": 0.5}, seed=3, unit="K", reference_unit="K")
_ = campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.5,))
_ = campaign.register_protocol(approved_by="lab", description="demo")
plan = campaign.issue_plan((1.0, 2.0, 3.0), 2, validation_levels=(), cost_per_run=0.0)
lines = ["record_id,run_id,reference,indication,unit,day"]
for i, run in enumerate(sorted(plan["runs"], key=lambda r: r["run_id"])):
    lines.append(f"R{i},{run['run_id']},{run['level']},{2 * run['level'] + 1 + 0.1 * (i % 2):.1f},K,d{i % 3}")
_ = (root / "raw.csv").write_text("\n".join(lines) + "\n", newline="")
columns = (ColumnSpec("record_id", "text"), ColumnSpec("run_id", "text"),
           ColumnSpec("reference", "float", "K"), ColumnSpec("indication", "float", "K", ("",)),
           ColumnSpec("unit", "text"), ColumnSpec("day", "text"))
split = plan_unit_split("by-day", ("d0", "d1", "d2"), {"fit": 0.7, "check": 0.3}, unit_column="day", root_seed=5)
manifest = DatasetManifest("demo-data", "simulated", SourceInfo(), "synthetic, no restriction",
                           (RawFile.from_file(root, "raw.csv"),), "probstat.measurement.dataset_csv", "1", "1",
                           columns).with_split(split)
schema = ("record_id", "run_id", "reference", "indication", "unit")
summary = campaign.ingest_manifest(manifest, root, plan_id="P1", schema=schema)
report = campaign_data_report(campaign)

summary["dataset"]["label"]  # simulated
summary["dataset"]["manifest_digest"] == manifest.digest()  # True
summary["dataset"]["split_row_counts"]  # {'by-day': {'fit': 4, 'check': 2}}
(report["overall_label"], report["real_data_claim"]["allowed"])  # ('simulated', False)
report["real_data_claim"]["reasons"]  # ['batch B1 is labelled simulated']
report["datasets"][0]["derived_cache_keys"]["B1"] == summary["dataset"]["derived_cache_key"]  # True
[s["kind"] for s in report["analysis_steps"]]  # ['feasibility', 'protocol', 'plan', 'ingest']
campaign_data_report_markdown(report).splitlines()[0]  # # Campaign data report: demo
```

Not covered: other file formats (only commas, a decimal point and no units row
can be replayed from the record), compressed files, downloads, unit and time
conversion, authenticity of the source.

## 32. One interface for gradients

The library reaches a gradient by several routes: forward mode, reverse mode,
the derivative products, finite differences, a gradient you write by hand and
the adjoint sweeps through an ODE flow. They return different records, and
only the evaluator remembers which method ran. A `GradientProvider` is the one
shape they can all take: `value_and_grad(x)` returns a `GradientResult` with
the value, the gradient (the evaluator adapter returns `None` when the value is
not finite; the product adapters do not test it, so check finiteness
yourself), the method that actually ran (`"forward"`, `"reverse"`, `"adjoint"`, `"finite-difference"` or
`"analytic"`), whether the result is exact, the declared difference step of an
approximation, and the work done. The work fields are counted per route and are
not comparable between routes: for the evaluator and the products they are
calls of your function and reverse sweeps; for the RK4 adjoints they are the
plain right-hand-side and cost (or event) evaluations, without the taped
right-hand-side calls inside the vector-Jacobian products, and one sweep in
time. Value work and gradient work are not reported separately. After
an `"auto"` evaluator falls back, `requested` and `fallback_reason` say what
was asked and why the method changed. The adapters wrap the existing routes
unchanged, so their numbers are those of the route, bit for bit.

"Exact" means the derivative of the program that was run, up to rounding. For
an analytic gradient it is your claim, which the library cannot check, and
`exact_only` accepts every analytic callable. The adjoint adapters report a
result as not exact when you supply your own `vjp_y`, `vjp_theta` or
`event_gradient`, because the library cannot see whether they are right. The
step of a finite-difference result is the one you declare, not one it
measures. To refuse approximations, pass `exact_only=True` to
`EvaluatorGradientProvider` (a fallback to differences is then refused as soon
as it happens, before any difference work, and each request is tried afresh in
the requested mode, so a point where forward mode works is served after a
refusal elsewhere) or wrap any provider in `ExactOnlyProvider`. The error,
`ApproximateGradientError`, names the route and the reason, for example that
the function rejects dual numbers. `compare_gradients` evaluates two providers
at the same points and reports the largest relative difference per
coordinate (a NaN entry, or an infinity against a finite value, counts as
disagreement); use it against an independent route, because two routes that share
a primitive can agree and both be wrong. Second derivatives, vector-valued
functions and the implicit-function adjoints are not part of this interface.

```python
import math
from uncertis.numerics import (
    ApproximateGradientError, EvaluatorGradientProvider,
    ProductGradientProvider, compare_gradients,
)

def f(p):
    return p[0] * p[0] * p[1] + 3.0 * p[0] * p[1] + 2.0 * p[2] * p[2] - p[1] * p[2]

def central(function, x):
    h = 1e-5
    out = []
    for i in range(len(x)):
        up, down = list(x), list(x)
        up[i] += h
        down[i] -= h
        out.append((function(tuple(up)) - function(tuple(down))) / (2.0 * h))
    return out

def risky(p):
    return math.exp(p[0]) * p[1]  # float-only: rejects dual numbers

point = (1.5, -2.25, 0.125)
rev = EvaluatorGradientProvider(f, "reverse").value_and_grad(point)
fwd = ProductGradientProvider(f, "forward").value_and_grad(point)
fd = EvaluatorGradientProvider(
    f, "finite-difference", finite_difference=central, step=1e-5
).value_and_grad(point)
auto = EvaluatorGradientProvider(
    risky, "auto", finite_difference=central, step=1e-5
).value_and_grad((0.5, 2.0))
try:
    EvaluatorGradientProvider(
        risky, "auto", finite_difference=central, exact_only=True
    ).value_and_grad((0.5, 2.0))
except ApproximateGradientError as error:
    refusal = error
report = compare_gradients(
    EvaluatorGradientProvider(f, "reverse"),
    EvaluatorGradientProvider(
        f,
        lambda p: [
            2 * p[0] * p[1] + 3 * p[1],
            1.01 * (p[0] * p[0] + 3 * p[0] - p[2]),
            4 * p[2] - p[1],
        ],
    ),
    [point],
)

rev.gradient  # (-13.5, 6.625, 2.75)
(rev.method, rev.exact, rev.function_evaluations, rev.backward_sweeps)  # ('reverse', True, 1, 1)
(fwd.method, fwd.function_evaluations, fwd.gradient)  # ('forward', 3, (-13.5, 6.625, 2.75))
(fd.method, fd.exact, fd.step, fd.function_evaluations)  # ('finite-difference', False, 1e-05, 7)
(auto.method, auto.requested, auto.function_evaluations)  # ('finite-difference', 'auto', 6)
auto.fallback_reason.startswith("AutodiffUnsupportedError")  # True
(refusal.route, refusal.reason.startswith("AutodiffUnsupportedError"))  # ("GradientEvaluator(option='auto')", True)
(report.worst_coordinate, round(report.per_coordinate[1], 8), report.agrees(1e-3))  # (1, 0.00990099, False)
```

## 33. Timeouts that stop a stuck block

A block that hangs (a lock that is never released, a read from a dead mount)
holds a run for ever; retry and cancellation act only between blocks.
`run_blocks(..., timeout=seconds)` limits one block, in process mode only:

- The worker process of a block that is still running after `timeout` seconds
  is terminated, and the next block starts in a fresh process. The other
  workers are not touched, and the blocks they finished stay valid.
- The clock starts when the calling process reads the worker's report that it
  began the block, so the start-up of a spawned process is not charged to the
  block. `timeout` is a minimum, not a precise limit: a block is never stopped
  before it has run for `timeout` seconds, but it can run longer while the
  calling process is busy (writing the manifest, spawning a worker, waiting for
  a worker that ignores `SIGTERM` on POSIX).
- The attempt is recorded as `BlockAttempt(..., outcome="timeout",
  error_type="BlockTimeout", ...)`, also with `retries=0`, and counts as one
  attempt. With `retries` and the default `retry_on=(OSError,)` (a
  `BlockTimeout` is a `TimeoutError`, hence an `OSError`) the block is rerun
  from its original stream; with `retry_on=(ValueError,)` a timeout is final.
  A final timeout raises `BlockExecutionError` whose `__cause__` is a
  `BlockTimeout`.
- A run whose timed-out blocks succeed on retry returns the same results and
  the same reduced total as a run without timeouts, and two identical runs
  write identical manifests. Without `timeout` nothing changes. A timed run that
  succeeds, with no thread-cap variable set, writes the same manifest bytes; a
  cap variable adds `thread_caps`, and every failed block adds an attempt record
  (also with `retries=0`). A resumed call, with or without a timeout,
  recomputes only the unfinished blocks.
- A worker that dies (a crash, `os._exit`) is attributed to the block it held
  (`WorkerDied`, never retried); a pool can only report the blocks in flight.
- Thread and serial runs refuse `timeout` with `ValueError`: a running thread
  cannot be stopped in Python, so a thread timeout could only abandon the block
  while it keeps running. The refusal happens before any block starts.

The stopped worker is killed, not asked: its `finally` blocks do not run, and
side effects of the block, such as a partly written file, stay. The task must be
a picklable, importable top-level function, as for every process run, and the
limit is wall-clock time, so a machine that is overloaded can time a block out.
A process call looks like
`run_blocks(task, 8, root_seed=2024, executor="process", workers=2, timeout=60.0, retries=1)`.
Worker start-up has no limit, and cluster templates and remote schedulers are
not provided.

```python
from uncertis.core import BlockTimeout, run_blocks


def total(index, stream):
    g = stream.generator()
    return sum(g.random() for _ in range(1000))


refusals = {}
for executor, workers in (("serial", 1), ("thread", 2)):
    try:
        run_blocks(total, 4, root_seed=2024, executor=executor, workers=workers, timeout=5.0)
    except ValueError as exc:
        refusals[executor] = str(exc)

try:
    run_blocks(total, 4, root_seed=2024, executor="process", timeout=0)
except ValueError as exc:
    bad = str(exc)

issubclass(BlockTimeout, OSError)  # True
sorted(refusals)  # ['serial', 'thread']
"cannot be stopped in Python" in refusals["thread"]  # True
bad  # 'timeout must be a positive finite number of seconds'
run_blocks(total, 4, root_seed=2024, timeout=None).attempts  # ()
run_blocks(total, 4, root_seed=2024, timeout=None).results[0]  # 503.647
```

## 34. The dithered quantizer in the far tails

A non-subtractive dither adds a uniform variable of width `w` to the signal
before the converter, and the probability of a code is a second difference of
`Psi(x) = x Phi(x) + phi(x)` at the four corners of the box
(EQ-MEAS-DES-131). Far from the mean the four terms are about the size of
`alpha^2` times the answer, so the closed form lost about two and a half digits at 15 standard
deviations, five digits from about 20, and, below `1e-300`, dropped the bin
altogether, which made the score of such a reading raise "zero probability". The second difference is
also the integral of the Gaussian density over the dither box. That integral
has a positive integrand, nothing cancels, and the tilt `exp(-alpha c - c^2/2)`
is integrated on a few panels (EQ-MEAS-DES-142). `quantizer_log_bin_mass`
returns the log mass and its two slopes for any code of an undithered or a
non-subtractive quantizer; `quantized_score`
and `bin_probabilities` use the same kernel in the regime and keep the closed
form bit for bit elsewhere. The box integrals are used where the nearer corner is at
least ten standard deviations out, or where the box is narrow, at any
distance. A bin between four and ten standard deviations with a wide box keeps
the closed form, with an error up to `9.3e-13`, and the log mass jumps by up to `9e-13`
where the rule changes. When the log mass or a slope is not a
double (a corner beyond about `1e154` standard deviations) the status is
`"unrepresentable"` and `quantized_score` raises.

```python
from uncertis.measurement.design import (
    HeteroscedasticModel, Quantizer, bin_probabilities, quantized_score,
    quantizer_log_bin_mass,
)
dither = Quantizer(step=1.0, dither="non_subtractive", width=1.0)
model = HeteroscedasticModel(
    mean=lambda t, d: t[0], noise_sd=lambda t, d: t[1], dimension=2,
    mean_gradient=lambda t, d: (1.0, 0.0), noise_gradient=lambda t, d: (0.0, 1.0),
)
quantizer_log_bin_mass(-12, 0.0, 1.0, dither).log_mass  # -66.2389
quantizer_log_bin_mass(-12, 0.0, 1.0, dither).d_sigma  # 123.953
quantizer_log_bin_mass(-40, 0.0, 1.0, dither).log_mass  # -768.748
quantizer_log_bin_mass(-1000, 0.0, 1.0, dither).log_mass  # -499015
quantizer_log_bin_mass(-1000, 0.0, 1.0, dither).status  # ok
quantized_score(model, (0.0, 1.0), (0.0,), (-40,), dither)[0]  # -39.0512
quantized_score(model, (0.0, 1.0), (0.0,), (-1000,), dither)[1]  # 998004
quantizer_log_bin_mass(0, 0.0, 1.0, dither).log_mass  # -0.997646
len(bin_probabilities(0.0, 1.0, dither).indices)  # 23
```

## 35. The measurement fixtures in the registry

The oracle registry lists 25 hand-written entries under `entries` (section 23).
The 128 `FX-`
measurement fixtures now sit beside them under `measurement_fixtures`. Each
one has a reference kind taken from the catalogue (a published example with
its REF key and location, a closed form, a cross-route check, a secondary
example, or a convention), the tests that name it, the tolerances written in
those tests, and a value link that says how the tests are tied to the stored
value: the module reads the stored catalogue and uses the identifier, a test
writes a number that equals a stored output, or neither. A test is listed when
its text names the fixture or when its class does (in a docstring or in
`setUp`); `named_in_body` tells which. The tolerances are pooled over each
whole listed test, so one may belong to another assertion of the same test.
The check fails when a consumer test is missing, when a kind is not
one of the five, when a test names an `FX-` identifier that is not in the
catalogue, or when the catalogue generator imports `uncertis` or a third-party
package other than mpmath, numpy and scipy. The registry records what is
written in the repository; it does not prove that a test compares the right
quantity, and it does not check the catalogue class against the cited source.
Three in-memory mutations, one each for a closed form, a published example and
a cross-route fixture, must be caught by the existing tests, with a clean
control run (section 23).

```python
import json
from collections import Counter
from pathlib import Path

import uncertis

root = Path(uncertis.__file__).resolve().parents[2]
registry = json.loads((root / "docs" / "oracle-registry.json").read_text(encoding="utf-8"))
section = registry["measurement_fixtures"]
fixtures = section["fixtures"]
h1 = {f["id"]: f for f in fixtures}["FX-03-GUM-H1"]
tn = {f["id"]: f for f in fixtures}["FX-03-TN1900-E4"]

len(fixtures)  # 128
sorted(Counter(f["reference_kind"] for f in fixtures).items())  # [('closed_form', 52), ('convention', 2), ('cross_route', 5), ('published_example', 65), ('secondary_example', 4)]
(h1["source"]["key"], h1["source"]["location"])  # ('REF-JCGM-100-2008', 'H.1')
h1["source"]["location_named_in_reference_entry"]  # False
(h1["consumers"][0]["file"], h1["consumers"][0]["value_link"])  # ('tests/test_uq_gum_examples.py', 'literal_match')
[t for c in tn["consumers"] for t in c["tolerances"] if t.startswith("via assertRel")]  # ['via assertRel: tol=1e-12', 'via assertRel: tol=1e-3']
section["producer"]["found_third_party_imports"]  # ['mpmath', 'numpy', 'scipy']
len(registry["entries"])  # 25
```

## 36. Fewer probes for the trace with deflation

`hutchinson_trace` has a variance `2 (||M||_F^2 - sum_i M_ii^2) / s` whose `1/s`
rate does not exploit spectral decay. `deflated_hutchinson_trace` spends part
of a budget of operator applications on a subspace and applies probes only to
what the subspace missed. A Gaussian sketch `S` with `k` columns gives `Y = A S`
(`k` applications) and its orthonormal basis `Q`; `tr(Q'AQ)` costs `k` more and is
exact on that subspace; the rest, `tr((I - QQ') A (I - QQ'))`, is estimated by `p`
Rademacher probes projected off the subspace, one application each. The identity
`tr(A) = tr(Q'AQ) + tr((I - QQ') A (I - QQ'))` holds for every `Q` and every
square `A` (the cross terms vanish by the cyclic property of the trace), the
estimate is unbiased given `Q` and therefore unconditionally, and the budget is
`2k + p` forward applications (default `k = budget // 3`). The deflation idea
is that of Hutch++ (Meyer, Musco, Musco and Woodruff, 2021,
[REF-MEYER-MUSCO-MUSCO-WOODRUFF-2021]); only its arXiv abstract page was read, so
its budget split, constants and guarantees are not claimed, and the split here is
this module's choice.

The result reports the probe split, the deflation rank, the exact part and the
stochastic part separately, the applications of the operator, the individual
probe values and `stochastic_variance`: the sample variance of the probe values
over `p`. It assumes independent probes. Given `Q` it is unbiased for the
variance of the stochastic part; because the estimate is unbiased for every
subspace it is also unbiased for the total variance of `estimate` (not of the
stochastic part alone, which also contains the variance of the exact part). Its
square root, `standard_error`, is biased low, and with few probes both are noisy
(`nan` for one). If the budget covers the dimension the `n` unit vectors give the
exact diagonal (`mode == "basis"`); with `k = n` the second term is zero and no
probe is drawn. The operator may be nonsymmetric: the trace identity needs no
symmetry, and the variance estimate still describes the estimator actually
computed (only the conditional variance formula uses the symmetric part of the
deflated operator). Rank 0 has the distribution of plain Hutchinson probes but not
its draws.

The gain depends on the spectrum. For `A = U diag(lambda) U'` with `n = 40` and
30 applications (`k = 10`, `p = 10` against 30 Hutchinson probes), over 200 seeds
the ratio of the sample variance of Hutchinson to that of the deflated estimate
was 578 for `lambda_i = (i + 1)^-2`, 66 for `lambda_i = 0.7^i` and 0.036 (the
deflated estimator is worse) for `lambda_i` linearly spaced in `[1, 2]`. These
are measured ratios on three matrices; the asymptotic rate of the published
method is not claimed. Any `c I + (decaying part)` is a bad case, even though its
spectrum is not flat in the usual sense. Plain Hutchinson is exact on a diagonal
matrix and its variance does not depend on the shift `c`; the deflated probe
`(I - QQ') g` is not a sign vector, so the estimator pays for `c |Q'g|^2` (for
`A = 3 I` it returns `3 (n - |Q'g|^2)` per probe). On the third matrix the deflated
variance is 3.45 against 0.196 for the same matrix minus `1.5 I` (exact
conditional formula, 2000 sketches), so the `2k` applications moved from probes to
the subspace are a minor part of the loss. Subtract a known shift before
estimating.

```python
import math

from uncertis.numerics.linalg import DenseOperator, deflated_hutchinson_trace, hutchinson_trace

n = 40
a = [[math.exp(-(((i - j) / 6.0) ** 2)) for j in range(n)] for i in range(n)]
op = DenseOperator(a)
exact = sum(a[i][i] for i in range(n))
exact  # 40.0
plain = hutchinson_trace(op, probes=30, seed=0)
mixed = deflated_hutchinson_trace(op, budget=30, seed=0)
plain.counts.forward  # 30
mixed.counts.forward  # 30
(mixed.deflation_rank, mixed.probes)  # (10, 10)
round(plain.estimate, 5)  # 37.89072
round(mixed.estimate, 5)  # 40.0766
round(plain.standard_error, 5)  # 3.97227
round(mixed.standard_error, 5)  # 0.15701
mixed.estimate == mixed.exact_part + mixed.stochastic_part  # True
full = deflated_hutchinson_trace(op, budget=40)
(full.mode, full.estimate, full.counts.forward)  # ('basis', 40.0, 40)
flat = [[1.5 if i == j else 0.0 for j in range(n)] for i in range(n)]
for i in range(n - 1):
    flat[i][i + 1] = flat[i + 1][i] = 0.5
fop = DenseOperator(flat)
hutchinson_trace(fop, probes=30, seed=0).standard_error < 1.0  # True
deflated_hutchinson_trace(fop, budget=30, seed=0).standard_error > 2.0  # True
```

## 37. A reset at an event, forward and reverse

A bouncing ball, a switched controller and an impact oscillator are flows that
jump: at the event the state is replaced, `y+ = R(t*, x-; theta)`, and the flow
runs on. The existing event routes stop at the event. `rk4_event_reset_sensitivity`
and `rk4_event_reset_adjoint_gradient` continue from the reset to a final time
`T` by RK4 with `N` equal steps of size `(T - t*)/N` and differentiate the
whole discrete object: the located event of the discrete flow (the Hermite
locator of section 28, "Gradients through an event time in reverse mode", and
the event routes it builds on), the reset, and the run after it. The step
after the reset depends on `t*` and so on `theta`; that dependence is in the
derivative. Writing the run after the reset in the time `u = (t - t*)/(T - t*)`
turns `t*` into one more parameter of an ordinary fixed-step flow, so the
forward tangent and the checkpointed reverse sweep that already exist do the
work. The jump of the sensitivity at the reset is
`R_x (D + v dt*/dtheta) + R_t dt*/dtheta + R_theta` (EQ-NUM-ODE-010), the
discrete form of the saltation matrix. The result is the derivative of the
discrete object, not of the exact hybrid flow; the two differ by the
discretisation error: fourth order for the objective, third order for the
gradient with a constant that depends on where `t*` falls in the step (measured
on one ball with linear drag over nine steps, not claimed for other problems).
A second event before `T`, an event at `T`, no event before `T`, a search cut
short by `max_steps` (`step-budget-exhausted`) and a reset that puts the state
back on the surface with the flow not leaving it (a degenerate, sticking reset)
are refused with `EventResetError` and a reason. The second-event screen
includes a heuristic for a dip inside one step: it can miss a dip narrower than
the step and can refuse a trajectory that never crosses. Several resets are not
covered.

```python
from uncertis.numerics import rk4_event_reset_adjoint_gradient, rk4_event_reset_sensitivity

rhs = lambda t, x, th: [x[1], -th[1]]
event = lambda t, x, th: x[0]
reset = lambda t, x, th: [x[0], -th[0] * x[1]]
cost = lambda x, th: x[0] + 0.3 * x[1]
theta, y0 = [0.8, 9.81, 2.0], [2.0, 0.0]
options = dict(step=0.05, final_time=1.5, initial_sensitivity=[[0, 0, 1.0], [0, 0, 0]])
fwd = rk4_event_reset_sensitivity(rhs, event, reset, theta, y0, **options)
rev = rk4_event_reset_adjoint_gradient(rhs, event, reset, cost, theta, y0, **options)
fwd.event_time  # 0.638551
fwd.reset_state[1]  # 5.01135
fwd.steps_after  # 18
fwd.final_state[0]  # 0.677047
fwd.final_sensitivity[0][0]  # 5.39628
fwd.final_sensitivity[0][1]  # -0.262956
fwd.final_sensitivity[0][2]  # 1.62832
-0.8 + 1.8 * (1.5 - fwd.event_time) / fwd.event_time  # 1.62832
fwd.time_sensitivity[2]  # 0.159638
rev.objective  # -0.354794
rev.gradient  # (7.27553, -0.540548, 2.47399)
abs(rev.gradient[2] - fwd.final_sensitivity[0][2] - 0.3 * fwd.final_sensitivity[1][2]) < 1e-12  # True
```

The parameters are `(e, g, h0)`: restitution, gravity and the initial height,
which enters through `initial_sensitivity`. The ball is a quadratic flow, so RK4
and the Hermite cubic reproduce it and the discrete derivative is the exact one;
`dx(T)/dh0 = -e + (1 + e)(T - t*)/t*` is the saltation expression written out by
hand (the line with `-0.8 + 1.8 ...`). With `final_time=2.5` the call raises
`EventResetError` with reason `second-event` (the ball lands twice), and with
zero restitution `immediate-recrossing`.

## 38. The score of the extended Kalman filter objective

The extended Kalman filter returns `log_likelihood`, the sum over the readings of
the Gaussian terms `log N(nu_t; 0, S_t)` of the innovations of its linearized
recursion. `ExtendedKalmanObjective` differentiates that number with respect to
parameters `theta` that enter the dynamics `f`, the measurement map `h`, their
Jacobians and the four objects `Q`, `R`, `m_0`, `P_0`. The recursion is written once
for a scalar that is a float or a forward-mode dual number; with `p` seed
directions, one pass returns the value and the whole gradient, exact for the
program that was run up to rounding (EQ-FILT-EKF-002, derived here from the chain
rule through EQ-FILT-EKF-001; dual numbers are classical, not read for this entry).

State what is being differentiated. It is the objective of the EKF, a function of
`theta` defined by the recursion with the Jacobian functions you supply. It is not
the derivative of the log-likelihood of the nonlinear model: the filtered mean and
covariance are Gaussian approximations, and the Jacobians are evaluated at
estimates that themselves depend on `theta`. The score includes that dependence, so
second derivatives of `f` and `h` enter through the Jacobian functions, which is why
they must accept dual numbers too. A maximiser of this objective is a
quasi-likelihood estimate; its bias is neither measured nor corrected here. On a
linear model (`f = F(theta) x`, `h = H(theta) x`) the objective is the Kalman
innovation likelihood and the score equals `StateSpaceObservationModel.score` to
rounding (a relative difference below 1e-10 on a seven-parameter test model).

The result also carries the objective term and the score of each step (they sum to
the totals; a missing reading contributes zero). An expected information is not
offered: under the model's own law the EKF score is not mean-zero in general, so
the outer product of scores is not an information, and an expectation would need
simulation; a sandwich estimator is not implemented. The unscented filter,
controls and step-dependent objects are not covered. The covariances are checked
as `NonlinearStateSpace` checks them (`R` positive definite, `Q` and `P_0`
positive semidefinite, symmetric to 1e-12), and a model function that calls
`math.cos` or `float()` on a dual raises `AutodiffUnsupportedError` naming the
function and the reason.

```python
import math

from uncertis.inverse.filtering import ExtendedKalmanObjective, extended_kalman_filter
from uncertis.numerics import AutodiffUnsupportedError, admath

dt = 0.1
model = ExtendedKalmanObjective(
    lambda x, th: (x[0] + dt * x[1], x[1] - dt * th[0] * admath.sin(x[0])),
    lambda x, th: (admath.sin(x[0]),),
    lambda x, th: ((1.0, dt), (-dt * th[0] * admath.cos(x[0]), 1.0)),
    lambda x, th: ((admath.cos(x[0]), 0.0),),
    lambda th: ((th[1] * dt**3 / 3, th[1] * dt**2 / 2), (th[1] * dt**2 / 2, th[1] * dt)),
    lambda th: ((th[2],),),
    (1.0, 0.0),
    ((0.1, 0.0), (0.0, 0.1)),
    n_parameters=3,
    state_dimension=2,
    observation_dimension=1,
)
theta = (9.0, 0.2, 0.05)
data = [(0.8,), (0.6,), None, (0.1,), (-0.3,), (-0.6,)]
result = model.evaluate(theta, data)
round(result.log_likelihood, 6)  # -0.591193
abs(extended_kalman_filter(model.at(theta), data).log_likelihood - result.log_likelihood) < 1e-12  # True
[round(g, 6) for g in result.score]  # [0.654756, 1.380387, -17.25445]
def difference(i, h=1e-5):
    up, down = list(theta), list(theta)
    up[i] += h
    down[i] -= h
    return (model.log_likelihood(up, data) - model.log_likelihood(down, data)) / (2 * h)
[round(difference(i), 3) for i in range(3)]  # [0.655, 1.38, -17.254]
result.step_scores[2]  # (0.0, 0.0, 0.0)
bad = ExtendedKalmanObjective(
    model.transition, model.observation, model.transition_jacobian,
    lambda x, th: ((math.cos(x[0]), 0.0),),
    model.process_covariance, model.observation_covariance,
    model.initial_mean, model.initial_covariance,
    n_parameters=3, state_dimension=2, observation_dimension=1,
)
round(bad.log_likelihood(theta, data), 6)  # -0.591193
def refusal():
    try:
        bad.score(theta, data)
    except AutodiffUnsupportedError as error:
        return str(error)
refusal().startswith("observation_jacobian rejected a dual number")  # True
```

## 39. Checking the uncertainty that adaptive importance sampling reports

`cross_entropy_importance_sampling`, `improved_cross_entropy` and
`sequential_importance_sampling` return a failure probability with a standard
error, and the first two return Kish effective sample sizes and flags. Whether
`estimate +/- 2 SE` covers the truth as often as it claims is a statement about
many runs, so it is checked on limit states whose probability is known, with
the seeds and the rule fixed before the recorded run
(`benchmarks/adaptive_importance_calibration.py`, ADR-0380; 29 units of 400
replicates). On two-dimensional linear tails (`P_f` from 2.3e-2 to 2.9e-7) the
preregistered rule detects no shortfall of the default cross-entropy or the
improved cross-entropy against the nominal 0.9545 (coverage 0.93 to 0.97; mean
reported standard error within 8 percent of the empirical standard deviation),
with one exception at the boundary: cross-entropy with 200 samples per level at
`beta = 3` (373 hits of 400) is refuted, and pooled after the fact with two
other seed sets it gives 560 of 600, a possible shortfall of about two points.
The example below sits on that configuration. Sequential importance sampling
understates its uncertainty, increasingly with rarity (coverage 0.930, 0.928,
0.870, 0.8125; mean reported standard error 0.76 to 0.94 of the spread, 0.87 to
0.98 on the root mean square scale), and returns neither an effective size nor
a flag. The improved method on a corner-shaped failure region has a standard
error that is right and an estimate that is 7 percent too high. The all-weights
Kish size falls to about 3 of 1000 at `beta = 5` while the interval shows no
shortfall, so it does not measure the reliability of the interval. A single
Gaussian for two failure regions is flagged by the library
(`multiple_failure_regions_suspected`, a warning) while the failure-weight size
of the runs does not warn (0 hits in the 58 runs with a size of at least 30). A
fixed proposal with weights of infinite variance was not detected as
miscalibrated at 2000 draws (the power of the rule against it was not
measured): absence of undercoverage in 400 replicates is not a proof of a
valid interval. The effective-size splits and the 58-run figure are post hoc.
Check your own problem the same way before trusting an interval:

```python
import math

from uncertis.stats.distributions import Normal
from uncertis.stats.inference import wilson_score_interval
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.engineering.reliability import ModelLimitState, cross_entropy_importance_sampling
from uncertis.uq import QuantityOfInterest

names = ("u1", "u2")
inputs = JointInput.independent(*(RandomInput(n, Normal(0.0, 1.0)) for n in names))
model = ProbabilisticModel(
    inputs,
    lambda p: {"y": 3.0 - (p["u1"] + p["u2"]) / math.sqrt(2.0)},
    (QuantityOfInterest("y", "g"),),
)
state = ModelLimitState(model, "y", 0.0, "below")
exact = 0.5 * math.erfc(3.0 / math.sqrt(2.0))
runs = [
    cross_entropy_importance_sampling(state, samples_per_level=200, seed=s)
    for s in range(100)
]
est = [r.probability for r in runs]
se = [r.standard_error for r in runs]
hits = sum(abs(e - exact) <= 2 * s for e, s in zip(est, se, strict=True))
mean = math.fsum(est) / 100
sd = math.sqrt(math.fsum((e - mean) ** 2 for e in est) / 99)
round(exact, 8)  # 0.0013499
hits  # 92
round(wilson_score_interval(hits, 100).lower, 3)  # 0.85
round(wilson_score_interval(hits, 100).upper, 3)  # 0.959
0.8 < math.fsum(se) / 100 / sd < 1.1  # True
0.95 < mean / exact < 1.05  # True
sorted(r.failure_effective_sample_size for r in runs)[50] > 30  # True
```

With 100 runs the Wilson interval [0.85, 0.959] contains both 0.92 and 0.9545;
the 400-run recorded study is what has the power to tell them apart.

## 40. Tab-separated and JSON Lines data under the manifest

A dataset manifest names the raw files, their hashes and the columns, with
types, units and missing-value tokens. Until now the file had to be comma
separated. The same contract now covers two more text formats: tab-separated
text, which is the CSV reader with a tab as delimiter, and JSON Lines, one JSON
object per line. The manifest declares the format in its `parser` field
(`PARSER_CSV`, `PARSER_TSV`, `PARSER_JSONL`), which is part of the manifest
digest and of every derived-cache key; `read_dataset_table` reads a file with
the reader its manifest declares and refuses a format the manifest does not
declare. A manifest with any other parser name is read as comma text, as
before. Every reader returns the same `IngestTable`.

For JSON Lines the types are checked, not coerced: a `float` column needs a
JSON number, an `int` column an integer literal (`1.0` and `1e2` are refused),
a `text` column a string; `null` is a missing value; a string in a numeric
column is a type mismatch unless it is one of the column's missing tokens.
Numbers are read from their literal text, so `1e999` is an invalid cell, as in
a CSV file, and the JSON constants `NaN` and `Infinity` are refused as
malformed lines. A line that is not a JSON object, truncated JSON and a repeated
key are refused with the line number under every policy; an object with a
declared key absent is a malformed row, and a key the manifest does not declare
is refused (or, under `on_invalid="report"`, listed with its line number and
ignored). A leading byte order mark is removed after the hash is checked, for
all three formats. JSON Lines has no unit convention; `JsonlFormat(units_line=True)`
expects a first line that maps each column to its unit, compared with the
manifest like the CSV units row.

The same table written in the three formats gives equal table digests
(`content_digest`, `order_free_digest`) and different raw-file hashes, so the
derived-cache keys differ; that is the contract, because the key covers the raw
bytes. The record number of a row is its position in its own file (the CSV
header is record 1; JSON Lines has no header, so it is the line number). The
campaign accepts all three through `ingest_manifest`: the stored text is the
file as received, and the indication reader gets the same cells written as comma
text by `indication_csv_text`, a function of the bytes, the manifest and the
format, so a saved record replays to the same state. Binary formats, compressed
files, downloads, units rows in a campaign and nested JSON values are not
covered. Tab-separated text follows the quoting rules of Python's `csv` module
(a quoted cell may hold a tab), not the IANA specification, which has no quoting.

```python
import hashlib
import tempfile
from pathlib import Path

from uncertis.measurement import (
    PARSER_CSV,
    PARSER_JSONL,
    PARSER_TSV,
    ColumnSpec,
    CsvFormat,
    DatasetManifest,
    RawFile,
    SourceInfo,
    derived_cache_key,
    read_dataset_table,
)

root = Path(tempfile.mkdtemp())
columns = (
    ColumnSpec("id", "text"),
    ColumnSpec("temp", "float", "K", ("", "NA")),
    ColumnSpec("n", "int", "1"),
)
files = {
    "raw.csv": ("id,temp,n\nr1,250.5,1\nr2,NA,2\n", PARSER_CSV),
    "raw.tsv": ("id\ttemp\tn\nr1\t250.5\t1\nr2\tNA\t2\n", PARSER_TSV),
    "raw.jsonl": (
        '{"id":"r1","temp":250.5,"n":1}\n{"id":"r2","temp":null,"n":2}\n',
        PARSER_JSONL,
    ),
}


def manifest(name):
    data = files[name][0].encode()
    (root / name).write_bytes(data)
    entry = RawFile(name, len(data), hashlib.sha256(data).hexdigest())
    return DatasetManifest(
        "demo", "simulated", SourceInfo(), "synthetic", (entry,),
        files[name][1], "1", "1", columns,
    )


def refusal(name, **kw):
    try:
        read_dataset_table(manifest(name), root, **kw)
    except ValueError as error:
        return type(error).__name__, str(error).split(":")[0].split(";")[0]


tables = {name: read_dataset_table(manifest(name), root) for name in files}
tables["raw.jsonl"].rows[0].values  # ('r1', 250.5, 1)
tables["raw.jsonl"].rows[1].states  # ('ok', 'missing', 'ok')
len({t.content_digest() for t in tables.values()})  # 1
len({t.file_sha256 for t in tables.values()})  # 3
len({derived_cache_key(manifest(n), {}) for n in files})  # 3
tables["raw.csv"].rows[0].record  # 2
tables["raw.jsonl"].rows[0].record  # 1
files["bad.jsonl"] = ('{"id":"r1","temp":"hot","n":1}\n', PARSER_JSONL)
refusal("bad.jsonl")  # ('ValueError', "line 1, column 'temp'")
files["torn.jsonl"] = ('{"id":"r1","temp":1,"n":1}\n{"id":"r2",\n', PARSER_JSONL)
refusal("torn.jsonl")  # ('ValueError', 'line 2')
files["twice.jsonl"] = ('{"id":"r1","id":"r2","temp":1,"n":1}\n', PARSER_JSONL)
refusal("twice.jsonl")  # ('ValueError', 'line 1')
refusal("raw.jsonl", format=CsvFormat())  # ('DatasetFormatError', "the manifest declares jsonl (parser 'probstat.measurement.dataset_jsonl')")
```

The digests are not quoted, because they are SHA-256 values.

## 41. A bill of materials in the release evidence

A release should say what it contains. `tools/generate_sbom.py` writes a
software bill of materials in the CycloneDX 1.6 JSON field names from
`pyproject.toml` alone: the package with its version and licence, each runtime
dependency (none, because the core is standard library only) and each
requirement of each optional extra, with its version constraint kept as text
because a CycloneDX `version` holds one version, not a range. Given the paths
of a built wheel and sdist it adds a SHA-256 for each. The output is a pure
function of those inputs: keys and components are sorted, there is no serial
number, and a time stamp appears only if you pass one, so the same inputs give
the same bytes. The committed `docs/sbom.cdx.json` is checked against a fresh
build the way the signature snapshot is, and the release evidence manifest
records whether it is still in sync. Not covered: vulnerability scanning, lock
files, signing, provenance, the transitive dependencies of the extras, and
validation against the full CycloneDX schema. A digest shows that bytes are
unchanged, not who made them.

```python
import importlib.util
from pathlib import Path

import uncertis

root = Path(uncertis.__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("g", root / "tools" / "generate_sbom.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
sbom = g.build_sbom(root)
sbom["specVersion"]  # '1.6'
len(sbom["components"]) >= 1  # True
sbom["dependencies"][0]["dependsOn"]  # []
g.render_json(sbom) == g.render_json(g.build_sbom(root))  # True
g.check_stored(root)  # []
g.parse_requirement("ruff>=0.6,<0.17")["constraint"]  # '>=0.6,<0.17'
```

## Common pitfalls

- `numerics.linalg.cholesky`, `solve_spd` and the dense backends read only the lower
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
- `measurement.design.search_calibration_allocation` breaks utility ties by cost. With a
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
  `measurement.design.search_calibration_allocation` answers those inputs.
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
  `measurement.design.sequential_bounded_mean` (draws in declared bounds, a wider interval,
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
  Linux when the git setting `core.autocrlf=true` rewrites line endings. Compare `sha256_lf` across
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
- The `Beta` repair covers a tail below 1e-3 with one shape equal to one.
  `Beta(2, 1e-20).cdf(0.9)` and `Beta(1e-20, 2).sf(0.1)` (both 0.0, exact
  1.40259e-20) and other tails with a tiny non-unit shape still subtract two
  numbers near one; their quantiles raise `ValueError`.
- A delay under AR(1) readings that does not raise is not certified: with `h =
  12`, `phi = 0.3`, `n_z = 6` and `quad = 12`, 5 statistic nodes return a run
  length of 321.6 and 14 nodes 8602.4, whereas 20, 26 and 40 nodes give 9577.8,
  9047.7 and 9257.8. Repeat the call on a finer grid and compare.
- A restored accumulator is only as good as the file. `from_state` checks the
  shape and the relations that pushes and merges preserve, not who wrote the
  file; a state edited so that it stays consistent is accepted. Keep states next
  to the checkpoint digest of the run, not in a place anyone can write.
- `extremes_known` is false for an accumulator that was unpickled from a file
  written before the extremes existed, and a merge with it is unknown too:
  `minimum` raises instead of returning a guess. Rebuild such an accumulator
  from the data, or merge only accumulators written by this version.
- A pickle written by this version cannot be read by an earlier one (new slots);
  keep long-lived data as `to_state()` JSON instead.
- `ModelCallCounter.evaluate` counts a call before it knows the outcome: a
  result that cannot be recorded (an integer too large for a double) and a
  `BaseException` such as `KeyboardInterrupt` are counted as `"undeclared"` and
  raised again. `catch` must be a tuple or another iterable of classes, not a
  single class.
- A Jacobi or block-Jacobi preconditioner is built from the diagonal or the
  blocks of the system operator, not of its inverse, and the iteration count
  only falls when the diagonal spread causes the ill-conditioning; for a
  constant diagonal Jacobi changes nothing. The stopping test is on `b - A x`,
  never on the preconditioned residual.
- The probe estimate of `tr(R^-1 R_i R^-1 R_j)` has a standard error that falls
  like `1 / sqrt(probes)` and does not show a bias from a loose solve tolerance.
  The two orderings of a pair agree in expectation even for a nonsymmetric
  `R_i`, so the reported asymmetry is no substitute for the symmetry probe of
  the operators.
- A correct MCSE says nothing about bias. A sampler for the wrong target, or
  with a wrong acceptance rule, gets an MCSE that is just as calibrated (ratio
  1.00 to 1.06 here) and an R-hat that does not tell it apart at 5000 draws (at
  most 1.008 in both controls); only an exact value or simulation-based
  calibration shows it. Do not read a small MCSE or R-hat as a check of the
  target.
- `bias_estimate` of `multilevel_monte_carlo` extrapolates from a rate fitted to
  the first levels. On a problem whose weak rate is not yet asymptotic it
  overstated the exact bias by a factor of about 2 (2.0 to 2.2 at the median);
  `mean +/- 2 SE` is about `E[P_L]`, so to cover the continuum limit widen with
  the bias, not with the standard error alone.
- The gradient is that of the located event of the discrete flow with the grid
  and the event step fixed. It is not the derivative of the event time of the
  continuum problem (they differ at third order in the step), and at a parameter
  where the crossing moves to a neighbouring step the objective is only
  piecewise smooth: a finite difference across that change disagrees with the
  gradient of either branch.
- The event function and the cost are recorded on the reverse tape, so they must
  be written with arithmetic operators and `admath` (or the event gradient
  supplied); a `math.exp` on a variable is refused with
  `AutodiffUnsupportedError`. A cost that depends on `theta` alone has `phi_t =
  phi_x = 0`, so its jump multiplier is zero and its gradient is the explicit
  `phi_theta`.
- A `PerStep` of `T` entries is refused for a record of another length (also a
  longer one); the exact-derivative `PerStep` of an object must be a `PerStep`
  too, with `None` at a step that is to be differenced.
- A control is known and fixed: the information of a parameter that enters only
  `B` is exactly zero for a record without a control (one that also enters `F`,
  `H` or a covariance has information without it), and the law of the innovation
  does not depend on the control when the data follow the controlled model.
- A round with `resolved = False` is not certified by the error bounds: the
  winner is the computed minimiser, decided by an exact tie or by a margin below
  the bounds. It does not mean the values are inaccurate; on small problems the
  solves end after at most `|S| + 1` iterations and are accurate far beyond the
  bounds. Tighten `tolerance` or read the margin before relying on a near-tie.
- Selecting few rows does not make an application cheaper: the restriction of
  `A` to the selected rows applies all of `A`. The joint call of one round forms
  a `(q + c) x (q + c)` matrix for `c` candidates, so a very large candidate set
  is processed in chunks (`chunk_size`), each costing `q` more solves.
- A manifest label is the author's statement, and a matching hash is integrity,
  not authenticity: `real_data` on a manifest does not make the numbers real.
  Only the report's `real_data_claim` tells whether the record allows the words,
  and it is false for any simulated, benchmark, reference or raw-text batch, any
  batch that records a seed label, and a campaign declared `synthetic`. The
  saved log is checked for self-consistency, not authenticated: pin the manifest
  digest (`expected_digest`) from a record made in advance if the label matters,
  and read the report's `Pinned` column.
- The campaign replays the stored text through the indication reader, so
  `ingest_manifest` accepts only comma-separated text with a decimal point and
  no units row, and a file with a byte order mark is refused by that reader even
  though `read_dataset_csv` accepts it. A hand-made split is ingested, but the
  report and its Markdown show that it is not reproduced from its seed. A
  declared missing token other than an empty cell (`-999`) in the `reference` or
  `indication` column is refused, because the indication reader would read it as
  a number.
- A `GradientResult.method` is the route that ran, not the one requested: an
  `"auto"` evaluator that fell back reports `"finite-difference"`, with the
  failure text in `fallback_reason`. The step of that result is the one you
  declared when building the provider (`None` if you declared none). The work
  fields mean different things for different routes (section 32).
- `exact=True` for an analytic gradient is your claim, not a check, and
  `exact_only` accepts it. Run `compare_gradients` against forward or reverse
  mode; a relative difference of an entry that is 0 in one gradient and not in
  the other is 1 unless you pass a `floor`.
- A `timeout` of `run_blocks` is process mode only: `executor="thread"` and
  `"serial"` raise `ValueError`, because a running thread cannot be stopped in
  Python. The stopped worker is killed, not asked (no `finally`, partly written
  files stay), and the default `retry_on=(OSError,)` retries a `BlockTimeout`,
  so a block that hangs every time uses `retries + 1` full timeouts before the
  run fails. The timeout is a minimum, not a precise limit.
- The score of a dithered bin far in the tail is of order `alpha` for the mean
  and `alpha^2` for the standard deviation, so its size alone is not a sign of
  an error; test it against the log-mass slope, not against a fixed bound.
  Above about `1.3e154` standard deviations (for `sigma = 1`) the slope in
  `sigma` is not a double and the call is refused.
- Where the dithered-quantizer rule switches from the closed form to the box
  integrals (ten standard deviations for a wide box) the log mass jumps by up
  to `9e-13`; a finite-difference check of the score straddling that distance
  sees it. Sum masses in log space, with the maximum subtracted, not in
  probability space.
- A `literal_match` or `stored_file` link in the registry shows that a test is
  tied to a stored value, not that it compares the right quantity, and a
  tolerance is pooled over the whole test. `no_literal_match` is not a defect:
  such a test may compute its expected value itself.
- A `published_example` kind is the catalogue's claim. The registry does not
  read the cited document; for 43 of the 65 published fixtures the REF entry
  does not name the cited location.
- `deflated_hutchinson_trace` is not uniformly better than `hutchinson_trace`.
  Any `c I + (decaying part)` is a bad case: plain Hutchinson is exact on a
  diagonal matrix and unaffected by the shift, while the projected probe is not
  a sign vector and the deflated estimator pays for `c |Q'g|^2` (deflated
  variance 3.45 against 0.196 without the shift `1.5 I`, `n = 40`, budget 30;
  the variance ratio against Hutchinson was 0.036). The `2k` applications spent
  on the subspace are a minor part of the loss. Subtract a known shift, and
  compare `standard_error` of both estimators at the same budget.
- `stochastic_variance` of the deflated estimator estimates the variance of
  `estimate`, not of `stochastic_part` alone; its square root is biased low, it
  is noisy with few probes (`nan` for one), and rank 0 has the distribution of
  `hutchinson_trace` probes but not its draws.
- A derivative through a reset is that of a smooth function between changes of
  the event step and of the step count `N` after the reset (`N` defaults to
  `ceil((T - t*)/h)` and jumps when `T - t*` crosses a multiple of `h`); a finite
  difference that straddles such a change sees a jump, so pin it with
  `after_steps`. Holding the post-reset step fixed instead of `(T - t*)/N` drops
  the term `S_t dt*/dtheta` and gives a wrong gradient.
- After the reset the right-hand side and the reset map are evaluated with a
  dual (forward) or tape (reverse) time. Write a time-dependent `f` with
  `admath` (`math.cos(t)` is refused there); an autonomous `f` is unaffected.
  A rebound that is tiny but leaves the surface is not an immediate
  re-crossing; a real Zeno sequence is refused at its second impact as a second
  event. A reset with zero rebound velocity is a degenerate (sticking) reset,
  not a Zeno sequence. A reset landing slightly below the surface (inside the
  band) with a positive rate is accepted as on the surface.
- The in-step dip screen of the reset routes is a heuristic. It can miss a dip
  narrower than the step, and it can refuse a trajectory that never crosses.
- An error raised by your own functions (a `RuntimeError`, `NotImplementedError`
  or `RecursionError`) propagates unchanged from the reset routes; only the
  search's own failure (`EventNotFoundError`) becomes a refusal.
- The score of `ExtendedKalmanObjective` is the derivative of the EKF objective,
  not of the likelihood of the nonlinear model, and it differentiates the
  Jacobian functions you pass as the program: a Jacobian that is not the
  derivative of its map defines a different objective, and no error is raised.
  Every model function (`f`, `h`, both Jacobians, `Q`, `R`, `m_0`, `P_0`) must
  use arithmetic and `admath`; a `math` call on a dual raises
  `AutodiffUnsupportedError` naming the function, but the float route
  `log_likelihood` still runs, so run `score` once before an optimiser.
- No expected information is offered for the EKF objective: it is not the
  model's likelihood, so its score need not have mean zero under the model and
  an outer product of `step_scores` is not an information (a sandwich with the
  Hessian would be needed, and is not implemented).
- The all-weights Kish effective sample size of a rare-event importance sampler
  is not a measure of the interval's reliability (about 3 of 1000 at
  `beta = 5` with no shortfall detected); read the flags and `converged`, and
  run a coverage check on a problem with a known answer.
- The heuristic c.o.v. of `sequential_importance_sampling` understates the
  scatter (coverage of 2 SE 0.81 at `P_f = 2.9e-7`), and the route returns no
  effective size or flag; repeat the run with independent seeds and use the
  spread. A study that finds no undercoverage in 400 replicates has not shown
  the interval valid (a fixed proposal with infinite-variance weights passed).
- A file whose manifest declares the wrong parser is refused, not guessed: a
  JSON Lines file under a manifest with `parser="probstat.measurement.dataset_csv"`
  raises `DatasetFormatError`. Declare `PARSER_TSV` or `PARSER_JSONL` in the
  manifest, and read it with `read_dataset_table`, which takes the format from
  the declaration.
- The same table in CSV, TSV and JSON Lines has equal table digests but
  different file hashes and different derived-cache keys, and the JSON Lines
  record number is the line number (no header). A JSON Lines column needs the
  right JSON type: `"250.5"` in a float column and `1.0` in an int column are
  refused; write `null` (not an absent key) for a missing value.
- A version constraint is not a version: do not put `>=1.26` into the CycloneDX
  `version` field. Keep it in a property, and leave `version` out when the
  installed version is not known.
- Regenerate `docs/sbom.cdx.json` (`python tools/generate_sbom.py --write`)
  whenever `pyproject.toml` changes a version, extra, licence or description;
  the check fails otherwise. Write it with LF; a Windows checkout with CRLF is
  accepted by the check.
