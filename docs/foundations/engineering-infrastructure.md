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

<!-- SECTION 4 -->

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

<!-- SECTION 6 -->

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
- One-sided and two-sided limits differ. At zero events in 1000 trials the
  95 percent two-sided upper endpoint is 0.00368208 and the 95 percent
  one-sided limit is 0.00299125. Neither shows that the probability is zero.
- In a two-phase estimate the term without the factor `1/s` is biased: in the
  AF-13 fixture it gives 1/20 instead of 1/10.
