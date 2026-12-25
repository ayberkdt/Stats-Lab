"""Gaussian filters and smoothers for non-additive noise by state augmentation.

The additive-noise filters and smoothers of this package treat the model
``x_k = f(x_(k-1)) + q_k``, ``y_k = h(x_k) + r_k``. Here the noise may enter
the maps in any way,

``x_k = f(x_(k-1), q_(k-1))``, ``y_k = h(x_k, r_k)``,
``q ~ N(0, Q)``, ``r ~ N(0, R)``.

The Gaussian moments needed by the filter and the smoother are those of the
augmented vector ``(x, q)`` (prediction) or ``(x, r)`` (update) pushed through
the map, with the noise covariance *not* added afterwards because the noise is
already inside the map. A quadrature :class:`GaussianRule` (third-degree
cubature, unscented or fifth-degree cubature) approximates the Gaussian
integral. Two ways of placing the rule on the augmented vector are offered.

``scheme="joint"`` (the booklet's form). One rule of dimension ``n + n_q`` is
placed on the block-diagonal augmented covariance, as printed in Algorithms
3.14, 3.16, 3.28, 4.4 and 4.9 of the course booklet of Sarkka (2012). A
noise that enters additively does not give back the additive filter, because
the points of the larger rule spread the state differently.

``scheme="product"`` (derived here, the default). The state and the noise
have independent rules, each of its own dimension, and the augmented points
are all pairs ``(X_i, Z_j)``. With ``W``, ``V`` the mean weights and ``Wc``,
``Vc`` the covariance weights of the state and the noise rule and ``s`` the
common sum of the covariance weights, the pair ``(i, j)`` has the mean weight
``W_i V_j`` and the covariance weight ``Wc_i V_j + W_i Vc_j - s W_i V_j``.
For ``f(x, q) = f_0(x) + q`` every sum then splits into the state part of the
additive filter plus ``sum_j Vc_j Z_j Z_j' = Q``, the cross terms vanishing
because the noise points are symmetric about zero; the additive filter and
smoother are reproduced for every ``f_0``, to rounding, and a linear model
gives the Kalman filter and the Rauch-Tung-Striebel smoother. The number of
points is the product of the two rule sizes. The unscented rule with
``beta != 0`` gives its centre point a larger covariance weight than mean
weight, so the variance of an interaction term such as ``x q`` carries that
bias; the additive reproduction is unaffected.

Conventions are those of :mod:`uncertis.measurement.estimation.cubature_smoother`: the
state before the first prediction is ``x_0 ~ N(m_0, P_0)``, the ``k``-th
observation belongs to ``x_k``, a run of ``T`` observations has the states
``x_0 .. x_T``, an observation may be ``None`` (prediction only), maps do not
depend on time, and the results are its dataclasses.

Not provided: noise that is not Gaussian, a noise with a non-zero mean,
time-dependent maps and a repair of an indefinite covariance (it is refused).

References:
    [EQ-MEAS-FUS-060], [EQ-MEAS-FUS-061], [EQ-MEAS-FUS-040],
    [EQ-MEAS-FUS-041], [EQ-MEAS-FUS-030], [EQ-MEAS-FUS-052],
    [REF-SARKKA-2012-BOOKLET].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.measurement.estimation.cubature_fifth_degree import fifth_degree_rule
from uncertis.measurement.estimation.cubature_smoother import (
    CubatureFiltered,
    CubatureSmoothed,
)
from uncertis.measurement.estimation.unscented_smoother import (
    _LOG_TWO_PI,
    _matrix,
    _moments,
    _right_divide,
    _symmetric,
    unscented_weights,
)
from uncertis.numerics.linalg import cholesky_semidefinite, log_det_spd, solve_spd
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "GaussianRule",
    "augmented_transform",
    "gaussian_rule",
    "non_additive_kalman_filter",
    "non_additive_rts_smoother",
]

_RULES = ("cubature", "unscented", "cubature5")
_SCHEMES = ("product", "joint")
_SUM_TOLERANCE = 1e-12


@dataclass(frozen=True)
class GaussianRule:
    """Unit points and weights approximating a standard normal expectation.

    Attributes:
        points: The points ``xi_i`` in ``R^n``.
        mean_weights: Weights ``W^m_i`` of the mean, summing to one.
        covariance_weights: Weights ``W^c_i`` of the second moments; they
            equal the mean weights except for the unscented rule.

    References:
        [EQ-MEAS-FUS-060].

    """

    points: tuple[Vector, ...]
    mean_weights: Vector
    covariance_weights: Vector


@_equation("EQ-MEAS-FUS-030")
@_equation("EQ-MEAS-FUS-040")
@_equation("EQ-MEAS-FUS-052")
@_equation("EQ-MEAS-FUS-060")
@_scientific_method(
    "uncertis.gaussian_rule", operation="measurement.estimation.gaussian_quadrature"
)
def gaussian_rule(
    name: str,
    dimension: int,
    *,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> GaussianRule:
    """Return a quadrature rule for ``N(0, I_n)``.

    Args:
        name: ``"cubature"`` (the ``2n`` points ``+-sqrt(n) e_i``),
            ``"unscented"`` (the centre and ``+-sqrt(n + lambda) e_i``) or
            ``"cubature5"`` (the fifth-degree rule, ``2 n^2 + 1`` points).
        dimension: Dimension ``n``, at least one.
        alpha: Unscented spread, used only by ``"unscented"``.
        beta: Unscented prior parameter, used only by ``"unscented"``.
        kappa: Unscented secondary scaling, used only by ``"unscented"``.

    Returns:
        The rule.

    Raises:
        ValueError: If ``name`` is unknown or an argument is out of range.

    Equation:
        [EQ-MEAS-FUS-060].

    References:
        [EQ-MEAS-FUS-040], [EQ-MEAS-FUS-030], [EQ-MEAS-FUS-052].

    """
    known_number(alpha, "alpha")
    known_number(beta, "beta")
    known_number(kappa, "kappa")
    if name not in _RULES:
        raise ValueError(f"rule must be one of {_RULES}")
    if dimension < 1:
        raise ValueError("dimension must be at least one")
    if name == "cubature5":
        five = fifth_degree_rule(dimension)
        return GaussianRule(five.points, five.weights, five.weights)
    zero = (0.0,) * dimension
    if name == "cubature":
        c = math.sqrt(dimension)
        pts: list[Vector] = []
        for sign in (1.0, -1.0):
            for i in range(dimension):
                pts.append(tuple(sign * c if j == i else 0.0 for j in range(dimension)))
        w = (1.0 / (2.0 * dimension),) * (2 * dimension)
        return GaussianRule(tuple(pts), w, w)
    lam, mean_w, cov_w = unscented_weights(
        dimension, alpha=alpha, beta=beta, kappa=kappa
    )
    spread = math.sqrt(dimension + lam)
    upts: list[Vector] = [zero]
    for sign in (1.0, -1.0):
        for i in range(dimension):
            upts.append(
                tuple(sign * spread if j == i else 0.0 for j in range(dimension))
            )
    return GaussianRule(tuple(upts), mean_w, cov_w)


@dataclass(frozen=True)
class _Config:
    """Rule family, scheme and unscented parameters of one run.

    Attributes:
        rule: Rule name.
        scheme: ``"product"`` or ``"joint"``.
        alpha: Unscented spread.
        beta: Unscented prior parameter.
        kappa: Unscented secondary scaling.

    References:
        [EQ-MEAS-FUS-060].

    """

    rule: str
    scheme: str
    alpha: float
    beta: float
    kappa: float


@_equation("EQ-MEAS-FUS-060")
def _config(rule: str, scheme: str, alpha: float, beta: float, kappa: float) -> _Config:
    """Validate the rule family and the scheme.

    Args:
        rule: Rule name.
        scheme: Scheme name.
        alpha: Unscented spread.
        beta: Unscented prior parameter.
        kappa: Unscented secondary scaling.

    Returns:
        The configuration.

    Raises:
        ValueError: If the rule or the scheme is unknown.

    References:
        [EQ-MEAS-FUS-060]. No mathematical equation is evaluated.

    """
    if rule not in _RULES:
        raise ValueError(f"rule must be one of {_RULES}")
    if scheme not in _SCHEMES:
        raise ValueError(f"scheme must be one of {_SCHEMES}")
    return _Config(rule, scheme, alpha, beta, kappa)


@_equation("EQ-MEAS-FUS-060")
def _rule(config: _Config, dimension: int) -> GaussianRule:
    """Return the rule of a given dimension for the run.

    Args:
        config: The run configuration.
        dimension: Rule dimension.

    Returns:
        The rule.

    References:
        [EQ-MEAS-FUS-060]. No mathematical equation is evaluated.

    """
    return gaussian_rule(
        config.rule,
        dimension,
        alpha=config.alpha,
        beta=config.beta,
        kappa=config.kappa,
    )


@_equation("EQ-MEAS-FUS-060")
def _place(mean: Vector, covariance: Matrix, rule: GaussianRule) -> list[Vector]:
    """Return the points ``m + L xi`` of a rule.

    Args:
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P = L L'``.
        rule: The unit rule of the same dimension.

    Returns:
        The points; ``L`` is the lower Cholesky factor.

    Raises:
        ValueError: If the covariance is not positive semidefinite.

    References:
        [EQ-MEAS-FUS-060].

    """
    factor = cholesky_semidefinite(covariance)
    n = len(mean)
    return [
        tuple(
            mean[i] + math.fsum(factor[i][j] * xi[j] for j in range(n))
            for i in range(n)
        )
        for xi in rule.points
    ]


@_equation("EQ-MEAS-FUS-060")
def _block_diagonal(first: Matrix, second: Matrix) -> Matrix:
    """Return ``diag(first, second)``.

    Args:
        first: Upper-left block.
        second: Lower-right block.

    Returns:
        The block-diagonal matrix.

    References:
        [EQ-MEAS-FUS-060]. No mathematical equation is evaluated.

    """
    a, b = len(first), len(second)
    top = tuple(tuple(first[i]) + (0.0,) * b for i in range(a))
    bottom = tuple((0.0,) * a + tuple(second[i]) for i in range(b))
    return top + bottom


@_equation("EQ-MEAS-FUS-060")
@_source("REF-SARKKA-2012-BOOKLET", where="Algorithm 3.14", relation="background")
def _augmented_points(
    mean: Vector, covariance: Matrix, noise: Matrix, config: _Config
) -> tuple[list[Vector], list[Vector], Vector, Vector]:
    """Return the state parts, the noise parts and the weights of the points.

    Args:
        mean: State mean ``m``.
        covariance: State covariance ``P``.
        noise: Noise covariance ``Q`` or ``R``.
        config: The run configuration.

    Returns:
        ``(xs, zs, mean_weights, covariance_weights)``: the augmented point
        ``i`` is ``(xs[i], zs[i])``.

    Raises:
        ValueError: If a covariance is not positive semidefinite or the two
            rules of the product scheme disagree on the sum of their
            covariance weights.

    Equation:
        [EQ-MEAS-FUS-060].

    References:
        [EQ-MEAS-FUS-060]; the joint scheme is Algorithm 3.14 of
        [REF-SARKKA-2012-BOOKLET], the product scheme is derived here.

    """
    n, nz = len(mean), len(noise)
    if config.scheme == "joint":
        rule = _rule(config, n + nz)
        aug_mean = tuple(mean) + (0.0,) * nz
        pts = _place(aug_mean, _block_diagonal(covariance, noise), rule)
        return (
            [p[:n] for p in pts],
            [p[n:] for p in pts],
            rule.mean_weights,
            rule.covariance_weights,
        )
    rule_x, rule_z = _rule(config, n), _rule(config, nz)
    s_x, s_z = (
        math.fsum(rule_x.covariance_weights),
        math.fsum(rule_z.covariance_weights),
    )
    if abs(s_x - s_z) > _SUM_TOLERANCE:
        raise ValueError("the two rules must have equal covariance-weight sums")
    px = _place(mean, covariance, rule_x)
    pz = _place((0.0,) * nz, noise, rule_z)
    xs: list[Vector] = []
    zs: list[Vector] = []
    mw: list[float] = []
    cw: list[float] = []
    for i, x in enumerate(px):
        for j, z in enumerate(pz):
            wm_i, wc_i = rule_x.mean_weights[i], rule_x.covariance_weights[i]
            vm_j, vc_j = rule_z.mean_weights[j], rule_z.covariance_weights[j]
            xs.append(x)
            zs.append(z)
            mw.append(wm_i * vm_j)
            cw.append(wc_i * vm_j + wm_i * vc_j - s_x * wm_i * vm_j)
    return xs, zs, tuple(mw), tuple(cw)


@_equation("EQ-MEAS-FUS-060")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Algorithm 3.14, Equation (3.105) and the sums after it",
    relation="background",
)
def _transform(
    g: Callable[[Vector, Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    noise: Matrix,
    config: _Config,
) -> tuple[Vector, Matrix, Matrix]:
    """Return the image mean, covariance and state cross-covariance.

    Args:
        g: Map of the state and the noise.
        mean: State mean.
        covariance: State covariance.
        noise: Noise covariance.
        config: The run configuration.

    Returns:
        ``(mu, S, C)`` with ``C = sum W^c (X - m)(Y - mu)'`` over the state
        parts ``X``; no noise covariance is added.

    Raises:
        ValueError: If a shape disagrees or a covariance is not positive
            semidefinite.

    Equation:
        [EQ-MEAS-FUS-060].

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithm 3.14, Equation (3.105) and the
        sums after it].

    """
    xs, zs, mw, cw = _augmented_points(mean, covariance, noise, config)
    images = [_vector(g(x, z), "g(x, z)") for x, z in zip(xs, zs, strict=True)]
    width = len(images[0])
    if any(len(v) != width for v in images):
        raise ValueError("g must return vectors of one length")
    return _moments(xs, images, mean, mw, cw)


@_equation("EQ-MEAS-FUS-060")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 3.2.5, Algorithm 3.14; Section 3.3.1, Algorithm 3.20",
    review="locator_checked",
    relation="background",
    note=(
        "Gives non-additive Gaussian transform moment matching and the "
        "augmented unscented option. Other point rules are supplied separately."
    ),
)
@_scientific_method(
    "uncertis.augmented_transform", operation="uq.transform.gaussian_moment_transform"
)
def augmented_transform(
    g: Callable[[Vector, Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
    *,
    rule: str = "cubature",
    scheme: str = "product",
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[Vector, Matrix, Matrix]:
    """Approximate the moments of ``y = g(x, z)`` with ``x ~ N(m, P)``.

    ``z ~ N(0, Q)`` is independent of ``x``. The result is the Gaussian
    approximation of the joint law of ``x`` and ``y``: the mean ``mu``, the
    covariance ``S`` of ``y`` and the cross-covariance ``C`` of ``x`` and
    ``y``.

    Args:
        g: Map of the state and the noise, returning a vector.
        mean: State mean ``m``.
        covariance: State covariance ``P``, positive semidefinite.
        noise_covariance: Noise covariance ``Q``, positive semidefinite.
        rule: ``"cubature"``, ``"unscented"`` or ``"cubature5"``.
        scheme: ``"product"`` (derived here) or ``"joint"`` (the booklet).
        alpha: Unscented spread, used by ``"unscented"`` only.
        beta: Unscented prior parameter, used by ``"unscented"`` only.
        kappa: Unscented secondary scaling, used by ``"unscented"`` only.

    Returns:
        ``(mu, S, C)``.

    Raises:
        ValueError: If shapes disagree, a covariance is not positive
            semidefinite or the rule or scheme is unknown.

    Equation:
        [EQ-MEAS-FUS-060].

    References:
        [EQ-MEAS-FUS-060], [REF-SARKKA-2012-BOOKLET, Algorithm 3.14].

    """
    known_number(alpha, "alpha")
    known_number(beta, "beta")
    known_number(kappa, "kappa")
    m = _vector(mean, "mean")
    p = _matrix(covariance, "covariance")
    q = _matrix(noise_covariance, "noise_covariance")
    if len(p) != len(m) or len(p[0]) != len(m):
        raise ValueError("covariance must be n x n")
    if len(q[0]) != len(q):
        raise ValueError("noise_covariance must be square")
    return _transform(g, m, p, q, _config(rule, scheme, alpha, beta, kappa))


@dataclass(frozen=True)
class _Model:
    """Validated model of one run.

    Attributes:
        m0: Initial mean.
        p0: Initial covariance.
        q: Process-noise covariance.
        r: Observation-noise covariance.
        data: The observations, ``None`` for a step without one.
        config: Rule family and scheme.

    References:
        [EQ-MEAS-FUS-061].

    """

    m0: Vector
    p0: Matrix
    q: Matrix
    r: Matrix
    data: tuple[Sequence[float] | None, ...]
    config: _Config


@_equation("EQ-MEAS-FUS-061")
def _validate(
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
    config: _Config,
) -> _Model:
    """Check the shapes shared by the filter and the smoother.

    Args:
        process_covariance: ``Q``, square, any size.
        observation_covariance: ``R``, square, any size.
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``.
        observations: ``y_1 .. y_T``.
        config: Rule family and scheme.

    Returns:
        The validated model.

    Raises:
        ValueError: If shapes disagree or ``observations`` is empty.

    References:
        [EQ-MEAS-FUS-061]. No mathematical equation is evaluated.

    """
    m0 = _vector(initial_mean, "initial_mean")
    p0 = _matrix(initial_covariance, "initial_covariance")
    q = _matrix(process_covariance, "process_covariance")
    r = _matrix(observation_covariance, "observation_covariance")
    if len(p0) != len(m0) or len(p0[0]) != len(m0):
        raise ValueError("initial_covariance must be n x n")
    if len(q[0]) != len(q) or len(r[0]) != len(r):
        raise ValueError("noise covariances must be square")
    data = tuple(observations)
    if not data:
        raise ValueError("observations must be non-empty")
    return _Model(m0, p0, q, r, data, config)


@_equation("EQ-MEAS-FUS-061")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Algorithm 3.16 step 1, Algorithm 3.28 step 1 and Algorithm 4.4 steps 1 to 3",
    relation="background",
)
def _predict(
    f: Callable[[Vector, Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    model: _Model,
) -> tuple[Vector, Matrix, Matrix]:
    """Prediction through ``f(x, q)``.

    Args:
        f: Transition map.
        mean: Filtered mean.
        covariance: Filtered covariance.
        model: The validated model.

    Returns:
        ``(m^-, P^-, D)``; no ``Q`` is added.

    Raises:
        ValueError: If ``f`` does not return the state dimension.

    Equation:
        [EQ-MEAS-FUS-061].

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithm 3.16 step 1, Algorithm 3.28 step
        1 and Algorithm 4.4 steps 1 to 3].

    """
    mu, spread, cross = _transform(f, mean, covariance, model.q, model.config)
    if len(mu) != len(mean):
        raise ValueError("f must return a vector of the state dimension")
    return mu, _symmetric(spread), cross


@_equation("EQ-MEAS-FUS-061")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Algorithm 3.16 step 2 and Algorithm 3.28 step 2",
    relation="background",
)
def _update(
    h: Callable[[Vector, Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    model: _Model,
    y: Vector,
) -> tuple[Vector, Matrix, float]:
    """Measurement update through ``h(x, r)``.

    Args:
        h: Observation map.
        mean: Predicted mean.
        covariance: Predicted covariance.
        model: The validated model.
        y: Observation.

    Returns:
        ``(m_k, P_k, log N(y; mu, S))``.

    Raises:
        ValueError: If ``h`` does not match the observation or ``S`` is not
            positive definite.

    Equation:
        [EQ-MEAS-FUS-061].

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithm 3.16 step 2 and Algorithm 3.28
        step 2].

    """
    n = len(mean)
    mu, s, cross = _transform(h, mean, covariance, model.r, model.config)
    m = len(mu)
    if m != len(y):
        raise ValueError("h and the observation must share one dimension")
    s = _symmetric(s)
    gain = _right_divide(cross, s)
    v = tuple(a - b for a, b in zip(y, mu, strict=True))
    new_mean = tuple(
        mean[i] + math.fsum(gain[i][j] * v[j] for j in range(m)) for i in range(n)
    )
    ks = tuple(
        tuple(math.fsum(gain[i][a] * s[a][b] for a in range(m)) for b in range(m))
        for i in range(n)
    )
    new_cov = _symmetric(
        tuple(
            tuple(
                covariance[i][j] - math.fsum(ks[i][a] * gain[j][a] for a in range(m))
                for j in range(n)
            )
            for i in range(n)
        )
    )
    quad = math.fsum(a * b for a, b in zip(v, solve_spd(s, v), strict=True))
    loglik = -0.5 * (m * _LOG_TWO_PI + log_det_spd(s) + quad)
    return new_mean, new_cov, loglik


@_equation("EQ-MEAS-FUS-061")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Algorithms 3.16 and 3.28",
    relation="background",
)
def _forward(
    transition: Callable[[Vector, Vector], Sequence[float]],
    observe: Callable[[Vector, Vector], Sequence[float]],
    model: _Model,
) -> CubatureFiltered:
    """Run the forward pass over all observations.

    Args:
        transition: Map ``f(x, q)``.
        observe: Map ``h(x, r)``.
        model: The validated model.

    Returns:
        Filtered and predicted moments and the log-likelihood.

    Raises:
        ValueError: If a covariance loses positive (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-061].

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithms 3.16 and 3.28].

    """
    f_means: list[Vector] = [model.m0]
    f_covs: list[Matrix] = [model.p0]
    p_means: list[Vector] = []
    p_covs: list[Matrix] = []
    total = 0.0
    for obs in model.data:
        pm, pc, _ = _predict(transition, f_means[-1], f_covs[-1], model)
        p_means.append(pm)
        p_covs.append(pc)
        if obs is None:
            f_means.append(pm)
            f_covs.append(pc)
        else:
            mk, pk, term = _update(observe, pm, pc, model, _vector(obs, "obs"))
            f_means.append(mk)
            f_covs.append(pk)
            total += term
    return CubatureFiltered(
        tuple(f_means), tuple(f_covs), tuple(p_means), tuple(p_covs), total
    )


@_equation("EQ-MEAS-FUS-061")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 3.3.2, Algorithm 3.22",
    review="locator_checked",
    relation="background",
    note=(
        "Gives non-additive Gaussian prediction and measurement moment "
        "matching. The library supplies the selected point rule."
    ),
)
@_scientific_method(
    "uncertis.non_additive_kalman_filter",
    operation="uq.filter.nonadditive_gaussian_filter",
)
def non_additive_kalman_filter(
    transition: Callable[[Vector, Vector], Sequence[float]],
    observe: Callable[[Vector, Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
    *,
    rule: str = "cubature",
    scheme: str = "product",
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> CubatureFiltered:
    """Run a Gaussian filter for ``x_k = f(x_(k-1), q)``, ``y_k = h(x_k, r)``.

    Prediction: the augmented points of ``(x, q)`` through ``f`` give
    ``m^-`` and ``P^-`` with no ``Q`` added. Update: the augmented points of
    ``(x, r)`` through ``h`` give ``mu``, ``S`` (no ``R`` added) and ``C``,
    then ``K = C S^-1``, ``m = m^- + K (y - mu)`` and ``P = P^- - K S K'``.

    Args:
        transition: Map ``f(x, q)`` returning the state dimension.
        observe: Map ``h(x, r)``.
        process_covariance: ``Q``, positive semidefinite, any size.
        observation_covariance: ``R``, positive semidefinite, any size.
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``, positive semidefinite.
        observations: ``y_1 .. y_T``; ``None`` for a step without one.
        rule: ``"cubature"``, ``"unscented"`` or ``"cubature5"``.
        scheme: ``"product"`` (derived here) or ``"joint"`` (the booklet).
        alpha: Unscented spread, used by ``"unscented"`` only.
        beta: Unscented prior parameter, used by ``"unscented"`` only.
        kappa: Unscented secondary scaling, used by ``"unscented"`` only.

    Returns:
        Filtered and predicted moments and the log-likelihood.

    Raises:
        ValueError: If shapes disagree, ``observations`` is empty, the rule
            or scheme is unknown or a covariance loses positive
            (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-061].

    References:
        [EQ-MEAS-FUS-061], [REF-SARKKA-2012-BOOKLET, Section 3.3.2, Algorithm 3.22;
        Algorithm 3.16 and Algorithm 3.28].

    """
    known_number(alpha, "alpha")
    known_number(beta, "beta")
    known_number(kappa, "kappa")
    model = _validate(
        process_covariance,
        observation_covariance,
        initial_mean,
        initial_covariance,
        observations,
        _config(rule, scheme, alpha, beta, kappa),
    )
    return _forward(transition, observe, model)


@_equation("EQ-MEAS-FUS-061")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 3.3.2, Algorithm 3.22; Section 4.3.1, Algorithm 4.6",
    review="locator_checked",
    relation="background",
    note=(
        "Gives Gaussian filtering and the non-additive smoothing recursion "
        "using a state-noise integral."
    ),
)
@_scientific_method(
    "uncertis.non_additive_rts_smoother",
    operation="uq.smoother.nonadditive_gaussian_smoother",
)
def non_additive_rts_smoother(
    transition: Callable[[Vector, Vector], Sequence[float]],
    observe: Callable[[Vector, Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
    *,
    rule: str = "cubature",
    scheme: str = "product",
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> CubatureSmoothed:
    """Run the non-additive filter and the augmented Rauch-Tung-Striebel smoother.

    The backward pass starts at ``m^s_T = m_T``, ``P^s_T = P_T``. For
    ``k = T - 1 .. 0`` the augmented points of ``(x_k, q_k)`` at the filtered
    moments give ``m^-_(k+1)``, ``P^-_(k+1)`` and the cross-covariance
    ``D_(k+1) = sum W^c (X_x - m_k)(f(X_x, X_q) - m^-_(k+1))'``, then
    ``G_k = D_(k+1) (P^-_(k+1))^-1``, ``m^s_k = m_k + G_k (m^s_(k+1) -
    m^-_(k+1))`` and ``P^s_k = P_k + G_k (P^s_(k+1) - P^-_(k+1)) G_k'``.

    Args:
        transition: Map ``f(x, q)`` returning the state dimension.
        observe: Map ``h(x, r)``.
        process_covariance: ``Q``, positive semidefinite, any size.
        observation_covariance: ``R``, positive semidefinite, any size.
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``, positive semidefinite.
        observations: ``y_1 .. y_T``; ``None`` for a step without one.
        rule: ``"cubature"``, ``"unscented"`` or ``"cubature5"``.
        scheme: ``"product"`` (derived here) or ``"joint"`` (the booklet).
        alpha: Unscented spread, used by ``"unscented"`` only.
        beta: Unscented prior parameter, used by ``"unscented"`` only.
        kappa: Unscented secondary scaling, used by ``"unscented"`` only.

    Returns:
        Filtered, predicted and smoothed moments, the smoother gains and the
        log-likelihood.

    Raises:
        ValueError: If shapes disagree, ``observations`` is empty, the rule
            or scheme is unknown or a covariance loses positive
            (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-061].

    References:
        [EQ-MEAS-FUS-061], [REF-SARKKA-2012-BOOKLET, Section 3.3.2, Algorithm 3.22;
        Section 4.3.1, Algorithm 4.6; Algorithm 4.4 and Algorithm 4.9].

    """
    known_number(alpha, "alpha")
    known_number(beta, "beta")
    known_number(kappa, "kappa")
    model = _validate(
        process_covariance,
        observation_covariance,
        initial_mean,
        initial_covariance,
        observations,
        _config(rule, scheme, alpha, beta, kappa),
    )
    forward = _forward(transition, observe, model)
    n = len(model.m0)
    steps = len(model.data)
    s_means: list[Vector] = [forward.filtered_means[steps]]
    s_covs: list[Matrix] = [forward.filtered_covariances[steps]]
    gains: list[Matrix] = []
    for k in range(steps - 1, -1, -1):
        mean_k, cov_k = forward.filtered_means[k], forward.filtered_covariances[k]
        pm, pc, cross = _predict(transition, mean_k, cov_k, model)
        gain = _right_divide(cross, pc)
        shift = tuple(a - b for a, b in zip(s_means[0], pm, strict=True))
        mean_s = tuple(
            mean_k[i] + math.fsum(gain[i][j] * shift[j] for j in range(n))
            for i in range(n)
        )
        diff = tuple(
            tuple(s_covs[0][i][j] - pc[i][j] for j in range(n)) for i in range(n)
        )
        gd = tuple(
            tuple(
                math.fsum(gain[i][a] * diff[a][b] for a in range(n)) for b in range(n)
            )
            for i in range(n)
        )
        cov_s = _symmetric(
            tuple(
                tuple(
                    cov_k[i][j] + math.fsum(gd[i][a] * gain[j][a] for a in range(n))
                    for j in range(n)
                )
                for i in range(n)
            )
        )
        s_means.insert(0, mean_s)
        s_covs.insert(0, cov_s)
        gains.insert(0, gain)
    return CubatureSmoothed(
        forward.filtered_means,
        forward.filtered_covariances,
        forward.predicted_means,
        forward.predicted_covariances,
        tuple(s_means),
        tuple(s_covs),
        tuple(gains),
        forward.log_likelihood,
    )
