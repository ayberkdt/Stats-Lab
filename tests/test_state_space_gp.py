"""Tests of the state-space Gaussian process regression on a line.

Every expected value comes from a source that does not import the code under
test:

- the Matern covariance from its closed form with ``mpmath.besselk`` (40
  digits) and the polynomial-times-exponential forms of the half-integer
  cases;
- the Gaussian log likelihood, the posterior mean and the posterior variance
  from a dense ``mpmath`` linear solve and determinant of the covariance
  matrix assembled from that closed form (``-1/2 y' K^-1 y - 1/2 log det K -
  n/2 log(2 pi)``, ``K_f K^-1 y``, ``k(0) - k_*' K^-1 k_*``);
- the matrix exponential ``mpmath.expm`` for the transition matrices;
- central differences, in 40-digit arithmetic, of that dense likelihood for the
  gradient;
- the independently written dense Gaussian process of the library
  (``gaussian_process_log_marginal_likelihood`` with its documented
  parametrization) as a second implementation;
- closed forms derived by hand (one observation of a Matern 1/2 process,
  observations separated by more than the correlation length).

Tolerances are stated at each assertion and follow the conditioning of the
case. None was loosened to make a test pass.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from uncertis.numerics.linalg import SymmetricSemiseparable
from uncertis.uq.surrogates import (
    StateSpaceGPPosterior,
    StateSpaceKernel,
    StateSpaceModel,
    gaussian_process_log_marginal_likelihood,
    kernel_value,
    matern_kernel,
    product_kernel,
    semiseparable_gp_covariance,
    semiseparable_gp_log_likelihood,
    state_space_gp_log_likelihood,
    state_space_gp_log_likelihood_gradient,
    state_space_gp_posterior,
    sum_kernel,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

F = Fraction
EPS = 2.0**-52
REFERENCE_DIGITS = 40
mpmath.mp.dps = REFERENCE_DIGITS


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mpmath.mp.dps = REFERENCE_DIGITS


LOG_TWO_PI = mpmath.log(2 * mpmath.pi)


# ---------------------------------------------------------------------------
# Kernel specifications: the library kernel and its closed-form reference
# ---------------------------------------------------------------------------

Spec = tuple[Any, ...]


def matern(nu: Fraction) -> Spec:
    """Return the specification of a Matern kernel of smoothness ``nu``."""
    return ("matern", nu)


def make_kernel(spec: Spec) -> StateSpaceKernel:
    """Build the library kernel of a specification."""
    if spec[0] == "matern":
        return matern_kernel(spec[1])
    parts = [make_kernel(child) for child in spec[1:]]
    return sum_kernel(*parts) if spec[0] == "sum" else product_kernel(*parts)


def parameter_count(spec: Spec) -> int:
    """Return the number of parameters of a specification."""
    if spec[0] == "matern":
        return 2
    return sum(parameter_count(child) for child in spec[1:])


def matern_reference(nu: Fraction, variance: Any, length: Any, tau: Any) -> Any:
    """Return the closed-form Matern covariance in 40-digit arithmetic.

    ``k(tau) = variance 2^(1-nu) / Gamma(nu) x^nu K_nu(x)`` with
    ``x = sqrt(2 nu) |tau| / ell`` and ``k(0) = variance``.
    """
    order = mpmath.mpf(nu.numerator) / nu.denominator
    lag = abs(mpmath.mpf(tau))
    if lag == 0:
        return mpmath.mpf(variance)
    x = mpmath.sqrt(2 * order) * lag / mpmath.mpf(length)
    return (
        mpmath.mpf(variance)
        * 2 ** (1 - order)
        / mpmath.gamma(order)
        * x**order
        * mpmath.besselk(order, x)
    )


def reference_covariance(spec: Spec, parameters: Sequence[Any], tau: Any) -> Any:
    """Return ``k(tau)`` of a specification: sums add, products multiply."""
    value, rest = _evaluate(spec, list(parameters), tau)
    assert not rest
    return value


def _evaluate(spec: Spec, parameters: list[Any], tau: Any) -> tuple[Any, list[Any]]:
    """Evaluate a specification, consuming its parameters from the front."""
    if spec[0] == "matern":
        return (
            matern_reference(spec[1], parameters[0], parameters[1], tau),
            parameters[2:],
        )
    rest = parameters
    values = []
    for child in spec[1:]:
        value, rest = _evaluate(child, rest, tau)
        values.append(value)
    if spec[0] == "sum":
        return sum(values, mpmath.mpf(0)), rest
    result = mpmath.mpf(1)
    for value in values:
        result *= value
    return result, rest


M12, M32, M52, M72 = (matern(F(2 * p + 1, 2)) for p in range(4))
SUM_CASE = ("sum", M12, M52)
PRODUCT_CASE = ("prod", M32, M12)
NESTED_CASE = ("prod", ("sum", M12, M32), M52)

# (label, specification, positive parameters in the order of parameter_names)
CASES: list[tuple[str, Spec, list[float]]] = [
    ("matern 1/2", M12, [1.7, 0.8]),
    ("matern 3/2", M32, [1.7, 1.1]),
    ("matern 5/2", M52, [1.7, 1.4]),
    ("matern 7/2", M72, [0.9, 1.6]),
    ("sum", SUM_CASE, [0.8, 0.6, 1.2, 1.3]),
    ("product", PRODUCT_CASE, [1.3, 1.2, 0.9, 0.7]),
    ("sum in product", NESTED_CASE, [0.6, 0.5, 0.9, 1.1, 1.4, 1.3]),
]


def dataset(
    seed: int, count: int, *, low: float = 0.05, high: float = 0.6
) -> tuple[list[float], list[float]]:
    """Return sorted irregular times and values."""
    rng = random.Random(seed)
    times = [rng.uniform(0.0, 1.0)]
    for _ in range(count - 1):
        times.append(times[-1] + rng.uniform(low, high))
    return times, [rng.uniform(-2.0, 2.0) for _ in range(count)]


def to_mp(value: Any) -> Any:
    """Return the exact ``mpf`` of a float."""
    return mpmath.mpf(value)


# ---------------------------------------------------------------------------
# Dense references
# ---------------------------------------------------------------------------


def dense_matrix(
    spec: Spec,
    parameters: Sequence[Any],
    left: Sequence[Any],
    right: Sequence[Any],
    noise: Any = 0,
) -> Any:
    """Return ``k(left_i - right_j)`` (plus ``noise`` where the times coincide)."""
    matrix = mpmath.matrix(len(left), len(right))
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            matrix[i, j] = reference_covariance(spec, parameters, to_mp(a) - to_mp(b))
    if noise != 0:
        for i in range(len(left)):
            matrix[i, i] += to_mp(noise)
    return matrix


def dense_log_likelihood(
    spec: Spec,
    parameters: Sequence[Any],
    noise: Any,
    times: Sequence[float],
    values: Sequence[float | None],
) -> Any:
    """Return the dense Gaussian log likelihood of the observed entries.

    Entries with value ``None`` are dropped.
    """
    kept = [(t, v) for t, v in zip(times, values, strict=True) if v is not None]
    if not kept:
        return mpmath.mpf(0)
    ts = [t for t, _ in kept]
    y = mpmath.matrix([to_mp(v) for _, v in kept])
    matrix = dense_matrix(spec, parameters, ts, ts, noise)
    solution = mpmath.lu_solve(matrix, y)
    quadratic = sum(y[i] * solution[i] for i in range(len(kept)))
    return -(quadratic + mpmath.log(mpmath.det(matrix)) + len(kept) * LOG_TWO_PI) / 2


def dense_posterior(
    spec: Spec,
    parameters: Sequence[Any],
    noise: Any,
    times: Sequence[float],
    values: Sequence[float | None],
    queries: Sequence[float],
) -> list[tuple[Any, Any]]:
    """Return the dense posterior ``(mean, variance)`` of the latent process.

    ``mean = k_*' (K_f + s I)^-1 y`` and
    ``variance = k(0) - k_*' (K_f + s I)^-1 k_*`` with the observed entries.
    """
    kept = [(t, v) for t, v in zip(times, values, strict=True) if v is not None]
    ts = [t for t, _ in kept]
    y = mpmath.matrix([to_mp(v) for _, v in kept])
    matrix = dense_matrix(spec, parameters, ts, ts, noise)
    alpha = mpmath.lu_solve(matrix, y)
    prior = reference_covariance(spec, parameters, 0)
    result = []
    for q in queries:
        cross = mpmath.matrix(
            [reference_covariance(spec, parameters, to_mp(q) - to_mp(t)) for t in ts]
        )
        weights = mpmath.lu_solve(matrix, cross)
        mean = sum(cross[i] * alpha[i] for i in range(len(ts)))
        variance = prior - sum(cross[i] * weights[i] for i in range(len(ts)))
        result.append((mean, variance))
    return result


def prior_variance(spec: Spec, parameters: Sequence[float]) -> float:
    """Return ``k(0)`` of a specification from the closed forms."""
    return float(reference_covariance(spec, [to_mp(p) for p in parameters], 0))


def relative(value: float, expected: Any, floor: float = 1.0) -> float:
    """Return ``|value - expected| / max(|expected|, floor)`` as a float."""
    return float(abs(mpmath.mpf(value) - expected) / max(abs(expected), floor))


# ---------------------------------------------------------------------------
# Kernels in state-space form
# ---------------------------------------------------------------------------


class TestMaternKernel(unittest.TestCase):
    """The Matern kernel: covariance, state-space matrices, transition, refusals."""

    def test_covariance_matches_the_closed_form_for_every_smoothness(self) -> None:
        """``covariance`` equals the Bessel closed form for nu = 1/2 ... 13/2.

        Lags 0, 1e-8, 1e-3, 0.5, 2, 10, 40 and -3 (the kernel is even);
        variance 2.1 and length 1.3; reference ``mpmath.besselk`` at 40
        digits. Observed relative error at most 1.6e-14 (nu = 7/2, lag 40,
        where ``exp(-lambda tau)`` is 1e-13 of the variance); the bound is
        1e-13 relative, except lag 0 which must be exactly the variance.
        """
        lags = [0.0, 1e-8, 1e-3, 0.5, 2.0, 10.0, 40.0, -3.0]
        for order in range(7):
            nu = F(2 * order + 1, 2)
            kernel = matern_kernel(nu)
            for lag in lags:
                value = kernel.covariance([2.1, 1.3], lag)
                expected = matern_reference(nu, 2.1, 1.3, lag)
                with self.subTest(nu=nu, lag=lag):
                    if lag == 0.0:
                        self.assertEqual(value, 2.1)
                    else:
                        self.assertLessEqual(
                            abs(mpmath.mpf(value) / expected - 1), 1e-13
                        )

    def test_low_order_closed_forms(self) -> None:
        """Matern 1/2, 3/2 and 5/2 against their elementary expressions.

        ``s e^-x``, ``s (1 + x) e^-x`` and ``s (1 + x + x^2/3) e^-x`` with
        ``x = sqrt(2 nu) |tau| / ell`` (Rasmussen and Williams, section 4.2);
        evaluated in 40 digits, bound 1e-13 relative.
        """
        for nu, polynomial in (
            (F(1, 2), lambda x: 1),
            (F(3, 2), lambda x: 1 + x),
            (F(5, 2), lambda x: 1 + x + x * x / 3),
        ):
            kernel = matern_kernel(nu)
            for tau in (0.01, 0.4, 1.0, 3.5):
                x = mpmath.sqrt(2 * mpmath.mpf(nu.numerator) / nu.denominator) * (
                    mpmath.mpf(tau) / mpmath.mpf(0.9)
                )
                expected = mpmath.mpf(1.6) * polynomial(x) * mpmath.exp(-x)
                with self.subTest(nu=nu, tau=tau):
                    self.assertLessEqual(
                        abs(kernel.covariance([1.6, 0.9], tau) / expected - 1), 1e-13
                    )

    def test_agrees_with_the_library_kernel_value(self) -> None:
        """Matern 3/2 and 5/2 agree with ``kernel_value`` of the dense route.

        ``kernel_value("matern32", ...)`` is a separate implementation of the
        same formula in floats; agreement to 1e-14 relative.
        """
        for name, nu in (("matern32", F(3, 2)), ("matern52", F(5, 2))):
            kernel = matern_kernel(nu)
            for tau in (0.0, 0.3, 1.7, 6.0):
                with self.subTest(kernel=name, tau=tau):
                    expected = kernel_value(name, [tau], [0.0], [1.3], 2.1)
                    self.assertLessEqual(
                        abs(kernel.covariance([2.1, 1.3], tau) - expected), 1e-14 * 2.1
                    )

    def test_description(self) -> None:
        """Names, parameter names and state dimensions follow ``nu = p + 1/2``."""
        for order in range(7):
            kernel = matern_kernel(F(2 * order + 1, 2))
            with self.subTest(order=order):
                self.assertEqual(kernel.parameter_names, ("variance", "length_scale"))
                self.assertEqual(kernel.state_dimension, order + 1)
                self.assertEqual(kernel.name, f"matern({2 * order + 1}/2)")
        self.assertEqual(matern_kernel(1.5).name, matern_kernel(F(3, 2)).name)
        self.assertEqual(matern_kernel(2.5).state_dimension, 3)

    def test_drift_is_the_companion_matrix_of_the_power_of_the_root(self) -> None:
        """``F`` is the companion matrix of ``(s + lambda)^(p+1)``.

        Superdiagonal ones, last row ``-C(p+1, k) lambda^(p+1-k)`` with
        ``lambda = sqrt(2 nu) / ell`` (binomial expansion, by hand). The
        reference binomials are exact integers and ``lambda`` is a 40-digit
        number; bound 1e-15 relative per entry.
        """
        for order in range(7):
            nu = F(2 * order + 1, 2)
            model = matern_kernel(nu).state_space([1.7, 1.3])
            lam = mpmath.sqrt(
                2 * (mpmath.mpf(nu.numerator) / nu.denominator)
            ) / mpmath.mpf(1.3)
            size = order + 1
            self.assertIsInstance(model, StateSpaceModel)
            for i in range(size):
                for j in range(size):
                    if i < order:
                        expected = 1.0 if j == i + 1 else 0.0
                        with self.subTest(order=order, i=i, j=j):
                            self.assertEqual(model.drift[i][j], expected)
                    else:
                        expected_value = -math.comb(size, j) * lam ** (size - j)
                        with self.subTest(order=order, i=i, j=j):
                            self.assertLessEqual(
                                abs(mpmath.mpf(model.drift[i][j]) / expected_value - 1),
                                1e-15,
                            )
            self.assertEqual(model.measurement, (1.0,) + (0.0,) * order)

    def test_stationary_covariance_solves_the_lyapunov_equation(self) -> None:
        """``F P + P F' + Q_c = 0`` with ``Q_c`` zero except its last diagonal entry.

        Every entry of ``F P + P F'`` other than the last diagonal one
        vanishes (relative to ``max|F| max|P|``, bound 1e-13); the last
        diagonal entry equals ``-q`` with the spectral constant
        ``q = variance 2 sqrt(pi) Gamma(nu + 1/2) (2 nu)^nu / (Gamma(nu)
        ell^(2 nu))`` of the Matern spectral density (Rasmussen and Williams,
        eq. 4.15), bound 1e-11 relative. ``P`` is exactly symmetric, ``P_00 =
        variance`` and its eigenvalues (``mpmath.eigsy`` of the exact floats)
        are all positive.
        """
        variance, length = 1.7, 1.3
        for order in range(7):
            nu = mpmath.mpf(2 * order + 1) / 2
            model = matern_kernel(F(2 * order + 1, 2)).state_space([variance, length])
            size = order + 1
            drift = mpmath.matrix(model.drift)
            stationary = mpmath.matrix(model.stationary_covariance)
            residual = drift * stationary + stationary * drift.T
            scale = max(abs(v) for v in drift) * max(abs(v) for v in stationary)
            q = (
                mpmath.mpf(variance)
                * 2
                * mpmath.sqrt(mpmath.pi)
                * mpmath.gamma(nu + mpmath.mpf(1) / 2)
                * (2 * nu) ** nu
                / (mpmath.gamma(nu) * mpmath.mpf(length) ** (2 * nu))
            )
            with self.subTest(order=order):
                for i in range(size):
                    for j in range(size):
                        if (i, j) != (order, order):
                            self.assertLessEqual(abs(residual[i, j]) / scale, 1e-13)
                self.assertLessEqual(abs(residual[order, order] / (-q) - 1), 1e-11)
                self.assertEqual(model.stationary_covariance[0][0], variance)
                for i in range(size):
                    for j in range(size):
                        self.assertEqual(
                            model.stationary_covariance[i][j],
                            model.stationary_covariance[j][i],
                        )
                eigenvalues = mpmath.eigsy(stationary, eigvals_only=True)
                self.assertGreater(min(eigenvalues), 0)

    def test_variance_of_the_process_is_the_corner_of_p(self) -> None:
        """``h' P h`` equals the variance parameter for every smoothness."""
        for order in range(7):
            model = matern_kernel(F(2 * order + 1, 2)).state_space([0.37, 2.9])
            with self.subTest(order=order):
                self.assertEqual(
                    model.measurement[0] ** 2 * model.stationary_covariance[0][0], 0.37
                )

    def test_transition_matches_the_matrix_exponential(self) -> None:
        """``transition(step)`` equals ``mpmath.expm(F step)`` of the companion matrix.

        The companion matrix is assembled in this file in 40 digits from the
        binomial expansion; steps 1e-6, 0.1, 1, 4. Observed normwise relative
        error: below 5e-16 for nu up to 5/2, 4e-15 for nu = 7/2, 2e-14 for
        nu = 9/2 (step 4), 1.7e-12 for nu = 11/2 (step 4) and 5.1e-12 for
        nu = 13/2 (step 4). The loss for high smoothness comes from the
        powers of the nilpotent part of ``F`` computed in floating point,
        whose entries cancel. Bounds: 1e-13 for nu up to 9/2 and 2e-11 for
        nu = 11/2 and 13/2 (about four times the observed worst).
        """
        for order in range(7):
            nu = mpmath.mpf(2 * order + 1) / 2
            lam = mpmath.sqrt(2 * nu) / mpmath.mpf(1.3)
            size = order + 1
            drift = mpmath.zeros(size, size)
            for i in range(order):
                drift[i, i + 1] = 1
            for k in range(size):
                drift[order, k] = -math.comb(size, k) * lam ** (size - k)
            kernel = matern_kernel(F(2 * order + 1, 2))
            for step in (1e-6, 0.1, 1.0, 4.0):
                expected = mpmath.expm(drift * mpmath.mpf(step))
                result = kernel.transition([1.7, 1.3], step)
                top = max(abs(v) for v in expected)
                worst = max(
                    abs(mpmath.mpf(result[i][j]) - expected[i, j])
                    for i in range(size)
                    for j in range(size)
                )
                with self.subTest(order=order, step=step):
                    self.assertLessEqual(
                        float(worst / top), 1e-13 if order <= 4 else 2e-11
                    )

    def test_transition_semigroup_and_identity(self) -> None:
        """``A(0) = I`` exactly and ``A(s + t) = A(s) A(t)``.

        The product is formed exactly (rationals of the floats); the bound
        is relative to the largest entry of ``A(s + t)``: 1e-13 for nu up to
        9/2 and 2e-11 for nu = 11/2 and 13/2, the same loss as against
        ``mpmath.expm`` (see the test of the transition).
        """
        for order in range(7):
            kernel = matern_kernel(F(2 * order + 1, 2))
            size = order + 1
            identity = tuple(
                tuple(1.0 if i == j else 0.0 for j in range(size)) for i in range(size)
            )
            self.assertEqual(kernel.transition([1.7, 1.3], 0.0), identity)
            for s, t in ((0.1, 0.25), (1.0, 2.0), (0.01, 3.0)):
                a = kernel.transition([1.7, 1.3], s)
                b = kernel.transition([1.7, 1.3], t)
                c = kernel.transition([1.7, 1.3], s + t)
                top = max(abs(v) for row in c for v in row)
                with self.subTest(order=order, s=s, t=t):
                    for i in range(size):
                        for j in range(size):
                            product = sum(
                                (F(a[i][k]) * F(b[k][j]) for k in range(size)), F(0)
                            )
                            self.assertLessEqual(
                                abs(float(product) - c[i][j]),
                                (1e-13 if order <= 4 else 2e-11) * top,
                            )

    def test_nu_is_validated(self) -> None:
        """Only half-integers 1/2 ... 13/2 are admitted.

        Rejected: integers, quarter integers, 15/2, zero and negative values
        raise ``ValueError``; NaN too. Non-numbers raise ``TypeError``.
        Accepted spellings: floats and Fractions of the same value.
        """
        for bad in (1, 2.0, 0.25, 7.5, 0, 0.0, -0.5, -1.5, 3.0, F(1, 3), 100.5):
            with self.subTest(nu=bad), self.assertRaises(ValueError):
                matern_kernel(bad)
        with self.assertRaises(ValueError):
            matern_kernel(math.nan)
        for bad in ("1.5", None, True, [1.5], 1 + 0j):
            with self.subTest(nu=bad), self.assertRaises(TypeError):
                matern_kernel(bad)  # type: ignore[arg-type]
        for good in (0.5, F(1, 2), 6.5, F(13, 2)):
            self.assertIsInstance(matern_kernel(good), StateSpaceKernel)

    def test_infinite_nu_is_a_value_error(self) -> None:
        """An infinite ``nu`` is not an admissible half-integer: ``ValueError``.

        The docstring lists ``ValueError`` for every ``nu`` that is not one of
        the admissible half-integers.
        """
        for bad in (math.inf, -math.inf):
            with self.subTest(nu=bad), self.assertRaises(ValueError):
                matern_kernel(bad)

    def test_parameters_are_validated(self) -> None:
        """Wrong counts, nonpositive, nonfinite, bool, string and non-sequences.

        Applies to ``state_space``, ``transition`` and ``covariance``.
        """
        kernel = matern_kernel(F(3, 2))
        calls = (
            lambda p: kernel.state_space(p),
            lambda p: kernel.transition(p, 0.5),
            lambda p: kernel.covariance(p, 0.5),
        )
        for call in calls:
            for bad in (
                [1.0],
                [1.0, 1.0, 1.0],
                [],
                [0.0, 1.0],
                [1.0, -1.0],
                [-2.0, 3.0],
            ):
                with self.subTest(parameters=bad), self.assertRaises(ValueError):
                    call(bad)
            for bad in ([math.nan, 1.0], [1.0, math.inf]):
                with self.subTest(parameters=bad), self.assertRaises(ValueError):
                    call(bad)
            for bad in ([True, 1.0], ["1", 1.0], [None, 1.0], "ab", 3.0, None):
                with self.subTest(parameters=bad), self.assertRaises(TypeError):
                    call(bad)  # type: ignore[arg-type]

    def test_lag_and_step_are_validated(self) -> None:
        """``covariance`` refuses a nonfinite lag; ``transition`` a negative step."""
        kernel = matern_kernel(F(5, 2))
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(lag=bad), self.assertRaises(ValueError):
                kernel.covariance([1.0, 1.0], bad)
            with self.subTest(step=bad), self.assertRaises(ValueError):
                kernel.transition([1.0, 1.0], bad)
        with self.assertRaises(ValueError):
            kernel.transition([1.0, 1.0], -0.1)
        for bad in (True, "1", None):
            with self.subTest(argument=bad):
                with self.assertRaises(TypeError):
                    kernel.covariance([1.0, 1.0], bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    kernel.transition([1.0, 1.0], bad)  # type: ignore[arg-type]


class TestCombinedKernels(unittest.TestCase):
    """Sums and products of kernels, and nesting."""

    def test_sum_covariance_names_and_dimension(self) -> None:
        """Sum: covariance is the sum of the terms; names and dimensions follow.

        References: closed-form Matern values of the two terms at 40 digits;
        bound 1e-13 relative.
        """
        kernel = sum_kernel(matern_kernel(0.5), matern_kernel(2.5))
        self.assertEqual(
            kernel.parameter_names,
            ("0.variance", "0.length_scale", "1.variance", "1.length_scale"),
        )
        self.assertEqual(kernel.state_dimension, 1 + 3)
        self.assertEqual(kernel.name, "(matern(1/2) + matern(5/2))")
        parameters = [0.8, 0.6, 1.2, 1.3]
        for lag in (0.0, 0.2, 1.0, 5.0, -2.0):
            expected = matern_reference(F(1, 2), 0.8, 0.6, lag) + matern_reference(
                F(5, 2), 1.2, 1.3, lag
            )
            with self.subTest(lag=lag):
                self.assertLessEqual(
                    abs(mpmath.mpf(kernel.covariance(parameters, lag)) / expected - 1),
                    1e-13,
                )

    def test_product_covariance_names_and_dimension(self) -> None:
        """Product: covariance is the product; state dimension is the product."""
        kernel = product_kernel(matern_kernel(1.5), matern_kernel(0.5))
        self.assertEqual(
            kernel.parameter_names,
            ("0.variance", "0.length_scale", "1.variance", "1.length_scale"),
        )
        self.assertEqual(kernel.state_dimension, 2 * 1)
        self.assertEqual(kernel.name, "(matern(3/2) * matern(1/2))")
        parameters = [1.3, 1.2, 0.9, 0.7]
        for lag in (0.0, 0.2, 1.0, 5.0, -2.0):
            expected = matern_reference(F(3, 2), 1.3, 1.2, lag) * matern_reference(
                F(1, 2), 0.9, 0.7, lag
            )
            with self.subTest(lag=lag):
                self.assertLessEqual(
                    abs(mpmath.mpf(kernel.covariance(parameters, lag)) / expected - 1),
                    1e-13,
                )

    def test_three_terms_and_nesting(self) -> None:
        """Three-term sum and product, and a sum inside a product.

        Dimensions: 1 + 2 + 3 = 6; 2 * 3 * 1 = 6; (1 + 2) * 3 = 9. Covariances
        against :func:`reference_covariance` built from the closed forms.
        """
        three_sum = ("sum", M12, M32, M52)
        three_product = ("prod", M32, M52, M12)
        for spec, dimension in ((three_sum, 6), (three_product, 6), (NESTED_CASE, 9)):
            kernel = make_kernel(spec)
            parameters = [0.7 + 0.1 * k for k in range(parameter_count(spec))]
            with self.subTest(spec=kernel.name):
                self.assertEqual(kernel.state_dimension, dimension)
                self.assertEqual(len(kernel.parameter_names), parameter_count(spec))
                for lag in (0.0, 0.3, 2.0):
                    expected = reference_covariance(
                        spec, [to_mp(p) for p in parameters], lag
                    )
                    self.assertLessEqual(
                        abs(
                            mpmath.mpf(kernel.covariance(parameters, lag)) / expected
                            - 1
                        ),
                        1e-13,
                    )
        nested = make_kernel(NESTED_CASE)
        self.assertEqual(
            nested.parameter_names,
            (
                "0.0.variance",
                "0.0.length_scale",
                "0.1.variance",
                "0.1.length_scale",
                "1.variance",
                "1.length_scale",
            ),
        )

    def test_product_state_is_the_kronecker_structure(self) -> None:
        """Product model: ``h = h1 (x) h2``, ``P = P1 (x) P2`` and ``h' P h = v1 v2``.

        Checked entry by entry against the Kronecker products of the factor
        models (formed here), exactly.
        """
        first = matern_kernel(F(3, 2)).state_space([1.3, 1.2])
        second = matern_kernel(F(1, 2)).state_space([0.9, 0.7])
        model = product_kernel(
            matern_kernel(F(3, 2)), matern_kernel(F(1, 2))
        ).state_space([1.3, 1.2, 0.9, 0.7])
        self.assertEqual(
            model.measurement,
            tuple(a * b for a in first.measurement for b in second.measurement),
        )
        for i, a_row in enumerate(first.stationary_covariance):
            for j, a in enumerate(a_row):
                for k, b_row in enumerate(second.stationary_covariance):
                    for m, b in enumerate(b_row):
                        self.assertEqual(
                            model.stationary_covariance[
                                i * len(second.measurement) + k
                            ][j * len(second.measurement) + m],
                            a * b,
                        )

    def test_sum_state_is_block_diagonal(self) -> None:
        """Sum model: block-diagonal ``F`` and ``P``; ``h`` concatenated."""
        first = matern_kernel(F(5, 2)).state_space([0.8, 0.6])
        second = matern_kernel(F(1, 2)).state_space([1.2, 1.3])
        model = sum_kernel(matern_kernel(F(5, 2)), matern_kernel(F(1, 2))).state_space(
            [0.8, 0.6, 1.2, 1.3]
        )
        self.assertEqual(model.measurement, first.measurement + second.measurement)
        for i in range(3):
            for j in range(3):
                self.assertEqual(model.drift[i][j], first.drift[i][j])
                self.assertEqual(
                    model.stationary_covariance[i][j], first.stationary_covariance[i][j]
                )
        self.assertEqual(model.drift[3][3], second.drift[0][0])
        for i in range(3):
            self.assertEqual(model.drift[i][3], 0.0)
            self.assertEqual(model.drift[3][i], 0.0)
            self.assertEqual(model.stationary_covariance[3][i], 0.0)

    def test_combined_transition_against_the_exponential(self) -> None:
        """Sum and product transitions equal ``mpmath.expm`` of their own drift.

        The drift is read from ``state_space`` (validated against the
        companion matrix above); relative normwise bound 1e-13.
        """
        for spec, parameters in (
            (SUM_CASE, [0.8, 0.6, 1.2, 1.3]),
            (PRODUCT_CASE, [1.3, 1.2, 0.9, 0.7]),
            (NESTED_CASE, [0.6, 0.5, 0.9, 1.1, 1.4, 1.3]),
        ):
            kernel = make_kernel(spec)
            drift = mpmath.matrix(kernel.state_space(parameters).drift)
            size = kernel.state_dimension
            for step in (0.05, 0.7, 2.0):
                expected = mpmath.expm(drift * mpmath.mpf(step))
                result = kernel.transition(parameters, step)
                top = max(abs(v) for v in expected)
                worst = max(
                    abs(mpmath.mpf(result[i][j]) - expected[i, j])
                    for i in range(size)
                    for j in range(size)
                )
                with self.subTest(kernel=kernel.name, step=step):
                    self.assertLessEqual(float(worst / top), 1e-13)

    def test_combination_arguments_are_validated(self) -> None:
        """Fewer than two kernels raise ``ValueError``; non-kernels ``TypeError``."""
        single = matern_kernel(0.5)
        for combine in (sum_kernel, product_kernel):
            with self.subTest(combine=combine.__name__):
                with self.assertRaises(ValueError):
                    combine()
                with self.assertRaises(ValueError):
                    combine(single)
                with self.assertRaises(TypeError):
                    combine(single, 3)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    combine(single, "matern")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    combine(single, None)  # type: ignore[arg-type]

    def test_wrong_parameter_count_for_a_combined_kernel(self) -> None:
        """A sum of two kernels takes four parameters, not two."""
        kernel = sum_kernel(matern_kernel(0.5), matern_kernel(1.5))
        with self.assertRaises(ValueError):
            kernel.covariance([1.0, 1.0], 0.5)
        with self.assertRaises(ValueError):
            kernel.state_space([1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# Log likelihood
# ---------------------------------------------------------------------------


class TestLogLikelihood(unittest.TestCase):
    """The Kalman route and the semiseparable route against the dense reference."""

    def test_both_routes_match_the_dense_reference(self) -> None:
        """Matern 1/2 ... 7/2, a sum, a product and a nested kernel; n = 14.

        Irregular sorted times (gaps 0.05 to 0.6), noise variance 0.1;
        reference: the dense 40-digit log likelihood. The kernel matrices have
        condition numbers below about 1e3, so errors of a few 1e-13 are
        expected; the bound is 1e-10 relative to ``max(1, |ll|)``.
        """
        times, values = dataset(1, 14)
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            expected = dense_log_likelihood(
                spec, [to_mp(p) for p in parameters], to_mp(0.1), times, values
            )
            with self.subTest(kernel=label):
                kalman = state_space_gp_log_likelihood(
                    kernel, times, values, parameters, 0.1
                )
                semisep = semiseparable_gp_log_likelihood(
                    kernel, times, values, parameters, 0.1
                )
                self.assertLessEqual(relative(kalman, expected), 1e-10)
                self.assertLessEqual(relative(semisep, expected), 1e-10)

    def test_unsorted_input_equals_sorted_input(self) -> None:
        """A permutation of distinct times leaves the value unchanged, bit for bit.

        The data are sorted inside; the sorted sequence is identical, so the
        result must be identical for both routes.
        """
        times, values = dataset(2, 12)
        order = list(range(12))
        random.Random(5).shuffle(order)
        shuffled_times = [times[i] for i in order]
        shuffled_values = [values[i] for i in order]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            with self.subTest(kernel=label):
                self.assertEqual(
                    state_space_gp_log_likelihood(
                        kernel, shuffled_times, shuffled_values, parameters, 0.2
                    ),
                    state_space_gp_log_likelihood(
                        kernel, times, values, parameters, 0.2
                    ),
                )
                self.assertEqual(
                    semiseparable_gp_log_likelihood(
                        kernel, shuffled_times, shuffled_values, parameters, 0.2
                    ),
                    semiseparable_gp_log_likelihood(
                        kernel, times, values, parameters, 0.2
                    ),
                )

    def test_repeated_times_with_positive_noise(self) -> None:
        """Repeated observation times with noise 0.3 against the dense reference.

        Times 0, 0.4, 0.4, 0.4, 1.1, 1.1, 2.0 (some tripled); the dense
        matrix has equal rows apart from the noise, condition about 1e2;
        bound 1e-10.
        """
        times = [0.4, 0.0, 1.1, 0.4, 2.0, 1.1, 0.4]
        values = [0.3, -1.2, 0.8, 0.5, -0.4, 0.9, -0.1]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            expected = dense_log_likelihood(
                spec, [to_mp(p) for p in parameters], to_mp(0.3), times, values
            )
            with self.subTest(kernel=label):
                self.assertLessEqual(
                    relative(
                        state_space_gp_log_likelihood(
                            kernel, times, values, parameters, 0.3
                        ),
                        expected,
                    ),
                    1e-10,
                )
                self.assertLessEqual(
                    relative(
                        semiseparable_gp_log_likelihood(
                            kernel, times, values, parameters, 0.3
                        ),
                        expected,
                    ),
                    1e-10,
                )

    def test_missing_values_equal_the_reduced_data_set(self) -> None:
        """``None`` entries are left out: the dense likelihood of the kept pairs.

        Both routes; bound 1e-10 against the dense reference of the reduced
        data. The Kalman route also agrees with the likelihood of the reduced
        data computed by itself to 1e-11 (different grouping of transitions).
        """
        times, values = dataset(3, 12)
        holes = [1, 4, 5, 9]
        with_gaps: list[float | None] = [
            None if i in holes else v for i, v in enumerate(values)
        ]
        kept_times = [t for i, t in enumerate(times) if i not in holes]
        kept_values = [v for i, v in enumerate(values) if i not in holes]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            expected = dense_log_likelihood(
                spec, [to_mp(p) for p in parameters], to_mp(0.15), times, with_gaps
            )
            with self.subTest(kernel=label):
                kalman = state_space_gp_log_likelihood(
                    kernel, times, with_gaps, parameters, 0.15
                )
                semisep = semiseparable_gp_log_likelihood(
                    kernel, times, with_gaps, parameters, 0.15
                )
                reduced = state_space_gp_log_likelihood(
                    kernel, kept_times, kept_values, parameters, 0.15
                )
                self.assertLessEqual(relative(kalman, expected), 1e-10)
                self.assertLessEqual(relative(semisep, expected), 1e-10)
                self.assertLessEqual(
                    abs(kalman - reduced), 1e-11 * max(1.0, abs(reduced))
                )

    def test_single_observation_closed_form(self) -> None:
        """One observation: ``-1/2 (log(2 pi (v + s)) + y^2 / (v + s))``.

        Variance ``v`` is the first kernel parameter; both routes; exact to
        1e-15 relative (the closed form has no unknowns).
        """
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            variance = reference_covariance(spec, [to_mp(p) for p in parameters], 0)
            total = variance + to_mp(0.25)
            expected = -(LOG_TWO_PI + mpmath.log(total) + to_mp(0.9) ** 2 / total) / 2
            with self.subTest(kernel=label):
                self.assertLessEqual(
                    relative(
                        state_space_gp_log_likelihood(
                            kernel, [3.0], [0.9], parameters, 0.25
                        ),
                        expected,
                    ),
                    1e-15,
                )
                self.assertLessEqual(
                    relative(
                        semiseparable_gp_log_likelihood(
                            kernel, [3.0], [0.9], parameters, 0.25
                        ),
                        expected,
                    ),
                    1e-15,
                )

    def test_empty_and_all_missing_data(self) -> None:
        """No observations give a log likelihood of exactly zero in both routes."""
        kernel = matern_kernel(F(3, 2))
        for times, values in (([], []), ([0.0, 1.0], [None, None])):
            with self.subTest(times=times):
                self.assertEqual(
                    state_space_gp_log_likelihood(
                        kernel, times, values, [1.0, 1.0], 0.1
                    ),
                    0.0,
                )
                self.assertEqual(
                    semiseparable_gp_log_likelihood(
                        kernel, times, values, [1.0, 1.0], 0.1
                    ),
                    0.0,
                )

    def test_large_and_small_noise(self) -> None:
        """Noise variances 1e-6, 1e-3 and 1e3 against the dense reference.

        With noise 1e-6 the matrix of a Matern 3/2 process on 10 points
        spaced 0.05 to 0.6 has condition number below 1e7, so errors up to
        1e-9 relative are possible; the bound is 1e-8. With noise 1e3 the
        matrix is nearly ``1e3 I`` and the bound is 1e-12.
        """
        times, values = dataset(4, 10)
        for noise, bound in ((1e-6, 1e-8), (1e-3, 1e-10), (1e3, 1e-12)):
            for label, spec, parameters in CASES[:4]:
                kernel = make_kernel(spec)
                expected = dense_log_likelihood(
                    spec, [to_mp(p) for p in parameters], to_mp(noise), times, values
                )
                with self.subTest(noise=noise, kernel=label):
                    self.assertLessEqual(
                        relative(
                            state_space_gp_log_likelihood(
                                kernel, times, values, parameters, noise
                            ),
                            expected,
                        ),
                        bound,
                    )
                    self.assertLessEqual(
                        relative(
                            semiseparable_gp_log_likelihood(
                                kernel, times, values, parameters, noise
                            ),
                            expected,
                        ),
                        bound,
                    )

    def test_zero_noise_without_repeated_times_is_accepted(self) -> None:
        """Noise 0 with distinct times is a valid noiseless likelihood (Matern 1/2).

        Reference: dense 40-digit; the matrix is a covariance of distinct
        points of an Ornstein-Uhlenbeck process, condition below 1e2.
        """
        times, values = dataset(6, 8)
        kernel = matern_kernel(F(1, 2))
        expected = dense_log_likelihood(M12, [to_mp(1.7), to_mp(0.8)], 0, times, values)
        for function in (
            state_space_gp_log_likelihood,
            semiseparable_gp_log_likelihood,
        ):
            with self.subTest(function=function.__name__):
                self.assertLessEqual(
                    relative(
                        function(kernel, times, values, [1.7, 0.8], 0.0), expected
                    ),
                    1e-11,
                )

    def test_observations_further_apart_than_the_correlation_length(self) -> None:
        """Gaps of 1e4 make the observations independent: closed form.

        ``exp(-lambda 1e4)`` underflows to zero, so the likelihood is the sum
        of ``N(0, v + s)`` terms: ``-1/2 sum (log(2 pi (v + s)) + y^2 /
        (v + s))`` (by hand). Both routes, bound 1e-13 relative.
        """
        times = [0.0, 1e4, 2e4, 3e4]
        values = [0.5, -1.0, 2.0, 0.25]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            total = reference_covariance(
                spec, [to_mp(p) for p in parameters], 0
            ) + to_mp(0.2)
            expected = -sum(
                (LOG_TWO_PI + mpmath.log(total) + to_mp(y) ** 2 / total) / 2
                for y in values
            )
            with self.subTest(kernel=label):
                self.assertLessEqual(
                    relative(
                        state_space_gp_log_likelihood(
                            kernel, times, values, parameters, 0.2
                        ),
                        expected,
                    ),
                    1e-13,
                )
                self.assertLessEqual(
                    relative(
                        semiseparable_gp_log_likelihood(
                            kernel, times, values, parameters, 0.2
                        ),
                        expected,
                    ),
                    1e-13,
                )

    def test_very_small_gaps_against_the_dense_reference(self) -> None:
        """Times 1e-9 apart with noise 0.1 (Matern 5/2): no cancellation loss.

        The filter never forms ``P - A P A'``; the dense matrix has
        condition number about ``1 + n v / s``, so the bound is 1e-10.
        """
        times = [0.0, 1e-9, 3e-9, 1.0, 1.0 + 2e-9, 1.0 + 5e-9]
        values = [0.3, 0.25, 0.4, -0.8, -0.7, -0.75]
        kernel = matern_kernel(F(5, 2))
        expected = dense_log_likelihood(
            M52, [to_mp(1.7), to_mp(1.4)], to_mp(0.1), times, values
        )
        self.assertLessEqual(
            relative(
                state_space_gp_log_likelihood(kernel, times, values, [1.7, 1.4], 0.1),
                expected,
            ),
            1e-10,
        )
        self.assertLessEqual(
            relative(
                semiseparable_gp_log_likelihood(kernel, times, values, [1.7, 1.4], 0.1),
                expected,
            ),
            1e-10,
        )

    def test_routes_agree_on_a_series_of_300_points(self) -> None:
        """Kalman and semiseparable routes agree for n = 300 (no dense reference).

        Matern 3/2 and a sum kernel, irregular gaps 0.01 to 0.5, noise 0.2.
        Condition numbers are of order 1e3 to 1e4; the two routes share no
        recursion, so a bound of 1e-9 relative (about 1e5 times roundoff) is
        stated.
        """
        times, values = dataset(8, 300, low=0.01, high=0.5)
        for label, spec, parameters in (CASES[1], CASES[2], CASES[4]):
            kernel = make_kernel(spec)
            kalman = state_space_gp_log_likelihood(
                kernel, times, values, parameters, 0.2
            )
            semisep = semiseparable_gp_log_likelihood(
                kernel, times, values, parameters, 0.2
            )
            with self.subTest(kernel=label):
                self.assertLessEqual(
                    abs(kalman - semisep), 1e-9 * max(1.0, abs(kalman))
                )

    def test_agreement_with_the_dense_gaussian_process_of_the_library(self) -> None:
        """Matern 3/2 and 5/2 against ``gaussian_process_log_marginal_likelihood``.

        The dense routine takes ``theta = (log sigma_f^2, log ell, log
        sigma_n^2)``, uses the targets as given and adds a fixed nugget
        ``1e-10`` to the noise; the state-space noise variance is therefore
        ``sigma_n^2 + 1e-10``. Its Matern kernels use ``sqrt(3) r`` and
        ``sqrt(5) r`` with ``r = tau / ell``, the same parametrization. The
        gradients with respect to ``(log variance, log length)`` are compared
        too; the noise component differs by the factor
        ``sigma_n^2 / (sigma_n^2 + 1e-10)`` = 1 - 1e-9 and is compared with
        that factor applied. Tolerance 1e-8 relative (the dense route
        factors in floating point with condition about 1e3).
        """
        times, values = dataset(9, 20)
        for name, spec in (("matern32", M32), ("matern52", M52)):
            kernel = make_kernel(spec)
            theta = [math.log(1.3), math.log(0.9), math.log(0.1)]
            dense_value, dense_gradient = gaussian_process_log_marginal_likelihood(
                [[t] for t in times],
                values,
                theta,
                kernel=name,
                nugget=1e-10,
                estimate_noise=True,
            )
            noise = 0.1 + 1e-10
            value = state_space_gp_log_likelihood(
                kernel, times, values, [1.3, 0.9], noise
            )
            fast, gradient = state_space_gp_log_likelihood_gradient(
                kernel, times, values, theta[:2], math.log(noise)
            )
            with self.subTest(kernel=name):
                self.assertLessEqual(
                    abs(value - dense_value), 1e-8 * max(1.0, abs(dense_value))
                )
                self.assertLessEqual(
                    abs(fast - dense_value), 1e-8 * max(1.0, abs(dense_value))
                )
                for index in range(2):
                    self.assertLessEqual(
                        abs(gradient[index] - dense_gradient[index]),
                        1e-8 * max(1.0, abs(dense_gradient[index])),
                    )
                self.assertLessEqual(
                    abs(gradient[2] * (0.1 / noise) - dense_gradient[2]),
                    1e-8 * max(1.0, abs(dense_gradient[2])),
                )

    def test_nearly_singular_matern52(self) -> None:
        """Eight Matern 5/2 points 1e-3 apart with noise 1e-12: accuracy recorded.

        Reference: dense 40-digit likelihood (the condition number of the
        matrix, from ``mpmath.eigsy``, is of order 1e12). Observed in this
        environment: condition number 7.9e12, log likelihood -9602, relative error
        2.7e-6 for the filter and 9.4e-6 for the semiseparable route. Other
        settings seen: spacing 1e-2 with noise 1e-12 (cond 8.9e9): 3.6e-10 and
        6.1e-9; spacing 1e-3 with noise 1e-9 (cond 8e9): 2.3e-8 and 2.7e-8;
        spacing 1e-4 with noise 1e-12 (cond 8e12): 3.9e-7 and 1.2e-6. The loss
        of digits tracks the condition number. Asserted: both routes return a
        value whose relative error is at most ``cond * eps`` (1.7e-3 here,
        about 200 times the observed errors).
        """
        times = [1e-3 * k * (1 + 0.1 * k) for k in range(8)]
        values = [math.sin(30.0 * t) + 0.5 for t in times]
        kernel = matern_kernel(F(5, 2))
        parameters = [1.0, 1.0]
        noise = 1e-12
        matrix = dense_matrix(M52, [to_mp(1.0), to_mp(1.0)], times, times, to_mp(noise))
        eigenvalues = mpmath.eigsy(matrix, eigvals_only=True)
        condition = float(max(eigenvalues) / min(eigenvalues))
        expected = dense_log_likelihood(
            M52, [to_mp(1.0), to_mp(1.0)], to_mp(noise), times, values
        )
        kalman = state_space_gp_log_likelihood(kernel, times, values, parameters, noise)
        with self.subTest(route="kalman", condition=condition):
            self.assertLessEqual(relative(kalman, expected), condition * EPS)
        try:
            semisep = semiseparable_gp_log_likelihood(
                kernel, times, values, parameters, noise
            )
        except ValueError:
            semisep = None
        with self.subTest(route="semiseparable", condition=condition):
            self.assertIsNotNone(semisep)
            assert semisep is not None
            self.assertLessEqual(relative(semisep, expected), condition * EPS)


# ---------------------------------------------------------------------------
# Gradient
# ---------------------------------------------------------------------------


def dense_gradient(
    spec: Spec,
    log_parameters: Sequence[float],
    log_noise: float,
    times: Sequence[float],
    values: Sequence[float | None],
) -> list[Any]:
    """Return central differences of the dense likelihood in the log parameters.

    Step ``1e-10`` in 40-digit arithmetic: the truncation error is of order
    ``1e-20`` and the rounding error below ``1e-29``.
    """
    point = [to_mp(v) for v in [*log_parameters, log_noise]]
    step = mpmath.mpf(10) ** -10

    def value(theta: list[Any]) -> Any:
        """Return the dense log likelihood at the log parameters ``theta``."""
        natural = [mpmath.exp(v) for v in theta]
        return dense_log_likelihood(spec, natural[:-1], natural[-1], times, values)

    gradient = []
    for k in range(len(point)):
        up = list(point)
        down = list(point)
        up[k] += step
        down[k] -= step
        gradient.append((value(up) - value(down)) / (2 * step))
    return gradient


class TestGradient(unittest.TestCase):
    """The gradient in the log parameters against central differences."""

    def test_gradient_matches_dense_central_differences(self) -> None:
        """Every kernel of ``CASES``, n = 9, noise 0.1.

        The reference differentiates the dense 40-digit likelihood at the same
        float point; the library differentiates the filter with dual numbers
        (exact up to rounding), so the bound 1e-9 relative to ``max(1, |g|)``
        is about 1e6 times roundoff, in line with conditioning below 1e3.
        """
        times, values = dataset(10, 9)
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            logs = [math.log(p) for p in parameters]
            log_noise = math.log(0.1)
            expected = dense_gradient(spec, logs, log_noise, times, values)
            value, gradient = state_space_gp_log_likelihood_gradient(
                kernel, times, values, logs, log_noise
            )
            with self.subTest(kernel=label):
                self.assertEqual(len(gradient), len(parameters) + 1)
                for k, g in enumerate(gradient):
                    self.assertLessEqual(relative(g, expected[k]), 1e-9)

    def test_value_equals_the_plain_likelihood(self) -> None:
        """The first element equals ``state_space_gp_log_likelihood`` (1e-13).

        Evaluated at ``exp(log p)`` in both calls.
        """
        times, values = dataset(11, 12)
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            logs = [math.log(p) for p in parameters]
            value, _ = state_space_gp_log_likelihood_gradient(
                kernel, times, values, logs, math.log(0.2)
            )
            plain = state_space_gp_log_likelihood(
                kernel,
                times,
                values,
                [math.exp(v) for v in logs],
                math.exp(math.log(0.2)),
            )
            with self.subTest(kernel=label):
                self.assertLessEqual(abs(value - plain), 1e-13 * max(1.0, abs(plain)))

    def test_gradient_with_missing_values_and_unsorted_input(self) -> None:
        """Gradient of the reduced, sorted problem equals that of the given one.

        Unsorted input with ``None`` entries; reference: dense central
        differences of the kept pairs, bound 1e-9.
        """
        times, values = dataset(12, 9)
        order = [4, 0, 7, 2, 8, 1, 5, 3, 6]
        shuffled_times = [times[i] for i in order]
        shuffled_values: list[float | None] = [values[i] for i in order]
        shuffled_values[2] = None
        shuffled_values[6] = None
        kernel = matern_kernel(F(3, 2))
        logs = [math.log(1.1), math.log(0.8)]
        expected = dense_gradient(
            M32, logs, math.log(0.3), shuffled_times, shuffled_values
        )
        _, gradient = state_space_gp_log_likelihood_gradient(
            kernel, shuffled_times, shuffled_values, logs, math.log(0.3)
        )
        for k, g in enumerate(gradient):
            with self.subTest(component=k):
                self.assertLessEqual(relative(g, expected[k]), 1e-9)

    def test_product_kernel_variances_have_equal_gradients(self) -> None:
        """Only the product of the two variances is identified.

        For ``k = v1 v2 k1 k2`` the derivatives in ``log v1`` and ``log v2``
        are equal (chain rule, by hand); bound 1e-10 relative. The same for
        three factors.
        """
        times, values = dataset(13, 10)
        kernel = product_kernel(matern_kernel(F(3, 2)), matern_kernel(F(1, 2)))
        logs = [math.log(1.3), math.log(1.2), math.log(0.9), math.log(0.7)]
        _, gradient = state_space_gp_log_likelihood_gradient(
            kernel, times, values, logs, math.log(0.2)
        )
        self.assertLessEqual(
            abs(gradient[0] - gradient[2]), 1e-10 * max(1.0, abs(gradient[0]))
        )
        triple = product_kernel(
            matern_kernel(F(3, 2)), matern_kernel(F(1, 2)), matern_kernel(F(5, 2))
        )
        logs3 = [math.log(v) for v in (1.3, 1.2, 0.9, 0.7, 1.1, 1.0)]
        _, gradient3 = state_space_gp_log_likelihood_gradient(
            triple, times, values, logs3, math.log(0.2)
        )
        for a, b in ((0, 2), (0, 4)):
            self.assertLessEqual(
                abs(gradient3[a] - gradient3[b]), 1e-10 * max(1.0, abs(gradient3[a]))
            )

    def test_input_validation(self) -> None:
        """Wrong lengths, nonfinite or boolean logs, overflow and wrong kernel."""
        times, values = dataset(14, 5)
        kernel = matern_kernel(F(3, 2))
        good = [0.0, 0.0]
        with self.assertRaises(ValueError):
            state_space_gp_log_likelihood_gradient(kernel, times, values, [0.0], 0.0)
        with self.assertRaises(ValueError):
            state_space_gp_log_likelihood_gradient(
                kernel, times, values, [0.0] * 3, 0.0
            )
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    state_space_gp_log_likelihood_gradient(
                        kernel, times, values, [bad, 0.0], 0.0
                    )
                with self.assertRaises(ValueError):
                    state_space_gp_log_likelihood_gradient(
                        kernel, times, values, good, bad
                    )
        with self.assertRaises(ValueError):
            state_space_gp_log_likelihood_gradient(
                kernel, times, values, [1000.0, 0.0], 0.0
            )
        with self.assertRaises(TypeError):
            state_space_gp_log_likelihood_gradient(
                kernel, times, values, [True, 0.0], 0.0
            )  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            state_space_gp_log_likelihood_gradient(kernel, times, values, "ab", 0.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            state_space_gp_log_likelihood_gradient("kernel", times, values, good, 0.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Posterior
# ---------------------------------------------------------------------------


class TestPosterior(unittest.TestCase):
    """The smoother against the dense posterior."""

    def test_posterior_at_data_and_query_points_matches_dense(self) -> None:
        """Mean and variance at 12 training times and 8 query times.

        Queries lie before the data, between points, after the data and one
        coincides with a training time. Reference: dense 40-digit
        ``K_f K^-1 y`` and ``k(0) - k_*' K^-1 k_*``; noise 0.1 keeps the
        condition below 1e3, so the bound is 1e-10 (mean, relative to
        ``max(1, |m|)``) and 1e-10 times the prior variance (variance).
        """
        times, values = dataset(15, 12)
        queries = [
            times[0] - 1.5,
            times[0] - 0.01,
            0.5 * (times[2] + times[3]),
            times[5],
            times[5] + 1e-7,
            0.5 * (times[9] + times[10]),
            times[-1] + 0.02,
            times[-1] + 3.0,
        ]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            mp_parameters = [to_mp(p) for p in parameters]
            expected = dense_posterior(
                spec, mp_parameters, to_mp(0.1), times, values, times + queries
            )
            prior = float(reference_covariance(spec, mp_parameters, 0))
            result = state_space_gp_posterior(
                kernel, times, values, parameters, 0.1, query_times=queries
            )
            with self.subTest(kernel=label):
                self.assertIsInstance(result, StateSpaceGPPosterior)
                means = list(result.mean) + list(result.query_mean)
                variances = list(result.variance) + list(result.query_variance)
                for index, (mean, variance) in enumerate(expected):
                    self.assertLessEqual(relative(means[index], mean), 1e-10)
                    self.assertLessEqual(
                        abs(variances[index] - float(variance)), 1e-10 * prior
                    )

    def test_output_order_follows_input_order(self) -> None:
        """Unsorted times and queries: every output is indexed like its input.

        The posterior of a shuffled problem equals the posterior of the sorted
        problem entry by entry (same moments at the same time), and
        ``times`` and ``query_times`` echo the inputs in the given order.
        Bound 1e-12 relative (the sorted sequences are the same, so the
        values agree bit for bit; the bound allows for equal-time ties only).
        """
        times, values = dataset(16, 10)
        queries = [times[3] + 0.11, times[0] - 0.4, times[7] + 0.05, times[9] + 1.0]
        order = [6, 2, 9, 0, 4, 8, 1, 7, 3, 5]
        shuffled_times = [times[i] for i in order]
        shuffled_values = [values[i] for i in order]
        shuffled_queries = [queries[2], queries[0], queries[3], queries[1]]
        kernel = matern_kernel(F(5, 2))
        base = state_space_gp_posterior(
            kernel, times, values, [1.5, 1.2], 0.2, query_times=queries
        )
        other = state_space_gp_posterior(
            kernel,
            shuffled_times,
            shuffled_values,
            [1.5, 1.2],
            0.2,
            query_times=shuffled_queries,
        )
        self.assertEqual(other.times, tuple(shuffled_times))
        self.assertEqual(other.query_times, tuple(shuffled_queries))
        for position, source in enumerate(order):
            self.assertAlmostEqual(other.mean[position], base.mean[source], delta=1e-12)
            self.assertAlmostEqual(
                other.variance[position], base.variance[source], delta=1e-12
            )
        for position, source in enumerate((2, 0, 3, 1)):
            self.assertAlmostEqual(
                other.query_mean[position], base.query_mean[source], delta=1e-12
            )
            self.assertAlmostEqual(
                other.query_variance[position], base.query_variance[source], delta=1e-12
            )

    def test_unsorted_posterior_against_dense(self) -> None:
        """Shuffled times and queries against the dense posterior directly (1e-10)."""
        times, values = dataset(17, 8)
        order = [5, 1, 7, 3, 0, 6, 2, 4]
        shuffled_times = [times[i] for i in order]
        shuffled_values = [values[i] for i in order]
        queries = [times[-1] + 0.3, times[0] - 0.3, times[3] + 0.02]
        parameters = [1.2, 0.9]
        expected = dense_posterior(
            M32,
            [to_mp(p) for p in parameters],
            to_mp(0.1),
            shuffled_times,
            shuffled_values,
            queries,
        )
        result = state_space_gp_posterior(
            matern_kernel(F(3, 2)),
            shuffled_times,
            shuffled_values,
            parameters,
            0.1,
            query_times=queries,
        )
        for index, (mean, variance) in enumerate(expected):
            with self.subTest(query=index):
                self.assertLessEqual(relative(result.query_mean[index], mean), 1e-10)
                self.assertLessEqual(
                    abs(result.query_variance[index] - float(variance)), 1e-10
                )

    def test_query_at_a_training_time_gives_that_points_posterior(self) -> None:
        """A query equal to a training time reproduces its mean and variance.

        Bound 1e-11 relative to the variance parameter and ``max(1, |m|)``.
        """
        times, values = dataset(18, 9)
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            queries = [times[2], times[6], times[0]]
            result = state_space_gp_posterior(
                kernel, times, values, parameters, 0.1, query_times=queries
            )
            with self.subTest(kernel=label):
                for q, index in enumerate((2, 6, 0)):
                    self.assertLessEqual(
                        abs(result.query_mean[q] - result.mean[index]),
                        1e-11 * max(1.0, abs(result.mean[index])),
                    )
                    self.assertLessEqual(
                        abs(result.query_variance[q] - result.variance[index]),
                        1e-11 * prior_variance(spec, parameters),
                    )

    def test_missing_values_posterior(self) -> None:
        """Posterior with ``None`` entries against the dense posterior (kept pairs).

        The posterior is reported at every time including the missing ones;
        ``observed`` counts the non-missing entries; bound 1e-10.
        """
        times, values = dataset(19, 10)
        holes = {2, 3, 7}
        with_gaps: list[float | None] = [
            None if i in holes else v for i, v in enumerate(values)
        ]
        for label, spec, parameters in CASES[:6]:
            kernel = make_kernel(spec)
            mp_parameters = [to_mp(p) for p in parameters]
            expected = dense_posterior(
                spec, mp_parameters, to_mp(0.1), times, with_gaps, times
            )
            result = state_space_gp_posterior(kernel, times, with_gaps, parameters, 0.1)
            with self.subTest(kernel=label):
                self.assertEqual(result.observed, 7)
                self.assertEqual(result.state_dimension, kernel.state_dimension)
                for index, (mean, variance) in enumerate(expected):
                    self.assertLessEqual(relative(result.mean[index], mean), 1e-10)
                    self.assertLessEqual(
                        abs(result.variance[index] - float(variance)),
                        1e-10 * prior_variance(spec, parameters),
                    )

    def test_log_likelihood_and_observed_fields(self) -> None:
        """``log_likelihood`` equals the dense value; ``observed`` the count.

        The posterior inserts query times as unobserved instants, so the
        arithmetic differs from the plain filter; bound 1e-10 against the
        dense reference.
        """
        times, values = dataset(20, 11)
        with_gaps: list[float | None] = list(values)
        with_gaps[4] = None
        kernel = matern_kernel(F(5, 2))
        expected = dense_log_likelihood(
            M52, [to_mp(1.7), to_mp(1.4)], to_mp(0.1), times, with_gaps
        )
        result = state_space_gp_posterior(
            kernel,
            times,
            with_gaps,
            [1.7, 1.4],
            0.1,
            query_times=[times[0] - 1, times[5] + 0.01],
        )
        self.assertLessEqual(relative(result.log_likelihood, expected), 1e-10)
        self.assertEqual(result.observed, 10)
        self.assertEqual(result.state_dimension, 3)
        self.assertEqual(len(result.mean), 11)
        self.assertEqual(len(result.query_mean), 2)
        self.assertEqual(len(result.query_variance), 2)

    def test_default_has_no_queries(self) -> None:
        """Without ``query_times`` the query fields are empty tuples."""
        times, values = dataset(21, 4)
        result = state_space_gp_posterior(
            matern_kernel(F(1, 2)), times, values, [1.0, 1.0], 0.1
        )
        self.assertEqual(result.query_times, ())
        self.assertEqual(result.query_mean, ())
        self.assertEqual(result.query_variance, ())
        self.assertEqual(result.times, tuple(times))

    def test_variance_far_outside_the_data_returns_to_the_prior(self) -> None:
        """At 1e3 correlation lengths from the data: mean 0, variance the prior.

        For every kernel the posterior variance at times +-1e3 away equals
        the prior variance (``k(0)``, from the closed forms) to 1e-12
        relative, and the mean vanishes to 1e-12 (the correlation
        ``exp(-lambda 1e3)`` underflows to zero).
        """
        times, values = dataset(22, 8)
        far = [times[0] - 1e3, times[-1] + 1e3]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            prior = float(reference_covariance(spec, [to_mp(p) for p in parameters], 0))
            result = state_space_gp_posterior(
                kernel, times, values, parameters, 0.1, query_times=far
            )
            with self.subTest(kernel=label):
                for index in range(2):
                    self.assertLessEqual(
                        abs(result.query_variance[index] - prior), 1e-12 * prior
                    )
                    self.assertLessEqual(abs(result.query_mean[index]), 1e-12)

    def test_small_noise_interpolates(self) -> None:
        """With noise 1e-8 the posterior mean reproduces the data.

        ``mean - y = -s K^-1 y``; for Matern 3/2 on points at least 0.05
        apart with variance 1.2 the smallest eigenvalue of ``K`` exceeds
        1e-3, so ``|mean - y| <= s sqrt(n) |y| / 1e-3`` is below 1e-4. The
        bound 1e-4 is asserted, and the dense reference agrees to 1e-7.
        """
        times, values = dataset(23, 9, low=0.05, high=0.6)
        kernel = matern_kernel(F(3, 2))
        result = state_space_gp_posterior(kernel, times, values, [1.2, 0.9], 1e-8)
        expected = dense_posterior(
            M32, [to_mp(1.2), to_mp(0.9)], to_mp(1e-8), times, values, times
        )
        for index in range(len(times)):
            with self.subTest(index=index):
                self.assertLessEqual(abs(result.mean[index] - values[index]), 1e-4)
                self.assertLessEqual(
                    relative(result.mean[index], expected[index][0]), 1e-7
                )
                self.assertLessEqual(abs(result.variance[index]), 1e-4)

    def test_single_observation_matern12_closed_form(self) -> None:
        """One observation ``y`` at 0 of an OU process with noise ``s``.

        By hand: mean at ``tau`` is ``k(tau) y / (v + s)`` and variance
        ``v - k(tau)^2 / (v + s)`` with ``k(tau) = v e^(-|tau| / ell)``.
        Bound 1e-13 relative; the data point itself is ``tau = 0``.
        """
        v, ell, s, y = 1.7, 0.8, 0.3, 0.9
        queries = [0.0, 0.25, -0.5, 2.0]
        result = state_space_gp_posterior(
            matern_kernel(F(1, 2)), [0.0], [y], [v, ell], s, query_times=queries
        )
        for index, tau in enumerate(queries):
            k = mpmath.mpf(v) * mpmath.exp(-abs(mpmath.mpf(tau)) / mpmath.mpf(ell))
            mean = k * to_mp(y) / (to_mp(v) + to_mp(s))
            variance = to_mp(v) - k * k / (to_mp(v) + to_mp(s))
            with self.subTest(tau=tau):
                self.assertLessEqual(relative(result.query_mean[index], mean), 1e-13)
                self.assertLessEqual(
                    abs(result.query_variance[index] - float(variance)), 1e-13
                )
        self.assertLessEqual(
            abs(result.mean[0] - float(to_mp(v) * to_mp(y) / (to_mp(v) + to_mp(s)))),
            1e-13,
        )

    def test_posterior_variance_is_below_the_prior_and_nonnegative(self) -> None:
        """Conditioning on data never raises the variance above ``k(0)``.

        Reference: ``0 <= variance <= k(0)`` (up to 1e-12 for rounding) at the
        data and at queries, for every kernel.
        """
        times, values = dataset(24, 10)
        queries = [times[1] + 0.02, times[4] + 0.3, times[-1] + 0.1]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            prior = float(reference_covariance(spec, [to_mp(p) for p in parameters], 0))
            result = state_space_gp_posterior(
                kernel, times, values, parameters, 0.1, query_times=queries
            )
            with self.subTest(kernel=label):
                for value in result.variance + result.query_variance:
                    self.assertGreaterEqual(value, -1e-12 * prior)
                    self.assertLessEqual(value, prior * (1 + 1e-12))

    def test_empty_data_gives_the_prior(self) -> None:
        """Without observations the posterior at queries is the prior: 0 and k(0)."""
        kernel = matern_kernel(F(3, 2))
        result = state_space_gp_posterior(
            kernel, [], [], [1.4, 0.7], 0.1, query_times=[0.0, 5.0]
        )
        self.assertEqual(result.observed, 0)
        self.assertEqual(result.log_likelihood, 0.0)
        self.assertEqual(result.mean, ())
        for index in range(2):
            self.assertEqual(result.query_mean[index], 0.0)
            self.assertAlmostEqual(result.query_variance[index], 1.4, delta=1e-14)


# ---------------------------------------------------------------------------
# Semiseparable covariance
# ---------------------------------------------------------------------------


class TestSemiseparableCovariance(unittest.TestCase):
    """``semiseparable_gp_covariance`` against the closed-form kernel matrix."""

    def test_entries_match_the_closed_form_kernel_matrix(self) -> None:
        """Every entry of the dense form equals ``k(t_i - t_j) + s [i = j]``.

        Reference: Bessel closed forms at 40 digits, ``n = 8``; bound 1e-12
        relative to ``k(0) + s``. Size, rank and diagonal are checked too.
        """
        times, _ = dataset(25, 8)
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            matrix = semiseparable_gp_covariance(kernel, times, parameters, 0.1)
            expected = dense_matrix(
                spec, [to_mp(p) for p in parameters], times, times, to_mp(0.1)
            )
            dense = matrix.to_dense()
            top = float(expected[0, 0])
            with self.subTest(kernel=label):
                self.assertIsInstance(matrix, SymmetricSemiseparable)
                self.assertEqual(matrix.size, 8)
                self.assertEqual(matrix.rank, kernel.state_dimension)
                for i in range(8):
                    for j in range(8):
                        self.assertLessEqual(
                            abs(mpmath.mpf(dense[i][j]) - expected[i, j]), 1e-12 * top
                        )

    def test_unsorted_times_are_indexed_in_sorted_order(self) -> None:
        """The matrix is indexed by the sorted times, whatever the input order."""
        times = [0.9, 0.1, 0.5, 0.2]
        kernel = matern_kernel(F(3, 2))
        matrix = semiseparable_gp_covariance(kernel, times, [1.0, 0.7], 0.05)
        ordered = sorted(times)
        expected = dense_matrix(
            M32, [to_mp(1.0), to_mp(0.7)], ordered, ordered, to_mp(0.05)
        )
        for i in range(4):
            for j in range(4):
                self.assertLessEqual(
                    abs(mpmath.mpf(matrix.entry(i, j)) - expected[i, j]), 1e-13
                )

    def test_repeated_times_use_the_identity_transition(self) -> None:
        """Equal times give equal rows apart from the noise on the diagonal."""
        kernel = matern_kernel(F(5, 2))
        matrix = semiseparable_gp_covariance(kernel, [0.0, 0.5, 0.5], [1.0, 1.0], 0.1)
        self.assertLessEqual(abs(matrix.entry(1, 0) - matrix.entry(2, 0)), 1e-16)
        self.assertLessEqual(abs(matrix.entry(2, 1) - (1.0)), 1e-15)

    def test_validation(self) -> None:
        """Empty times, nonfinite times, negative noise and wrong types are refused."""
        kernel = matern_kernel(F(3, 2))
        with self.assertRaises(ValueError):
            semiseparable_gp_covariance(kernel, [], [1.0, 1.0], 0.1)
        with self.assertRaises(ValueError):
            semiseparable_gp_covariance(kernel, [0.0, math.nan], [1.0, 1.0], 0.1)
        with self.assertRaises(ValueError):
            semiseparable_gp_covariance(kernel, [0.0, 1.0], [1.0, 1.0], -0.1)
        with self.assertRaises(ValueError):
            semiseparable_gp_covariance(kernel, [0.0, 1.0], [1.0], 0.1)
        with self.assertRaises(TypeError):
            semiseparable_gp_covariance("kernel", [0.0, 1.0], [1.0, 1.0], 0.1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            semiseparable_gp_covariance(kernel, "ab", [1.0, 1.0], 0.1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            semiseparable_gp_covariance(kernel, [0.0, True], [1.0, 1.0], 0.1)


# ---------------------------------------------------------------------------
# Refusals of the fast routes
# ---------------------------------------------------------------------------


class TestRefusals(unittest.TestCase):
    """Zero noise with repeated times, nonfinite data, negative noise, bad types."""

    def test_zero_noise_with_repeated_times_is_refused_by_the_filter(self) -> None:
        """Two noiseless observations at one time raise; nothing is regularized.

        Times 0, 0.7, 0.7, 1.5 with noise exactly zero: after the first
        observation at 0.7 the state at that time is known up to the
        unobserved components, and the filter must stop (Kalman likelihood and
        posterior), for every kernel. The repetition is refused before the
        filter runs; the message says that the noise variance is zero.
        """
        times = [0.0, 0.7, 0.7, 1.5]
        values = [0.3, -0.2, 0.5, 0.1]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            with self.subTest(kernel=label):
                with self.assertRaisesRegex(ValueError, "zero noise variance"):
                    state_space_gp_log_likelihood(
                        kernel, times, values, parameters, 0.0
                    )
                with self.assertRaisesRegex(ValueError, "zero noise variance"):
                    state_space_gp_posterior(kernel, times, values, parameters, 0.0)

    def test_zero_noise_with_repeated_times_is_refused_by_the_semiseparable_route(
        self,
    ) -> None:
        """The singular covariance (two equal rows) must be refused, not factored.

        The matrix of two observations at one time without noise is singular;
        ``semiseparable_gp_log_likelihood`` must raise ``ValueError`` and not
        return a number. In floating point the pivot can come out as a tiny
        positive rounding residue instead of zero. In this environment a number
        (about -1e15, meaningless) is returned for Matern 1/2 and for the
        nested kernel of ``CASES``, so those subtests fail; the filter route
        raises for all of them.
        """
        times = [0.0, 0.7, 0.7, 1.5]
        values = [0.3, -0.2, 0.5, 0.1]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            with self.subTest(kernel=label), self.assertRaises(ValueError):
                semiseparable_gp_log_likelihood(kernel, times, values, parameters, 0.0)

    def test_an_innovation_variance_of_rounding_size_is_refused(self) -> None:
        """Distinct times closer than the resolution of the transition: refused.

        For a gap of ``1e-18`` correlation lengths the transition rounds to
        the identity, so without noise the second observation has an
        innovation variance of zero or of rounding size although the times
        differ. The filter must name the innovation variance; the matrix route
        must name the pivot.
        """
        times = [0.5, 0.5 + 2.0**-52, 1.5]
        self.assertNotEqual(times[0], times[1])
        values = [0.3, -0.2, 0.1]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            with self.subTest(kernel=label, route="filter"):
                with self.assertRaisesRegex(ValueError, "innovation variance"):
                    state_space_gp_log_likelihood(
                        kernel, times, values, parameters, 0.0
                    )
            with self.subTest(kernel=label, route="smoother"):
                with self.assertRaisesRegex(ValueError, "innovation variance"):
                    state_space_gp_posterior(kernel, times, values, parameters, 0.0)
            with self.subTest(kernel=label, route="matrix"):
                with self.assertRaisesRegex(ValueError, "pivot 1"):
                    semiseparable_gp_log_likelihood(
                        kernel, times, values, parameters, 0.0
                    )

    def test_no_route_returns_a_number_for_noiseless_repeated_times(self) -> None:
        """Seeded sweep over every kernel: filter, smoother and matrix route raise.

        Two observations at one time without noise give a covariance matrix
        with two equal rows. The exact innovation variance (and pivot) of the
        second one is zero; in floating point it can be a positive residue of
        a few units in the last place, which must not pass for a variance.
        """
        rng = random.Random(20261208)
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            for trial in range(40):
                size = rng.randint(3, 8)
                times = sorted(rng.uniform(0.0, 3.0) for _ in range(size))
                position = rng.randrange(size - 1)
                times[position + 1] = times[position]
                values = [rng.gauss(0.0, 1.0) for _ in range(size)]
                routes = {
                    "filter": state_space_gp_log_likelihood,
                    "matrix": semiseparable_gp_log_likelihood,
                    "smoother": state_space_gp_posterior,
                }
                for name, route in routes.items():
                    with (
                        self.subTest(kernel=label, trial=trial, route=name),
                        self.assertRaises(ValueError),
                    ):
                        route(kernel, times, values, parameters, 0.0)

    def test_a_missing_value_at_a_repeated_time_is_not_a_repetition(self) -> None:
        """One observed and one missing value at a time: as if the time came once."""
        times = [0.0, 0.7, 0.7, 1.5]
        values = [0.3, -0.2, None, 0.1]
        for label, spec, parameters in CASES:
            kernel = make_kernel(spec)
            reference = state_space_gp_log_likelihood(
                kernel, [0.0, 0.7, 1.5], [0.3, -0.2, 0.1], parameters, 0.0
            )
            for name, route in (
                ("filter", state_space_gp_log_likelihood),
                ("matrix", semiseparable_gp_log_likelihood),
            ):
                with self.subTest(kernel=label, route=name):
                    value = route(kernel, times, values, parameters, 0.0)
                    # Same numbers by the same recursion with one skipped
                    # instant; the matrix route differs by rounding only.
                    self.assertAlmostEqual(value, reference, delta=1e-9)

    def test_the_refusal_of_noiseless_repetition_says_why(self) -> None:
        """The message names the repeated time and the zero noise variance."""
        kernel = matern_kernel(F(3, 2))
        for route in (
            state_space_gp_log_likelihood,
            semiseparable_gp_log_likelihood,
            state_space_gp_posterior,
        ):
            with self.subTest(route=route.__name__):
                with self.assertRaises(ValueError) as caught:
                    route(kernel, [0.0, 0.7, 0.7], [0.3, -0.2, 0.5], [1.0, 1.0], 0.0)
                message = str(caught.exception)
                self.assertIn("0.7", message)
                self.assertIn("noise", message)

    def test_nonfinite_and_malformed_data(self) -> None:
        """NaN, infinite, boolean or string data raise in every public function."""
        kernel = matern_kernel(F(3, 2))
        parameters = [1.0, 1.0]
        functions = (
            lambda t, v: state_space_gp_log_likelihood(kernel, t, v, parameters, 0.1),
            lambda t, v: semiseparable_gp_log_likelihood(kernel, t, v, parameters, 0.1),
            lambda t, v: state_space_gp_posterior(kernel, t, v, parameters, 0.1),
            lambda t, v: state_space_gp_log_likelihood_gradient(
                kernel, t, v, [0.0, 0.0], -2.0
            ),
        )
        value_errors = [
            ([0.0, 1.0], [0.1, math.nan]),
            ([0.0, 1.0], [math.inf, 0.1]),
            ([0.0, math.nan], [0.1, 0.2]),
            ([0.0, -math.inf], [0.1, 0.2]),
            ([0.0, 1.0], [0.1]),
            ([0.0], [0.1, 0.2]),
        ]
        type_errors = [
            ([0.0, 1.0], [0.1, True]),
            ([0.0, 1.0], [0.1, "x"]),
            ([0.0, True], [0.1, 0.2]),
            ("ab", [0.1, 0.2]),
            ([0.0, 1.0], "ab"),
            (3.0, [0.1]),
            ([0.0, 1.0], 3.0),
        ]
        for index, function in enumerate(functions):
            for times, values in value_errors:
                with (
                    self.subTest(function=index, times=times, values=values),
                    self.assertRaises(ValueError),
                ):
                    function(times, values)  # type: ignore[arg-type]
            for times, values in type_errors:
                with (
                    self.subTest(function=index, times=times, values=values),
                    self.assertRaises(TypeError),
                ):
                    function(times, values)  # type: ignore[arg-type]

    def test_noise_variance_is_validated(self) -> None:
        """Bad noise variances raise ``ValueError``; non-numbers ``TypeError``."""
        kernel = matern_kernel(F(3, 2))
        times, values = [0.0, 1.0], [0.1, 0.2]
        for function in (
            state_space_gp_log_likelihood,
            semiseparable_gp_log_likelihood,
            state_space_gp_posterior,
        ):
            for bad in (-1e-9, -1.0, math.nan, math.inf):
                with (
                    self.subTest(function=function.__name__, noise=bad),
                    self.assertRaises(ValueError),
                ):
                    function(kernel, times, values, [1.0, 1.0], bad)
            for bad in (True, "0.1", None):
                with (
                    self.subTest(function=function.__name__, noise=bad),
                    self.assertRaises(TypeError),
                ):
                    function(kernel, times, values, [1.0, 1.0], bad)  # type: ignore[arg-type]

    def test_kernel_and_parameters_are_validated(self) -> None:
        """Wrong kernel type and bad parameters raise, even with empty data."""
        kernel = matern_kernel(F(3, 2))
        for function in (
            state_space_gp_log_likelihood,
            semiseparable_gp_log_likelihood,
            state_space_gp_posterior,
        ):
            with self.subTest(function=function.__name__):
                with self.assertRaises(TypeError):
                    function("matern", [0.0], [0.1], [1.0, 1.0], 0.1)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    function(None, [], [], [1.0, 1.0], 0.1)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    function(kernel, [0.0], [0.1], [1.0], 0.1)
                with self.assertRaises(ValueError):
                    function(kernel, [0.0], [0.1], [1.0, -1.0], 0.1)
                with self.assertRaises(ValueError):
                    function(kernel, [], [], [0.0, 1.0], 0.1)

    def test_query_times_are_validated(self) -> None:
        """Nonfinite or malformed query times raise in the posterior."""
        kernel = matern_kernel(F(3, 2))
        for bad, error in (
            ([math.nan], ValueError),
            ([math.inf], ValueError),
            ([True], TypeError),
            (["1"], TypeError),
            ("ab", TypeError),
            (2.0, TypeError),
        ):
            with self.subTest(query=bad), self.assertRaises(error):
                state_space_gp_posterior(
                    kernel,
                    [0.0, 1.0],
                    [0.1, 0.2],
                    [1.0, 1.0],
                    0.1,
                    query_times=bad,  # type: ignore[arg-type]
                )


# ---------------------------------------------------------------------------
# A series of 500 irregular points
# ---------------------------------------------------------------------------


class TestMidSizeConsistency(unittest.TestCase):
    """n = 500, Matern 5/2: filter, semiseparable factorization and smoother agree."""

    def test_filter_factorization_and_smoother_agree(self) -> None:
        """Likelihood by two routes; smoother mean against ``y - s K^-1 y``.

        Irregular gaps 0.02 to 0.4, Matern 5/2 with variance 1.5 and length
        0.9, noise 0.2: the covariance matrix has condition number below
        about ``1 + n v / s`` in the worst case and in practice 1e2 to 1e3.
        Stated tolerances: likelihoods to 1e-9 relative; the posterior mean
        from the smoother equals ``y - s K^-1 y`` with ``K^-1 y`` from the
        semiseparable factorization (an independent recursion) to 1e-9
        absolute; the posterior variance is within ``[0, v s / (v + s)]``
        up to 1e-9 (every point has noise ``s`` and prior variance ``v``).
        """
        times, values = dataset(26, 500, low=0.02, high=0.4)
        kernel = matern_kernel(F(5, 2))
        parameters = [1.5, 0.9]
        noise = 0.2
        kalman = state_space_gp_log_likelihood(kernel, times, values, parameters, noise)
        semisep = semiseparable_gp_log_likelihood(
            kernel, times, values, parameters, noise
        )
        self.assertLessEqual(abs(kalman - semisep), 1e-9 * abs(kalman))
        result = state_space_gp_posterior(kernel, times, values, parameters, noise)
        self.assertLessEqual(abs(result.log_likelihood - kalman), 1e-9 * abs(kalman))
        factor = semiseparable_gp_covariance(kernel, times, parameters, noise).factor()
        alpha = factor.solve(values)
        for index in range(0, 500):
            expected = values[index] - noise * alpha[index]
            self.assertLessEqual(abs(result.mean[index] - expected), 1e-9)
        upper = 1.5 * noise / (1.5 + noise)
        for value in result.variance:
            self.assertGreaterEqual(value, -1e-9)
            self.assertLessEqual(value, upper + 1e-9)


if __name__ == "__main__":
    unittest.main()
