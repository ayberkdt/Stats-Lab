"""Measurement-aware information gain and optimal approximate designs.

The classical designs of :mod:`uncertis.measurement.design.optimal.classical` assume
independent observations with one common noise variance, and the Bayesian designs of
:mod:`uncertis.measurement.design.bayesian.expected_gain` assume known Gaussian noise. A
measured quantity carries more structure: a bias shared by every reading, a noise level
that depends on the condition or on the parameter, and calibration readings that inform
the bias but not the physical parameter directly. This module scores experiments with
that observation chain.

Information gain with a shared offset (EQ-MEAS-DES-001): for readings
``y_i = theta + b + e_i`` with ``theta ~ N(m, v)``, ``b ~ N(0, s)`` and
independent noise ``e_i ~ N(0, r)``, the expected information gain about
``theta`` after ``n`` readings is ``1/2 ln(1 + v / (r / n + s))``. It
saturates at ``1/2 ln(1 + v / s)``: repeating the reading cannot remove a
shared offset.

Fisher information with parameter-dependent covariance (EQ-MEAS-DES-002):
``I_ij = mu_i' R^-1 mu_j + 1/2 tr(R^-1 R_i R^-1 R_j)``; the second term is
the information carried by the noise level and is zero only when ``R`` does
not depend on the parameters.

Approximate designs (EQ-MEAS-DES-003 to EQ-MEAS-DES-005): with condition
dependent noise variance ``s(x)`` the information matrix is
``M(xi) = sum_i w_i f(x_i) f(x_i)' / s(x_i)``, so a D-optimal design is the
classical one for the scaled basis ``f / sqrt(s)``, certified by the
Kiefer-Wolfowitz sensitivity maximum ``p``. The c-optimal design for a
contrast ``c`` minimizes ``c' M^-1 c`` and is certified by
``max_x (f(x)' M^-1 c)^2 <= c' M^-1 c``.

Calibration allocation (EQ-MEAS-DES-006): ``n`` readings of the quantity and
``k`` calibration readings of the offset give an exact information gain
about ``theta`` alone; the calibration readings carry no information about
``theta`` by themselves, so the gain of a set of readings is not submodular
in this setting and a greedy guarantee does not apply
(see [REF-NEMHAUSER-WOLSEY-FISHER-1978]). The allocation search is
exhaustive.

Main entry points:
    ``shared_offset_information_gain``, ``shared_offset_information_limit``,
    ``readings_for_information_fraction``, ``shared_offset_covariance``:
        saturation of the information from repeated readings.
    ``gaussian_fisher_information``: Fisher information of a Gaussian model
        with parameter-dependent mean and covariance.
    ``MeasurementAwareDesignProblem``: candidates, basis and condition
        dependent noise variance, with adapters to the classical design API.
    ``c_optimal_design``, ``line_c_optimal_masses``: c-optimal approximate
        designs and the straight-line closed form.
    ``round_design_with_report``: exact ``n``-run design from approximate
        weights with the loss in D-efficiency stated.
    ``calibration_information_gain``, ``search_calibration_allocation``:
        calibration readings versus repeated readings under a budget.

Assumptions:
    Linear-Gaussian information gain, local (Fisher) information for
    nonlinear models, a finite candidate set, and independent readings except
    for the stated shared offset.

Common pitfalls:
    - The information of a design is per run; a design with ``n`` runs has
      ``n M``.
    - A c-optimal design can have a singular information matrix (the one-point
      design at the prediction point); the multiplicative algorithm here
      starts from uniform weights and reports ``converged=False`` instead of
      returning a singular result.
    - A rounded design is not D-optimal; read ``RoundingReport`` for the
      efficiency actually retained.

References:
    [REF-LINDLEY-1956], [REF-PUKELSHEIM-2006], [REF-KIEFER-WOLFOWITZ-1960],
    [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-PUKELSHEIM-RIEDER-1992],
    [REF-NEMHAUSER-WOLSEY-FISHER-1978].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import (
    require_finite_real,
)
from uncertis.measurement.design.metrology._shared import count as _count
from uncertis.measurement.design.metrology._shared import point as _point
from uncertis.measurement.design.optimal.classical import (
    ApproximateDesign,
    Basis,
    EquivalenceCheck,
    ExactDesign,
    OptimalDesignResult,
    d_efficiency,
    d_optimal_design,
    efficient_rounding,
    equivalence_check,
    information_matrix,
)
from uncertis.numerics.linalg import Matrix, Vector, as_matrix, inverse_spd, solve_spd

NoiseVariance = Callable[[Vector], float]
"""Noise variance of one reading as a function of the design point."""

__all__ = [
    "AllocationScore",
    "AllocationSearch",
    "COptimalResult",
    "GaussianFisherInformation",
    "MeasurementAwareDesignProblem",
    "RoundingReport",
    "c_optimal_design",
    "calibration_information_gain",
    "gaussian_fisher_information",
    "line_c_optimal_masses",
    "line_prediction_variance",
    "readings_for_information_fraction",
    "round_design_with_report",
    "search_calibration_allocation",
    "shared_offset_covariance",
    "shared_offset_information_gain",
    "shared_offset_information_limit",
]


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _positive(value: float, name: str) -> float:
    """Return a strictly positive finite real.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    number = require_finite_real(value, name=name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


# ---------------------------------------------------------------------------
# Information gain with a shared offset
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-001")
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, scalar Gaussian example, pp. 99-100 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the scalar normal prior/noise log-ratio. The effective variance "
        "of the sample mean with a shared offset is derived in the library."
    ),
)
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.shared_offset_information_gain",
    operation="measurement.design.shared_offset_information",
)
def shared_offset_information_gain(
    prior_variance: float,
    noise_variance: float,
    offset_variance: float,
    readings: int,
) -> float:
    """Return the information gain about ``theta`` from repeated readings.

    For ``y_i = theta + b + e_i`` with ``theta ~ N(m, v)``, a shared offset
    ``b ~ N(0, s)`` and independent ``e_i ~ N(0, r)``, the mean of the
    readings is sufficient for ``theta`` and has variance ``r / n + s``.
    The expected information gain in nats is
    ``1/2 ln(1 + v / (r / n + s))``. With ``s = 0`` it reduces to
    ``1/2 ln(1 + n v / r)``; with ``s > 0`` it is bounded by
    :func:`shared_offset_information_limit`.

    Args:
        prior_variance: Prior variance ``v > 0`` of ``theta``.
        noise_variance: Independent reading variance ``r > 0``.
        offset_variance: Shared offset variance ``s >= 0``.
        readings: Number of readings ``n >= 1``.

    Returns:
        Expected information gain in nats.

    Raises:
        ValueError: If a variance is out of range or ``readings < 1``.

    Equation:
        [EQ-MEAS-DES-001].

    References:
        [REF-LINDLEY-1956], [REF-PUKELSHEIM-2006].

    """
    v = _positive(prior_variance, "prior_variance")
    r = _positive(noise_variance, "noise_variance")
    s = require_finite_real(offset_variance, name="offset_variance")
    if s < 0.0:
        raise ValueError("offset_variance must be non-negative")
    n = _count(readings, "readings", minimum=1)
    return 0.5 * math.log1p(v / (r / n + s))


@_equation("EQ-MEAS-DES-001")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The independent Gaussian repeated-reading example grows without bound. "
        "It does not derive the finite saturation limit for a shared offset."
    ),
)
@_scientific_method(
    "uncertis.shared_offset_information_limit",
    operation="measurement.design.shared_offset_information",
)
def shared_offset_information_limit(
    prior_variance: float, offset_variance: float
) -> float:
    """Return the limit of the information gain as the readings grow.

    The limit ``1/2 ln(1 + v / s)`` is the information about ``theta`` in
    an infinite number of readings that share one offset of variance ``s``.

    Args:
        prior_variance: Prior variance ``v > 0``.
        offset_variance: Shared offset variance ``s > 0``.

    Returns:
        Limit in nats.

    Raises:
        ValueError: If a variance is not positive.

    Equation:
        [EQ-MEAS-DES-001].

    References:
        [REF-LINDLEY-1956].

    """
    v = _positive(prior_variance, "prior_variance")
    s = _positive(offset_variance, "offset_variance")
    return 0.5 * math.log1p(v / s)


@_equation("EQ-MEAS-DES-001")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Section 6 derives a stopping count for independent Gaussian readings. "
        "It does not derive the specified fraction of a shared-offset "
        "saturation bound or its stopping count."
    ),
)
@_scientific_method(
    "uncertis.readings_for_information_fraction",
    operation="measurement.design.reading_count_for_target",
)
def readings_for_information_fraction(
    prior_variance: float,
    noise_variance: float,
    offset_variance: float,
    fraction: float,
) -> int | None:
    """Return the fewest readings that reach a fraction of the limit.

    With ``q = (1 + v / s)^f - 1`` the condition
    ``1/2 ln(1 + v / (r / n + s)) >= f * limit`` is
    ``n >= r / (v / q - s)``, possible only when ``v / q > s``, which holds
    for every ``0 < f < 1``.

    Args:
        prior_variance: Prior variance ``v > 0``.
        noise_variance: Reading variance ``r > 0``.
        offset_variance: Shared offset variance ``s > 0``.
        fraction: Target fraction ``f`` of the limit, ``0 < f < 1``.

    Returns:
        The smallest integer ``n``, or ``None`` when ``fraction >= 1``
        (no finite number of readings reaches the limit).

    Raises:
        ValueError: If a variance is not positive or ``fraction <= 0``.

    Equation:
        [EQ-MEAS-DES-001].

    References:
        [REF-LINDLEY-1956].

    """
    v = _positive(prior_variance, "prior_variance")
    r = _positive(noise_variance, "noise_variance")
    s = _positive(offset_variance, "offset_variance")
    f = require_finite_real(fraction, name="fraction")
    if f <= 0.0:
        raise ValueError("fraction must be positive")
    if f >= 1.0:
        return None
    q = math.expm1(f * math.log1p(v / s))
    n = max(1, math.ceil(r / (v / q - s)))
    while n > 1 and shared_offset_information_gain(
        v, r, s, n - 1
    ) >= f * shared_offset_information_limit(v, s):
        n -= 1
    while shared_offset_information_gain(v, r, s, n) < f * (
        shared_offset_information_limit(v, s)
    ):
        n += 1
    return n


@_equation("EQ-MEAS-DES-001")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The paper treats known multivariate normal noise covariance but does "
        "not specify the rank-one random shared offset and independent reading "
        "noise used here."
    ),
)
@_scientific_method(
    "uncertis.shared_offset_covariance",
    operation="measurement.design.shared_offset_information",
)
def shared_offset_covariance(
    readings: int, noise_variance: float, offset_variance: float
) -> Matrix:
    """Return the noise covariance ``r I + s 1 1'`` of shared-offset readings.

    It can be passed as ``noise_covariance`` to
    :func:`uncertis.measurement.design.linear_gaussian_information_gain` with the
    Jacobian of ones, which evaluates the joint log-determinant form of the
    same gain.

    Args:
        readings: Number of readings ``n >= 1``.
        noise_variance: Independent variance ``r > 0``.
        offset_variance: Shared variance ``s >= 0``.

    Returns:
        The ``n`` by ``n`` covariance matrix.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-MEAS-DES-001].

    References:
        [REF-LINDLEY-1956].

    """
    n = _count(readings, "readings", minimum=1)
    r = _positive(noise_variance, "noise_variance")
    s = require_finite_real(offset_variance, name="offset_variance")
    if s < 0.0:
        raise ValueError("offset_variance must be non-negative")
    return tuple(tuple(s + (r if i == j else 0.0) for j in range(n)) for i in range(n))


# ---------------------------------------------------------------------------
# Fisher information with parameter-dependent covariance
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GaussianFisherInformation:
    """Fisher information of a Gaussian model split into its two sources.

    Args:
        mean_term: ``mu_i' R^-1 mu_j``, the information in the mean.
        variance_term: ``1/2 tr(R^-1 R_i R^-1 R_j)``, the information in the
            noise level.
        total: Sum of the two terms.

    References:
        [EQ-MEAS-DES-002].

    """

    mean_term: Matrix
    variance_term: Matrix
    total: Matrix


@_equation("EQ-MEAS-DES-002")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.gaussian_fisher_information",
    operation="measurement.design.fisher_information",
)
def gaussian_fisher_information(
    mean_derivatives: Sequence[Sequence[float]],
    covariance: Sequence[Sequence[float]],
    covariance_derivatives: Sequence[Sequence[Sequence[float]]] | None = None,
) -> GaussianFisherInformation:
    """Return the Fisher information of ``z ~ N(mu(theta), R(theta))``.

    ``I_ij = mu_i' R^-1 mu_j + 1/2 tr(R^-1 R_i R^-1 R_j)`` with
    ``mu_i = d mu / d theta_i`` and ``R_i = d R / d theta_i``. The solves use
    the Cholesky factor of ``R``; ``R^-1 R_i`` is formed column by column.

    Args:
        mean_derivatives: One derivative vector ``mu_i`` (length ``m``) per
            parameter.
        covariance: SPD ``m`` by ``m`` covariance ``R`` at the parameter.
        covariance_derivatives: One ``m`` by ``m`` matrix ``R_i`` per
            parameter, or ``None`` when ``R`` does not depend on theta.

    Returns:
        The mean term, the variance term and their sum.

    Raises:
        ValueError: If shapes disagree or ``R`` is not positive definite.

    Equation:
        [EQ-MEAS-DES-002].

    References:
        [REF-PUKELSHEIM-2006], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    r_matrix = as_matrix(covariance, name="covariance", square=True)
    m = len(r_matrix)
    mus = [tuple(float(x) for x in row) for row in mean_derivatives]
    p = len(mus)
    if p == 0 or any(len(mu) != m for mu in mus):
        raise ValueError("mean_derivatives need one length-m vector per parameter")
    solved = [solve_spd(r_matrix, mu) for mu in mus]
    mean_term = tuple(
        tuple(
            sum(a * b for a, b in zip(mus[i], solved[j], strict=True)) for j in range(p)
        )
        for i in range(p)
    )
    if covariance_derivatives is None:
        zero = tuple(tuple(0.0 for _ in range(p)) for _ in range(p))
        return GaussianFisherInformation(mean_term, zero, mean_term)
    if len(covariance_derivatives) != p:
        raise ValueError("covariance_derivatives need one matrix per parameter")
    inverse = inverse_spd(r_matrix)
    products: list[Matrix] = []
    for derivative in covariance_derivatives:
        d_matrix = as_matrix(derivative, name="covariance_derivative")
        if len(d_matrix) != m or any(len(row) != m for row in d_matrix):
            raise ValueError("each covariance derivative must be m by m")
        products.append(
            tuple(
                tuple(
                    sum(inverse[a][c] * d_matrix[c][b] for c in range(m))
                    for b in range(m)
                )
                for a in range(m)
            )
        )
    variance_term = tuple(
        tuple(
            0.5
            * sum(
                products[i][a][b] * products[j][b][a]
                for a in range(m)
                for b in range(m)
            )
            for j in range(p)
        )
        for i in range(p)
    )
    total = tuple(
        tuple(mean_term[i][j] + variance_term[i][j] for j in range(p)) for i in range(p)
    )
    return GaussianFisherInformation(mean_term, variance_term, total)


# ---------------------------------------------------------------------------
# Design problem with condition-dependent noise
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasurementAwareDesignProblem:
    """Candidates, regression basis and condition-dependent noise variance.

    The information of one reading at ``x`` is ``f(x) f(x)' / s(x)``. The
    problem hands the scaled basis ``f / sqrt(s)`` to the classical design
    functions, so their criteria, algorithms and the equivalence check apply
    unchanged.

    Args:
        candidates: Finite design space (numbers or sequences).
        basis: Regression basis ``f``.
        noise_variance: ``s(x) > 0`` as a function of the point (the point is
            a tuple); ``None`` means unit variance.

    Raises:
        ValueError: If there are no candidates or a variance is not positive.

    Equation:
        [EQ-MEAS-DES-003].

    References:
        [REF-KIEFER-WOLFOWITZ-1960], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    candidates: tuple[Vector, ...]
    basis: Basis
    noise_variance: NoiseVariance | None = None

    @_equation("EQ-MEAS-DES-003")
    def __post_init__(self) -> None:
        """Normalize candidates and check the noise variance on them.

        References:
            [EQ-MEAS-DES-003]. No equation is evaluated.

        """
        points = tuple(_point(c) for c in self.candidates)
        if not points:
            raise ValueError("candidates must not be empty")
        object.__setattr__(self, "candidates", points)
        for point in points:
            self.variance_at(point)

    @_equation("EQ-MEAS-DES-003")
    def variance_at(self, point: object) -> float:
        """Return the noise variance ``s(x)`` at a point.

        Args:
            point: Design point.

        Returns:
            The positive variance.

        Raises:
            ValueError: If the variance is not positive and finite.

        References:
            [EQ-MEAS-DES-003]. No equation is evaluated.

        """
        if self.noise_variance is None:
            return 1.0
        return _positive(self.noise_variance(_point(point)), "noise variance")

    @_equation("EQ-MEAS-DES-003")
    def weighted_basis(self) -> Basis:
        """Return the scaled basis ``f(x) / sqrt(s(x))``.

        Returns:
            A basis for
            :func:`uncertis.measurement.design.optimal.classical.d_optimal_design` and
            the other classical functions.

        References:
            [EQ-MEAS-DES-003]. No equation is evaluated beyond the scaling.

        """

        def scaled(point: Vector) -> Sequence[float]:
            """Evaluate ``f(x) / sqrt(s(x))``.

            References:
                [EQ-MEAS-DES-003].

            """
            scale = math.sqrt(self.variance_at(point))
            return tuple(float(v) / scale for v in self.basis(point))

        return scaled

    @_equation("EQ-MEAS-DES-003")
    @_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
    def information(self, design: ApproximateDesign) -> Matrix:
        """Return ``M(xi) = sum_i w_i f f' / s`` of a design.

        Args:
            design: Approximate design.

        Returns:
            The normalized information matrix.

        Equation:
            [EQ-MEAS-DES-003].

        References:
            [REF-ATKINSON-DONEV-TOBIAS-2007].

        """
        return information_matrix(design, self.weighted_basis())

    @_equation("EQ-MEAS-DES-003")
    @_source(
        "REF-KIEFER-WOLFOWITZ-1960",
        where="Eq. (1)",
        review="equation_read",
        relation="background",
        note="Locator read in the archived open-access copy (www.cambridge.org).",
    )
    @_source("REF-SILVEY-TITTERINGTON-TORSNEY-1978", where=None, relation="background")
    def d_optimal(
        self,
        *,
        method: str = "multiplicative",
        tolerance: float = 1e-6,
        max_iterations: int = 10000,
    ) -> OptimalDesignResult:
        """Compute the approximate D-optimal design on the candidates.

        Args:
            method: ``"multiplicative"`` or ``"fedorov-wynn"``.
            tolerance: Relative stopping tolerance of the certificate.
            max_iterations: Iteration limit.

        Returns:
            The classical result; its ``equivalence`` field is the
            Kiefer-Wolfowitz certificate for the weighted model.

        Equation:
            [EQ-MEAS-DES-003].

        References:
            [REF-KIEFER-WOLFOWITZ-1960, Eq. (1)],
            [REF-SILVEY-TITTERINGTON-TORSNEY-1978].

        """
        return d_optimal_design(
            self.candidates,
            self.weighted_basis(),
            method=method,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )

    @_equation("EQ-MEAS-DES-003")
    @_source(
        "REF-KIEFER-WOLFOWITZ-1960",
        where="Eq. (3)",
        review="equation_read",
        relation="background",
        note="Locator read in the archived open-access copy (www.cambridge.org).",
    )
    @_source("REF-PUKELSHEIM-2006", where=None, relation="background")
    def certificate(
        self, design: ApproximateDesign, *, tolerance: float = 1e-3
    ) -> EquivalenceCheck:
        """Check the equivalence theorem for a design on the candidates.

        The sensitivity function is ``d(x) = f(x)' M^-1 f(x) / s(x)``; the
        design is D-optimal iff its maximum over the candidates is ``p``.

        Args:
            design: Design with nonsingular ``M``.
            tolerance: Relative tolerance.

        Returns:
            The classical certificate for the weighted basis.

        Equation:
            [EQ-MEAS-DES-003].

        References:
            [REF-KIEFER-WOLFOWITZ-1960, Eq. (3)], [REF-PUKELSHEIM-2006].

        """
        return equivalence_check(
            design, self.weighted_basis(), self.candidates, tolerance=tolerance
        )

    @_equation("EQ-MEAS-DES-004")
    @_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
    @_source("REF-PUKELSHEIM-2006", where=None, relation="background")
    def c_optimal(
        self,
        contrast: Sequence[float],
        *,
        tolerance: float = 1e-6,
        max_iterations: int = 10000,
    ) -> COptimalResult:
        """Compute the approximate c-optimal design on the candidates.

        Args:
            contrast: Vector ``c`` of the linear function ``c' beta``.
            tolerance: Relative tolerance of the certificate.
            max_iterations: Iteration limit.

        Returns:
            The design and its certificate.

        Equation:
            [EQ-MEAS-DES-004].

        References:
            [REF-PUKELSHEIM-2006], [REF-ATKINSON-DONEV-TOBIAS-2007].

        """
        return c_optimal_design(
            self.candidates,
            self.weighted_basis(),
            contrast,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )


# ---------------------------------------------------------------------------
# c-optimal designs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class COptimalResult:
    """Approximate c-optimal design with its optimality certificate.

    Args:
        design: Weights on the candidates (weights below ``1e-12`` dropped).
        variance: ``c' M^-1 c`` of the final weights.
        max_ratio: ``max_x (f(x)' M^-1 c)^2 / (c' M^-1 c)``; at most 1 at a
            c-optimal design, with equality on the support.
        support_ratios: The same ratio at the support points.
        iterations: Multiplicative iterations performed.
        converged: Whether ``max_ratio <= 1 + tolerance`` was reached.

    References:
        [EQ-MEAS-DES-004].

    """

    design: ApproximateDesign
    variance: float
    max_ratio: float
    support_ratios: Vector
    iterations: int
    converged: bool


@_equation("EQ-MEAS-DES-004")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_source("REF-SILVEY-TITTERINGTON-TORSNEY-1978", where=None, relation="background")
@_scientific_method(
    "uncertis.c_optimal_design", operation="measurement.design.optimal_design_weights"
)
def c_optimal_design(
    candidates: Sequence[object],
    basis: Basis,
    contrast: Sequence[float],
    *,
    tolerance: float = 1e-6,
    max_iterations: int = 10000,
) -> COptimalResult:
    """Compute an approximate c-optimal design on a finite candidate set.

    The damped multiplicative iteration
    ``w_i <- w_i |f_i' M^-1 c| / sum_j w_j |f_j' M^-1 c|`` keeps the weights
    positive and summing to one. Its fixed points satisfy
    ``|f_i' M^-1 c|`` constant on the support, the stationarity condition of
    ``c' M^-1 c``. The undamped step ``w_i (f_i' M^-1 c)^2 / (c' M^-1 c)``
    also preserves the weight sum but oscillates between two designs on the
    straight-line example, so it is not used. Convergence is not proved here;
    the certificate below is what is checked.
    The equivalence theorem for c-optimality states that a design whose
    information matrix has ``c`` in its range is c-optimal iff
    ``(f(x)' M^- c)^2 <= c' M^- c`` for every candidate. The iteration stops
    when the largest ratio is at most ``1 + tolerance``.

    Args:
        candidates: Finite design space.
        basis: Regression basis.
        contrast: Contrast vector ``c`` of the basis length.
        tolerance: Positive relative tolerance.
        max_iterations: Positive iteration limit.

    Returns:
        The design, its variance factor and the certificate.

    Raises:
        ValueError: For invalid settings, a zero contrast or a singular
            starting information matrix.

    Equation:
        [EQ-MEAS-DES-004].

    References:
        [REF-PUKELSHEIM-2006], [REF-SILVEY-TITTERINGTON-TORSNEY-1978].

    """
    relative = _positive(tolerance, "tolerance")
    limit = _count(max_iterations, "max_iterations", minimum=1)
    points = tuple(_point(c) for c in candidates)
    if not points:
        raise ValueError("candidates must not be empty")
    rows = tuple(tuple(float(v) for v in basis(point)) for point in points)
    p = len(rows[0])
    if any(len(row) != p for row in rows):
        raise ValueError("the basis must return vectors of one length")
    c = tuple(float(v) for v in contrast)
    if len(c) != p or all(v == 0.0 for v in c):
        raise ValueError("contrast must be non-zero with one entry per basis term")
    weights = [1.0 / len(points)] * len(points)

    def moment() -> Matrix:
        """Return ``sum_i w_i f_i f_i'``.

        References:
            [EQ-OED-INFO-001].

        """
        return tuple(
            tuple(
                math.fsum(w * r[a] * r[b] for w, r in zip(weights, rows, strict=True))
                for b in range(p)
            )
            for a in range(p)
        )

    def ratios() -> tuple[float, tuple[float, ...]] | None:
        """Return ``c' M^-1 c`` and the ratios, or ``None`` if singular.

        References:
            [EQ-MEAS-DES-004].

        """
        try:
            z = solve_spd(moment(), c)
        except ValueError:
            return None
        variance = sum(a * b for a, b in zip(c, z, strict=True))
        if not variance > 0.0:
            return None
        return variance, tuple(
            sum(a * b for a, b in zip(row, z, strict=True)) ** 2 / variance
            for row in rows
        )

    state = ratios()
    if state is None:
        raise ValueError("the starting design has a singular information matrix")
    iterations = 0
    converged = False
    while True:
        variance, rho = state
        if max(rho) <= 1.0 + relative:
            converged = True
            break
        if iterations >= limit:
            break
        trial = [w * math.sqrt(q) for w, q in zip(weights, rho, strict=True)]
        total = math.fsum(trial)
        previous = weights
        weights = [w / total for w in trial]
        next_state = ratios()
        if next_state is None:
            weights = previous
            break
        state = next_state
        iterations += 1
    variance, rho = state
    kept = [i for i, w in enumerate(weights) if w > 1e-12]
    mass = math.fsum(weights[i] for i in kept)
    design = ApproximateDesign(
        tuple(points[i] for i in kept), tuple(weights[i] / mass for i in kept)
    )
    return COptimalResult(
        design,
        variance,
        max(rho),
        tuple(rho[i] for i in kept),
        iterations,
        converged,
    )


@_equation("EQ-MEAS-DES-005")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.line_prediction_variance",
    operation="measurement.design.prediction_variance",
)
def line_prediction_variance(mass_plus: float, x0: float) -> float:
    """Return the prediction variance factor of an end-point line design.

    For ``E y = b0 + b1 x`` on ``[-1, 1]`` with mass ``w`` at ``+1`` and
    ``1 - w`` at ``-1``, ``m1 = 2 w - 1`` and the variance factor of the
    predicted mean at ``x0`` is ``(1, x0) M^-1 (1, x0)' =
    (1 - 2 m1 x0 + x0^2) / (1 - m1^2)``.

    Args:
        mass_plus: Mass ``w`` at ``+1``, ``0 < w < 1``.
        x0: Prediction point.

    Returns:
        The variance factor (per run, in units of the noise variance).

    Raises:
        ValueError: If ``w`` is not strictly between 0 and 1.

    Equation:
        [EQ-MEAS-DES-005].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    w = require_finite_real(mass_plus, name="mass_plus")
    if not 0.0 < w < 1.0:
        raise ValueError("mass_plus must lie strictly between 0 and 1")
    x = require_finite_real(x0, name="x0")
    m1 = 2.0 * w - 1.0
    return (1.0 - 2.0 * m1 * x + x * x) / (1.0 - m1 * m1)


@_equation("EQ-MEAS-DES-005")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.line_c_optimal_masses",
    operation="measurement.design.optimal_design_weights",
)
def line_c_optimal_masses(x0: float) -> tuple[float, float]:
    """Return the c-optimal end-point masses for predicting at ``x0``.

    Minimizing :func:`line_prediction_variance` over ``m1`` gives
    ``m1 = x0`` and the masses ``(1 - x0) / 2`` at ``-1`` and
    ``(1 + x0) / 2`` at ``+1``; the variance factor is exactly 1, the
    bound ``e1' M e1 = 1`` that holds for every design on ``[-1, 1]``.
    The information matrix stays nonsingular for ``|x0| < 1``.

    Args:
        x0: Prediction point with ``|x0| < 1``.

    Returns:
        The masses at ``-1`` and ``+1``.

    Raises:
        ValueError: If ``|x0| >= 1``.

    Equation:
        [EQ-MEAS-DES-005].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    x = require_finite_real(x0, name="x0")
    if abs(x) >= 1.0:
        raise ValueError("|x0| must be below 1")
    return (0.5 * (1.0 - x), 0.5 * (1.0 + x))


# ---------------------------------------------------------------------------
# Rounding
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RoundingReport:
    """Exact design obtained from approximate weights, with its cost.

    Args:
        exact: The ``n``-run design.
        runs: Number of runs ``n``.
        efficiency: D-efficiency of the rounded weights relative to the
            approximate design, ``(det M_exact / det M_approx)^(1/p)``.
        max_weight_change: Largest ``|n_i / n - w_i|``.

    References:
        [EQ-MEAS-DES-003], [EQ-OED-ROUND-001].

    """

    exact: ExactDesign
    runs: int
    efficiency: float
    max_weight_change: float


@_equation("EQ-OED-ROUND-001")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-PUKELSHEIM-RIEDER-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.round_design_with_report",
    operation="measurement.design.exact_design_rounding",
)
def round_design_with_report(
    problem: MeasurementAwareDesignProblem,
    design: ApproximateDesign,
    runs: int,
    *,
    min_weight: float = 1e-3,
) -> RoundingReport:
    """Round approximate weights to ``runs`` runs and report the loss.

    Support points with weight below ``min_weight`` are condensed away before
    the efficient rounding, otherwise runs are spent on the small residual
    weights that grid algorithms leave next to the optimal support. The
    rounded design is generally not D-optimal: its efficiency relative to the
    approximate design is reported, and for a small number of runs it can be
    well below one.

    Args:
        problem: The design problem (its weighting defines ``M``).
        design: Approximate design with nonsingular ``M``.
        runs: Positive number of runs.
        min_weight: Weight below which a point is dropped, in ``[0, 1)``.

    Returns:
        The exact design, its efficiency and the largest weight change.

    Raises:
        ValueError: If ``runs`` is not positive or ``min_weight`` is out of
            range.

    Equation:
        [EQ-OED-ROUND-001].

    References:
        [REF-PUKELSHEIM-RIEDER-1992], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    n = _count(runs, "runs", minimum=1)
    floor = require_finite_real(min_weight, name="min_weight")
    if not 0.0 <= floor < 1.0:
        raise ValueError("min_weight must lie in [0, 1)")
    condensed = design.condensed(min_weight=floor) if floor > 0.0 else design
    exact = efficient_rounding(condensed, n)
    rounded = exact.as_approximate()
    efficiency = d_efficiency(rounded, design, problem.weighted_basis())
    reference = dict(zip(design.points, design.weights, strict=True))
    change = max(
        abs(w - reference.get(pt, 0.0))
        for pt, w in zip(rounded.points, rounded.weights, strict=True)
    )
    return RoundingReport(exact, n, efficiency, change)


# ---------------------------------------------------------------------------
# Calibration allocation
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-006")
@_source(
    "REF-LINDLEY-1956",
    where="Sections 3-4, Definition 2 and Theorem 2 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Defines expected posterior information and its composition for "
        "sequential experiments. The shared-offset calibration covariance and "
        "the physics-only gain are local."
    ),
)
@_source("REF-NEMHAUSER-WOLSEY-FISHER-1978", where=None, relation="background")
@_scientific_method(
    "uncertis.calibration_information_gain",
    operation="measurement.design.expected_information_gain",
)
def calibration_information_gain(
    prior_variance: float,
    offset_variance: float,
    noise_variance: float,
    readings: int,
    calibration_variance: float,
    calibrations: int,
) -> float:
    """Return the information gain about ``theta`` alone with calibration.

    The readings are ``y_i = theta + b + e_i`` and the calibration readings
    are ``c_k = b + d_k`` with ``d_k ~ N(0, r_c)``; ``theta`` and ``b`` have
    independent Gaussian priors with variances ``v`` and ``s``. The posterior
    precision of ``(theta, b)`` is
    ``[[1/v + n/r, n/r], [n/r, 1/s + n/r + k/r_c]]`` and the information
    gain about ``theta`` after marginalizing ``b`` is
    ``1/2 ln(v / Var(theta | data))``, with the posterior variance the
    ``theta`` entry of the inverse precision. It does not reward learning
    ``b`` for its own sake. With ``k = 0`` it equals
    :func:`shared_offset_information_gain`; with ``n = 0`` it is zero.
    :func:`~uncertis.measurement.design.design_information` refuses ``n = 0`` (its
    effective variance ``r / n + s_k`` is undefined there) and agrees with
    this function for ``n >= 1``; here a count of zero is valid because the
    posterior precision of ``(theta, b)`` exists without any reading.

    Args:
        prior_variance: Prior variance ``v > 0`` of ``theta``.
        offset_variance: Prior variance ``s > 0`` of the offset.
        noise_variance: Reading variance ``r > 0``.
        readings: Number of readings ``n >= 0``.
        calibration_variance: Calibration variance ``r_c > 0``.
        calibrations: Number of calibration readings ``k >= 0``.

    Returns:
        Expected information gain about ``theta`` in nats.

    Raises:
        ValueError: If a variance is not positive or a count is negative.

    Equation:
        [EQ-MEAS-DES-006].

    References:
        [REF-LINDLEY-1956], [REF-NEMHAUSER-WOLSEY-FISHER-1978].

    """
    v = _positive(prior_variance, "prior_variance")
    s = _positive(offset_variance, "offset_variance")
    r = _positive(noise_variance, "noise_variance")
    rc = _positive(calibration_variance, "calibration_variance")
    n = _count(readings, "readings", minimum=0)
    k = _count(calibrations, "calibrations", minimum=0)
    a = 1.0 / v + n / r
    off = n / r
    d = 1.0 / s + n / r + k / rc
    posterior_variance = d / (a * d - off * off)
    return 0.5 * math.log(v / posterior_variance)


@dataclass(frozen=True, slots=True)
class AllocationScore:
    """One scored split of a budget between readings and calibration.

    Args:
        readings: Number of readings ``n``.
        calibrations: Number of calibration readings ``k``.
        cost: ``n * reading_cost + k * calibration_cost``.
        information_gain: Information gain about ``theta`` in nats.

    References:
        [EQ-MEAS-DES-006].

    """

    readings: int
    calibrations: int
    cost: float
    information_gain: float


@dataclass(frozen=True, slots=True)
class AllocationSearch:
    """Exhaustive search over allocations within a budget.

    Args:
        best: The highest-scoring feasible allocation (the cheapest, then the
            one with fewer calibrations, among ties within ``tie_tolerance``).
        scored: Every feasible allocation, best first.
        rejected: Number of allocations rejected for exceeding the budget
            before scoring.
        ties: Allocations within ``tie_tolerance`` of the best score.
        budget: The budget.
        unit: Cost unit label.

    References:
        [EQ-MEAS-DES-006].

    """

    best: AllocationScore
    scored: tuple[AllocationScore, ...]
    rejected: int
    ties: tuple[AllocationScore, ...]
    budget: float
    unit: str


@_equation("EQ-MEAS-DES-006")
@_source(
    "REF-LINDLEY-1956",
    where=(
        "Section 6, expected-information experiment selection, p. 99 (1959 "
        "Russian translation)"
    ),
    review="locator_checked",
    relation="background",
    note=(
        "Supports choosing the candidate with the highest expected information. "
        "The constrained integer allocation and scoring of this calibration "
        "model are local."
    ),
)
@_source("REF-NEMHAUSER-WOLSEY-FISHER-1978", where=None, relation="background")
@_scientific_method(
    "uncertis.search_calibration_allocation",
    operation="measurement.design.calibration_allocation",
)
def search_calibration_allocation(
    budget: float,
    reading_cost: float,
    calibration_cost: float,
    *,
    prior_variance: float,
    offset_variance: float,
    noise_variance: float,
    calibration_variance: float,
    max_calibrations: int | None = None,
    tie_tolerance: float = 1e-9,
    unit: str = "cost units",
) -> AllocationSearch:
    """Search the split of a budget between readings and calibration.

    Every pair ``(n, k)`` with ``n >= 1`` is enumerated; pairs whose cost
    exceeds the budget are counted as rejected and never scored. The
    information gain of a set of readings is not submodular here
    (calibration alone gives zero information about ``theta``, but after a
    reading it gives some), so no greedy guarantee is claimed and the search is
    exhaustive.

    Args:
        budget: Positive budget.
        reading_cost: Positive cost of one reading.
        calibration_cost: Positive cost of one calibration reading.
        prior_variance: Prior variance of ``theta``.
        offset_variance: Prior variance of the offset.
        noise_variance: Reading variance.
        calibration_variance: Calibration variance.
        max_calibrations: Optional cap on ``k`` (resource limit).
        tie_tolerance: Absolute score difference regarded as a tie.
        unit: Label of the cost unit, reported with the result.

    Returns:
        The best allocation, all scored allocations and the count of
        rejected ones.

    Raises:
        ValueError: If no allocation with ``n >= 1`` fits the budget or an
            argument is out of range.

    Equation:
        [EQ-MEAS-DES-006].

    References:
        [REF-NEMHAUSER-WOLSEY-FISHER-1978], [REF-LINDLEY-1956].

    """
    total = _positive(budget, "budget")
    cr = _positive(reading_cost, "reading_cost")
    cc = _positive(calibration_cost, "calibration_cost")
    tie = require_finite_real(tie_tolerance, name="tie_tolerance")
    if tie < 0.0:
        raise ValueError("tie_tolerance must be non-negative")
    # The feasibility test below allows a relative slack of 1e-12, so the
    # ranges use the same slack (floor(0.3 / 0.1) is 2 although 3 * 0.1
    # passes the test).
    slack = total * (1.0 + 1e-12)
    n_max = math.floor(slack / cr)
    k_cap = math.floor(slack / cc)
    # floor() of a quotient can stop one short of a count that the product
    # test below still accepts (budget 4.299999999995699, cost 0.1).
    if (n_max + 1) * cr <= slack:
        n_max += 1
    if (k_cap + 1) * cc <= slack:
        k_cap += 1
    if max_calibrations is not None:
        k_cap = min(k_cap, _count(max_calibrations, "max_calibrations", minimum=0))
    if n_max < 1:
        raise ValueError("the budget does not cover one reading")
    scored: list[AllocationScore] = []
    rejected = 0
    for n in range(1, n_max + 1):
        for k in range(0, k_cap + 1):
            cost = n * cr + k * cc
            if cost > slack:
                rejected += 1
                continue
            gain = calibration_information_gain(
                prior_variance,
                offset_variance,
                noise_variance,
                n,
                calibration_variance,
                k,
            )
            scored.append(AllocationScore(n, k, cost, gain))
    ordered = sorted(
        scored, key=lambda s: (-s.information_gain, s.cost, s.calibrations)
    )
    top = ordered[0].information_gain
    ties = tuple(s for s in ordered if top - s.information_gain <= tie)
    best = min(ties, key=lambda s: (s.cost, s.calibrations))
    return AllocationSearch(best, tuple(ordered), rejected, ties, total, unit)
