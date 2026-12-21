"""Matrix-free trace term of the Gaussian Fisher information.

For ``z ~ N(mu(theta), R(theta))`` the Fisher information is
``I_ij = mu_i' R^-1 mu_j + 1/2 tr(R^-1 R_i R^-1 R_j)``
[EQ-MEAS-DES-002]; the dense form is
:func:`uncertis.measurement.design.gaussian_fisher_information`, which factorizes ``R``
and forms ``R^-1 R_i`` column by column. When ``R`` and its derivatives
``R_i = dR/dtheta_i`` are only available as operators, this module estimates
the trace term by Rademacher probes and conjugate-gradient solves
[EQ-MEAS-DES-140]: for a probe ``z`` with entries ``+-1``,
``z' R^-1 R_i R^-1 R_j z = (R_i R^-1 z)' (R^-1 R_j z)`` (``R`` and ``R_i``
symmetric), which costs ``p + 1`` solves with ``R`` per probe for ``p``
parameters. The mean over the probes is unbiased; the standard error over the
probes is reported for every entry, and the solve counts are exact.

- :func:`gaussian_fisher_trace_term` returns the trace matrix
  ``T_ij = tr(R^-1 R_i R^-1 R_j)`` and the variance term ``T / 2``;
- :func:`matrix_free_gaussian_fisher_information` adds the mean term
  ``mu_i' R^-1 mu_j`` (``p`` more solves) and returns the existing
  :class:`~uncertis.measurement.design.GaussianFisherInformation`, so a matrix-free
  result can be compared entry by entry with the dense one.

Because ``T_ij = T_ji`` exactly, the two orderings of each pair are evaluated
from the same solves and averaged; the estimate returned is the average, so it
is symmetric to the last bit. The difference of the two orderings has mean zero
and is reported as a diagnostic (``asymmetry`` and ``asymmetry_z``). It is
NOT a guard: it does not detect a nonsymmetric derivative operator (the
expectation is the same for it) and it does not reliably flag solves that
stopped short of the tolerance (``require_converged`` and
``unconverged_solves`` do that). A gap at the rounding and solve-tolerance
floor counts as zero in ``asymmetry_z``. Symmetry of ``R`` and of every
``R_i`` is therefore probed up front by
:func:`uncertis.numerics.linalg.check_operator_symmetry` (two products each).

Assumptions:
    ``R`` symmetric positive definite and every ``R_i`` symmetric, as
    operators; the symmetry probe can refuse a visibly nonsymmetric one but
    cannot certify symmetry, and positive definiteness is only seen through
    the curvature test of the conjugate-gradient solves.

Common pitfalls:
    - The probe estimator is exact only when ``R^-1 R_i R^-1 R_j`` is
      diagonal, for example when ``R`` and every ``R_i`` are diagonal, since
      then ``z_a^2 = 1`` removes the probe noise; otherwise the error falls
      like ``1 / sqrt(probes)``.
    - The solve tolerance is relative to the right-hand side; a loose
      tolerance biases every entry, which the standard error over probes does
      not show.
    - A preconditioner speeds the solves up; it does not change the estimate
      beyond the solve tolerance.

Layer: ``design`` (5); uses :mod:`uncertis.numerics.linalg`, the random streams of
:mod:`uncertis.core` and :mod:`uncertis.measurement.design.metrology.gain`.

Experimental: the module is a new one and is meant to be registered as
experimental in ``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-MEAS-DES-002], [EQ-MEAS-DES-140], [EQ-LINALG-KRY-003],
    [REF-HUTCHINSON-1989], [REF-PUKELSHEIM-2006].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.measurement.design.metrology.gain import GaussianFisherInformation
from uncertis.numerics.linalg import (
    CountingOperator,
    LinearOperator,
    Matrix,
    OperatorCounts,
    Vector,
    check_operator_symmetry,
    conjugate_gradient,
    require_operator,
)

_EPS = 2.220446049250313e-16

__all__ = [
    "FisherTraceEstimate",
    "MatrixFreeGaussianFisher",
    "gaussian_fisher_trace_term",
    "matrix_free_gaussian_fisher_information",
]


@dataclass(frozen=True, slots=True)
class FisherTraceEstimate:
    """Estimate of ``T_ij = tr(R^-1 R_i R^-1 R_j)`` with its work counts.

    Attributes:
        trace_matrix: The ``p`` by ``p`` estimate (symmetric by construction).
        standard_error: Sample standard deviation over the probes divided by
            ``sqrt(probes)`` for each entry (``nan`` for one probe).
        variance_term: ``trace_matrix / 2``, the second term of
            [EQ-MEAS-DES-002].
        probes: Number of Rademacher probes.
        asymmetry: Largest ``|mean(a_ij) - mean(a_ji)|`` of the two orderings
            before they are averaged (mean zero in theory; neither a test of
            derivative symmetry nor a reliable flag of unfinished solves).
        asymmetry_z: Largest ``|mean(a_ij - a_ji)|`` over its own standard
            error. A pair whose mean gap is below the floor
            ``max(1000 eps, 10 tolerance)`` times the mean ``|a_ij| +
            |a_ji|`` is symmetric to rounding and the solve tolerance and
            counts as ``0`` (commuting ``R^-1 R_i`` and ``R^-1 R_j``);
            ``nan`` for one probe.
        solves: Number of conjugate-gradient solves with ``R``.
        solver_iterations: Total CG iterations over all solves.
        unconverged_solves: Solves that did not reach the tolerance.
        covariance_counts: Applications of ``R`` (solves, their start
            residuals and final residual checks, and the symmetry probe
            included).
        derivative_counts: Applications of each ``R_i`` (the symmetry probe
            included).
        preconditioner_applications: Applications of the preconditioner.

    References:
        [EQ-MEAS-DES-140].

    """

    trace_matrix: Matrix
    standard_error: Matrix
    variance_term: Matrix
    probes: int
    asymmetry: float
    asymmetry_z: float
    solves: int
    solver_iterations: int
    unconverged_solves: int
    covariance_counts: OperatorCounts
    derivative_counts: tuple[OperatorCounts, ...]
    preconditioner_applications: int


@dataclass(frozen=True, slots=True)
class MatrixFreeGaussianFisher:
    """Matrix-free Fisher information of a Gaussian model.

    Attributes:
        information: The mean term, the variance term and their sum, in the
            type of the dense routine
            :func:`uncertis.measurement.design.gaussian_fisher_information`.
        trace: The :class:`FisherTraceEstimate` behind the variance term.
        mean_solves: Solves with ``R`` for the mean term (``p``).
        total_solves: ``trace.solves + mean_solves``.

    References:
        [EQ-MEAS-DES-002], [EQ-MEAS-DES-140].

    """

    information: GaussianFisherInformation
    trace: FisherTraceEstimate
    mean_solves: int
    total_solves: int


@_equation("EQ-LINALG-KRY-003")
def _mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    """Return the sample mean and its standard error.

    Args:
        values: Per-probe values.

    Returns:
        The mean and ``sd / sqrt(s)`` (``nan`` for one value).

    References:
        [EQ-LINALG-KRY-003].

    """
    count = len(values)
    mean = math.fsum(values) / count
    if count < 2:
        return mean, math.nan
    variance = math.fsum((v - mean) ** 2 for v in values) / (count - 1)
    return mean, math.sqrt(variance / count)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _require_square(operator: LinearOperator, size: int, name: str) -> None:
    """Refuse an operator that is not ``size`` by ``size``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No mathematical
        equation is evaluated.

    """
    if operator.shape != (size, size):
        raise ValueError(f"{name} must be {size} by {size}, got {operator.shape}")


@_equation("EQ-LINALG-KRY-003")
@_equation("EQ-MEAS-DES-140")
@_source("REF-HUTCHINSON-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.gaussian_fisher_trace_term",
    operation="measurement.design.fisher_trace_term",
)
def gaussian_fisher_trace_term(
    covariance: LinearOperator,
    covariance_derivatives: Sequence[LinearOperator],
    *,
    probes: int = 30,
    seed: int | RandomStream | None = 0,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    preconditioner: LinearOperator | None = None,
    require_converged: bool = True,
    symmetry_tolerance: float | None = 1e-8,
) -> FisherTraceEstimate:
    """Estimate ``tr(R^-1 R_i R^-1 R_j)`` for all pairs by probes and CG.

    Per probe ``z`` (entries ``+-1``, probe ``k`` from the stream child
    ``("fisher_trace", k)``): ``u = R^-1 z``, ``y_j = R^-1 R_j z`` and the
    entry sample ``(R_i u)' y_j``; the two orderings ``(i, j)`` and ``(j, i)``
    are averaged [EQ-MEAS-DES-140]. All solves use
    :func:`uncertis.numerics.linalg.conjugate_gradient`, optionally preconditioned.

    Args:
        covariance: SPD operator ``R`` (``m`` by ``m``).
        covariance_derivatives: Symmetric ``m`` by ``m`` operators ``R_i``,
            at least one.
        probes: Positive number of probes.
        seed: Seed or stream of the probes.
        tolerance: Relative CG tolerance of every solve.
        max_iterations: CG iteration cap per solve (default ``2 m``).
        preconditioner: Optional ``P ~ R^-1`` passed to every solve.
        require_converged: Raise if a solve does not reach the tolerance
            (default); when false the count is reported.
        symmetry_tolerance: ``None`` to skip, or the tolerance of the
            two-product symmetry probe of ``R`` and of every ``R_i``.

    Returns:
        :class:`FisherTraceEstimate`.

    Raises:
        ValueError: If shapes disagree, no derivative is given, an operator
            fails the symmetry probe, or a solve fails and
            ``require_converged`` is set.
        TypeError: If an argument has a wrong type.

    Equation:
        [EQ-MEAS-DES-140].

    References:
        [REF-HUTCHINSON-1989], [EQ-LINALG-KRY-003].

    """
    if not isinstance(require_converged, bool):
        raise TypeError("require_converged must be bool")
    cov = CountingOperator(require_operator(covariance, name="covariance"))
    size = cov.shape[0]
    _require_square(cov, size, "covariance")
    if not covariance_derivatives:
        raise ValueError("covariance_derivatives must be non-empty")
    derivs = [
        CountingOperator(require_operator(d, name="covariance derivative"))
        for d in covariance_derivatives
    ]
    for derivative in derivs:
        _require_square(derivative, size, "covariance derivative")
    if isinstance(probes, bool) or not isinstance(probes, int) or probes < 1:
        raise ValueError("probes must be a positive integer")
    stream = resolve_stream(seed)
    if symmetry_tolerance is not None and size > 1:
        check_operator_symmetry(cov, tolerance=symmetry_tolerance, seed=0)
        for derivative in derivs:
            check_operator_symmetry(derivative, tolerance=symmetry_tolerance, seed=0)
    p = len(derivs)
    state = {"solves": 0, "iterations": 0, "bad": 0, "pre": 0}

    def solve(rhs: Vector) -> Vector:
        """Solve ``R x = rhs`` by CG and update the counters.

        References:
            [EQ-LINALG-KRY-004].

        """
        result = conjugate_gradient(
            cov,
            rhs,
            tolerance=tolerance,
            max_iterations=max_iterations,
            preconditioner=preconditioner,
        )
        state["solves"] += 1
        state["iterations"] += result.iterations
        state["pre"] += getattr(result, "preconditioner_applications", 0)
        if not result.converged:
            state["bad"] += 1
            if require_converged:
                raise ValueError(
                    "a covariance solve did not converge "
                    f"(stop reason {result.stop_reason!r}); "
                    "loosen the tolerance, raise max_iterations or "
                    "precondition"
                )
        return result.solution

    ordered: list[list[list[float]]] = [[[] for _ in range(p)] for _ in range(p)]
    for k in range(probes):
        generator = stream.child("fisher_trace", k).generator()
        z = [1.0 if generator.random() < 0.5 else -1.0 for _ in range(size)]
        u = solve(tuple(z))
        left = [derivative.matvec(u) for derivative in derivs]
        right = [solve(derivative.matvec(z)) for derivative in derivs]
        for i in range(p):
            for j in range(p):
                ordered[i][j].append(
                    math.fsum(a * c for a, c in zip(left[i], right[j], strict=True))
                )
    trace: list[list[float]] = []
    error: list[list[float]] = []
    asymmetry = 0.0
    asymmetry_z = 0.0
    for i in range(p):
        trace_row: list[float] = []
        error_row: list[float] = []
        for j in range(p):
            symmetric = [
                0.5 * (a + c) for a, c in zip(ordered[i][j], ordered[j][i], strict=True)
            ]
            mean, se = _mean_and_error(symmetric)
            trace_row.append(mean)
            error_row.append(se)
            if j > i:
                gap = [a - c for a, c in zip(ordered[i][j], ordered[j][i], strict=True)]
                gap_mean, gap_se = _mean_and_error(gap)
                asymmetry = max(asymmetry, abs(gap_mean))
                scale = math.fsum(
                    abs(a) + abs(c)
                    for a, c in zip(ordered[i][j], ordered[j][i], strict=True)
                ) / len(gap)
                floor = max(1000.0 * _EPS, 10.0 * tolerance) * scale
                if abs(gap_mean) <= floor:
                    continue
                if math.isnan(gap_se):
                    asymmetry_z = math.nan
                elif gap_se > 0.0:
                    asymmetry_z = max(asymmetry_z, abs(gap_mean) / gap_se)
                elif gap_mean != 0.0:
                    asymmetry_z = math.inf
        trace.append(trace_row)
        error.append(error_row)
    trace_matrix = tuple(tuple(row) for row in trace)
    return FisherTraceEstimate(
        trace_matrix=trace_matrix,
        standard_error=tuple(tuple(row) for row in error),
        variance_term=tuple(tuple(0.5 * v for v in row) for row in trace_matrix),
        probes=probes,
        asymmetry=asymmetry,
        asymmetry_z=asymmetry_z,
        solves=state["solves"],
        solver_iterations=state["iterations"],
        unconverged_solves=state["bad"],
        covariance_counts=cov.counts,
        derivative_counts=tuple(d.counts for d in derivs),
        preconditioner_applications=state["pre"],
    )


@_equation("EQ-MEAS-DES-002")
@_equation("EQ-MEAS-DES-140")
@_source("REF-HUTCHINSON-1989", where=None, relation="background")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.matrix_free_gaussian_fisher_information",
    operation="measurement.design.gaussian_fisher_information",
)
def matrix_free_gaussian_fisher_information(
    mean_derivatives: Sequence[Sequence[float]],
    covariance: LinearOperator,
    covariance_derivatives: Sequence[LinearOperator],
    *,
    probes: int = 30,
    seed: int | RandomStream | None = 0,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    preconditioner: LinearOperator | None = None,
) -> MatrixFreeGaussianFisher:
    """Return the Gaussian Fisher information from operators of ``R``.

    The mean term ``mu_i' R^-1 mu_j`` is computed from ``p`` CG solves
    (symmetrized by averaging the two orderings) and the variance term from
    :func:`gaussian_fisher_trace_term`; the result has the type of the dense
    :func:`uncertis.measurement.design.gaussian_fisher_information`.

    Args:
        mean_derivatives: One derivative vector ``mu_i`` per parameter.
        covariance: SPD operator ``R``.
        covariance_derivatives: One symmetric operator ``R_i`` per parameter.
        probes: Number of Rademacher probes for the trace term.
        seed: Seed or stream of the probes.
        tolerance: Relative CG tolerance.
        max_iterations: CG iteration cap per solve.
        preconditioner: Optional ``P ~ R^-1``.

    Returns:
        :class:`MatrixFreeGaussianFisher`.

    Raises:
        ValueError: If shapes disagree or a solve fails to converge.

    Equation:
        [EQ-MEAS-DES-002], [EQ-MEAS-DES-140].

    References:
        [REF-PUKELSHEIM-2006], [REF-HUTCHINSON-1989].

    """
    p = len(covariance_derivatives)
    if len(mean_derivatives) != p:
        raise ValueError("mean_derivatives need one vector per parameter")
    cov = require_operator(covariance, name="covariance")
    size = cov.shape[0]
    mus = [tuple(float(x) for x in mu) for mu in mean_derivatives]
    if any(len(mu) != size for mu in mus):
        raise ValueError("each mean derivative must have the length of R")
    trace = gaussian_fisher_trace_term(
        covariance,
        covariance_derivatives,
        probes=probes,
        seed=seed,
        tolerance=tolerance,
        max_iterations=max_iterations,
        preconditioner=preconditioner,
    )
    solved = []
    for mu in mus:
        result = conjugate_gradient(
            cov,
            mu,
            tolerance=tolerance,
            max_iterations=max_iterations,
            preconditioner=preconditioner,
        )
        if not result.converged:
            raise ValueError(
                f"a mean solve did not converge (stop reason {result.stop_reason!r})"
            )
        solved.append(result.solution)
    mean_term = tuple(
        tuple(
            0.5
            * (
                math.fsum(a * c for a, c in zip(mus[i], solved[j], strict=True))
                + math.fsum(a * c for a, c in zip(mus[j], solved[i], strict=True))
            )
            for j in range(p)
        )
        for i in range(p)
    )
    total = tuple(
        tuple(mean_term[i][j] + trace.variance_term[i][j] for j in range(p))
        for i in range(p)
    )
    information = GaussianFisherInformation(mean_term, trace.variance_term, total)
    return MatrixFreeGaussianFisher(
        information=information,
        trace=trace,
        mean_solves=p,
        total_solves=trace.solves + p,
    )
