"""Laplace posterior: covariance actions, low-rank layer and importance estimates.

Setting: ``y = G(m) + eps``, ``eps ~ N(0, Gamma_e)``, prior ``m ~ N(m0, Gamma0)``
with ``Gamma0 = P P'`` (``P`` is ``n x r``), Gauss-Newton Hessian
``H = Gamma0^-1 + J' Gamma_e^-1 J`` at a point with Jacobian ``J``
[EQ-INV-GOAL-001]. The Laplace posterior ``N(m*, H^-1)`` is exact for a linear
``G`` and an approximation otherwise. This module is a thin layer over
existing code and adds only what is listed here.

* :func:`posterior_covariance_action` applies ``H^-1 v`` by conjugate gradients
  on :class:`~uncertis.inverse.GaussNewtonOperator`, optionally preconditioned
  by the prior covariance, after a symmetry probe of ``H``. Success is declared
  only on the residual recomputed from the returned iterate, with an error
  bound ``||r|| / lambda_min`` when a guaranteed lower eigenvalue bound is known
  [EQ-INV-LAPPOST-001]. (``goal_posterior_covariance(method="cg").solution`` is
  the same solve for one vector, without the status, the preconditioner and the
  bound.)
* :func:`low_rank_laplace_posterior` builds on
  :func:`~uncertis.inverse.low_rank_posterior` (randomized and Lanczos eigenpairs
  of the prior-preconditioned misfit Hessian ``K'K``, ``K = Gamma_e^-1/2 J P``;
  covariance ``P (I - V D V') P'``; samples) [EQ-INV-LG-007], [EQ-INV-LG-008],
  and adds a dense exact route, the flags ``complete`` and ``spectrum_exact``, the
  truncation coefficient of [EQ-INV-LG-011] (only where its hypothesis holds),
  a public square-root action and the information gain with an exactness status
  [EQ-INV-LAPPOST-002]. The same low-rank form with a MAP search and evidence
  for a ``NonlinearBayesProblem`` is
  :func:`~uncertis.inverse.laplace_approximation` [EQ-INV-LAPX-003],
  [EQ-INV-LAPX-004].
* :func:`laplace_importance_correction` corrects the Laplace approximation of a
  nonlinear forward map by self-normalized importance sampling with the Laplace
  Gaussian as proposal [EQ-INV-LAPPOST-003]; an ESTIMATE with its effective
  sample size, a delta-method standard error, failed-evaluation count and an
  evidence estimate beside the Laplace evidence [EQ-INV-LAPX-004]. Unlike
  :func:`~uncertis.inverse.laplace_approximation` it needs no
  ``NonlinearBayesProblem``: the caller gives a Jacobian operator, a forward
  callable and the mode.

Common pitfalls:
    - ``method="lanczos"`` starts from one vector and can miss copies of a
      repeated eigenvalue (documented in ADR-0362). The rank may then drop
      (``fewer_pairs_than_requested``), but not always: for ``K'K =
      diag(5, 5, 1)`` and rank 2 the result is the pairs ``(5, 1)`` with the
      requested rank, and the covariance error in the missed direction is
      larger than any coefficient computed from the returned pairs. For that
      reason ``truncation_coefficient`` is ``nan`` off the dense route. Use
      ``"randomized"`` or ``"dense"`` when repeats are possible.
    - The importance estimate is consistent but its variance can be huge or
      infinite: for a multimodal target with the proposal at one mode, or for
      a forward map that saturates (the target tail then follows the prior,
      which is heavier than the Laplace proposal) the weight variance can be
      infinite, the delta-method standard error is then unreliable even with
      a healthy effective sample size, and the ESS fraction shrinks as the
      sample grows. A missed mode is not detected by the effective sample size.
    - A truncated information gain is a lower bound, not an estimate with an
      error bar.

Experimental (unreleased; ADR-0444).

References:
    [EQ-INV-LAPPOST-001], [EQ-INV-LAPPOST-002], [EQ-INV-LAPPOST-003],
    [EQ-INV-LG-007], [EQ-INV-LG-008], [EQ-INV-LG-009], [EQ-INV-LG-011],
    [EQ-INV-LAPX-003], [EQ-INV-LAPX-004], [REF-SPANTINI-ETAL-2015],
    [REF-HESTENES-STIEFEL-1952].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core._checks import positive_int as _positive_int
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import hypot_norm as _norm
from uncertis.core.random_streams import RandomStream, check_seed, resolve_stream
from uncertis.inverse._shared import normals as _normals
from uncertis.inverse.gaussian.goal_oriented import (
    LABEL_LINEAR,
    LABEL_LINEARIZED,
    GaussNewtonOperator,
)
from uncertis.inverse.gaussian.linear import (
    LowRankGaussianPosterior,
    _require_noise,
    _whitened_operator,
    low_rank_posterior,
)
from uncertis.numerics.linalg import (
    CallbackOperator,
    LinearOperator,
    OperatorCounts,
    Vector,
    as_vector,
    check_operator_symmetry,
    conjugate_gradient,
    require_operator,
    symmetric_eigen,
)

LowRankMethod = Literal["randomized", "lanczos", "dense"]
Preconditioner = Literal["auto", "prior", "none"]

LABEL_IMPORTANCE = "importance_sampling_estimate"

_TWO_PI_LOG = math.log(2.0 * math.pi)
_PSD_ROUNDOFF = 1e-10
_DENSE_LIMIT = 100


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive_real(value: object, name: str) -> float:
    """Return ``value`` as a positive finite float or raise.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return number


# ---------------------------------------------------------------------------
# Covariance action by conjugate gradients
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PosteriorCovarianceAction:
    """Result of ``H^-1 v`` by conjugate gradients on the Gauss-Newton operator.

    Attributes:
        solution: The iterate ``x`` with ``H x ~ v``.
        status: ``"converged"`` only when the RECOMPUTED residual
            ``||v - H x||`` met ``tolerance ||v||``; otherwise ``"stagnation"``,
            ``"breakdown"``, ``"max_iterations"`` or ``"nonfinite"``.
        converged: ``status == "converged"``.
        stop_reason: Reason reported by the Krylov solver (``"zero_rhs"`` for a
            zero vector).
        iterations: Conjugate gradient iterations.
        residual_norm: ``||v - H x||`` recomputed from ``solution``.
        relative_residual: ``residual_norm / ||v||`` (``0`` for ``v = 0``).
        error_bound: ``residual_norm / lambda_min_lower`` bounding
            ``||x - H^-1 v||`` in exact arithmetic of the residual evaluation,
            or ``None`` when no guaranteed lower eigenvalue bound is known.
        preconditioned: Whether the prior covariance was used as
            preconditioner.
        label: ``"exact_linear_gaussian"`` or
            ``"gauss_newton_laplace_approximation"`` (what ``H^-1`` means).
        hessian_applications: Applications of ``H`` by this call, including the
            residual recomputation.
        jacobian_counts: Products with ``J`` and ``J'`` by this call.

    References:
        [EQ-INV-LAPPOST-001].

    """

    solution: Vector
    status: str
    converged: bool
    stop_reason: str
    iterations: int
    residual_norm: float
    relative_residual: float
    error_bound: float | None
    preconditioned: bool
    label: str
    hessian_applications: int
    jacobian_counts: OperatorCounts


@_equation("EQ-INV-GOAL-001")
@_equation("EQ-INV-LAPPOST-001")
@_source(
    "REF-HESTENES-STIEFEL-1952",
    where="Section 3, Eq. (3:2a)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.posterior_covariance_action",
    operation="inverse.gaussian.posterior_covariance_apply",
)
def posterior_covariance_action(
    hessian: GaussNewtonOperator,
    vector: Sequence[float],
    *,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    preconditioner: Preconditioner = "auto",
) -> PosteriorCovarianceAction:
    """Return ``H^-1 v`` by conjugate gradients on the Gauss-Newton operator.

    ``H`` is applied from products with ``J`` and ``J'`` and solves with the
    two covariances; no ``n x n`` array is formed. With the prior covariance
    ``Gamma0`` as preconditioner the preconditioned operator is
    ``I + Gamma0 J' Gamma_e^-1 J``, the identity plus an operator of rank at
    most ``m``, so conjugate gradients terminates in at most ``m + 1``
    iterations in exact arithmetic [EQ-INV-LAPPOST-001]. The default
    ``"auto"`` uses the prior covariance when ``hessian`` was built from one
    and no preconditioner when it was built from a precision.

    Args:
        hessian: The operator ``H`` (``forward_model`` decides the label).
        vector: ``v`` of length ``n``.
        tolerance: Relative residual ``||v - H x|| <= tolerance ||v||``,
            checked on the recomputed residual.
        max_iterations: Iteration cap (default ``2 n``).
        preconditioner: ``"auto"``, ``"prior"`` or ``"none"``.

    Returns:
        :class:`PosteriorCovarianceAction`.

    Raises:
        TypeError: If ``hessian`` is not a :class:`GaussNewtonOperator`.
        ValueError: If the length is wrong, ``tolerance`` is not positive or
            ``preconditioner`` is unknown or ``"prior"`` without a prior
            covariance.

    References:
        [EQ-INV-GOAL-001], [REF-HESTENES-STIEFEL-1952, Section 3, Eq. (3:2a)].

    """
    if not isinstance(hessian, GaussNewtonOperator):
        raise TypeError("hessian must be a GaussNewtonOperator")
    v = as_vector(vector, name="vector")
    n = hessian.shape[0]
    if len(v) != n:
        raise ValueError(f"vector has length {len(v)}, expected {n}")
    tol = _positive_real(tolerance, "tolerance")
    if preconditioner not in ("auto", "prior", "none"):
        raise ValueError("preconditioner must be 'auto', 'prior' or 'none'")
    has_prior_covariance = hessian.prior is not None and hasattr(hessian.prior, "apply")
    if preconditioner == "prior" and not has_prior_covariance:
        raise ValueError("preconditioner 'prior' needs a prior covariance")
    use_prior = preconditioner == "prior" or (
        preconditioner == "auto" and has_prior_covariance
    )
    before_apps = hessian.applications
    before_counts = hessian.jacobian_counts
    norm_v = _norm(v)
    if norm_v == 0.0:
        return PosteriorCovarianceAction(
            solution=(0.0,) * n,
            status="converged",
            converged=True,
            stop_reason="zero_rhs",
            iterations=0,
            residual_norm=0.0,
            relative_residual=0.0,
            error_bound=0.0,
            preconditioned=False,
            label=hessian.label,
            hessian_applications=0,
            jacobian_counts=OperatorCounts(0, 0),
        )
    precond: LinearOperator | None = None
    if use_prior:
        prior = hessian.prior
        if hasattr(prior, "covariance_operator"):
            precond = prior.covariance_operator()
        else:
            precond = CallbackOperator(
                (n, n),
                prior.apply,  # type: ignore[attr-defined]
                prior.apply,  # type: ignore[attr-defined]
                name="prior covariance",
            )
    check_operator_symmetry(hessian)
    krylov = conjugate_gradient(
        hessian,
        v,
        tolerance=tol,
        max_iterations=max_iterations,
        verify_residual=True,
        preconditioner=precond,
    )
    x = tuple(krylov.solution)
    finite = all(math.isfinite(value) for value in x)
    if finite:
        applied = hessian.matvec(x)
        residual = tuple(a - b for a, b in zip(v, applied, strict=True))
        residual_norm = _norm(residual)
    else:
        residual_norm = math.nan
    relative = residual_norm / norm_v if finite else math.nan
    if not finite or not math.isfinite(relative):
        status = "nonfinite"
    elif relative <= tol:
        status = "converged"
    elif krylov.stop_reason in ("breakdown", "preconditioner_breakdown"):
        status = "breakdown"
    elif krylov.stop_reason == "max_iterations":
        status = "max_iterations"
    else:
        # The solver believed it had converged (or stagnated) but the
        # recomputed residual does not meet the tolerance: not success.
        status = "stagnation"
    lower = hessian.smallest_eigenvalue_lower_bound()
    bound = (
        residual_norm / lower
        if lower is not None and lower > 0.0 and math.isfinite(residual_norm)
        else None
    )
    after = hessian.jacobian_counts
    return PosteriorCovarianceAction(
        solution=x,
        status=status,
        converged=status == "converged",
        stop_reason=krylov.stop_reason,
        iterations=krylov.iterations,
        residual_norm=residual_norm,
        relative_residual=relative,
        error_bound=bound,
        preconditioned=use_prior,
        label=hessian.label,
        hessian_applications=hessian.applications - before_apps,
        jacobian_counts=OperatorCounts(
            after.forward - before_counts.forward,
            after.transpose - before_counts.transpose,
        ),
    )


# ---------------------------------------------------------------------------
# Information gain
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpectralInformationGain:
    """The information gain ``1/2 sum log(1 + lambda_i)`` with its status.

    Attributes:
        value: The sum over the retained eigenvalues, in nats.
        kind: ``"exact"`` for a complete exact spectrum (every nonzero
            eigenvalue of ``K'K`` retained, from the dense route);
            ``"lower_bound"`` otherwise: the retained values are exact leading
            eigenvalues (truncation drops positive terms) or Ritz or
            randomized values that do not exceed the true ones in exact
            arithmetic (Cauchy interlacing, classical, not read); rounding is
            not bounded.
        rank: Number of eigenvalues used.
        terms: The terms ``1/2 log(1 + lambda_i)``.

    References:
        [EQ-INV-LAPPOST-002].

    """

    value: float
    kind: str
    rank: int
    terms: Vector


# ---------------------------------------------------------------------------
# Low-rank Laplace posterior (a layer on inverse.linear_gaussian)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LowRankLaplacePosterior:
    """Low-rank prior-whitened Laplace posterior ``N(mean, P (I - V D V') P')``.

    The eigenpairs, the covariance action and the samples are those of
    :class:`~uncertis.inverse.LowRankGaussianPosterior` (held in ``gaussian``;
    [EQ-INV-LG-007], [EQ-INV-LG-008]) and are delegated to it. This class adds
    the exactness bookkeeping, a public square-root action and the information
    gain with a status.

    Attributes:
        gaussian: The underlying low-rank posterior (zero data residual, so its
            mean is ``mean``).
        requested_rank: The rank asked for.
        spectrum_exact: Whether the eigenpairs are those of the dense
            decomposition (exact up to its rounding).
        complete: ``rank == min(m, r)``: ``K'K`` has at most ``min(m, r)``
            nonzero eigenvalues, so with exact leading pairs the approximation
            is the exact Laplace covariance.
        truncation_coefficient: For the dense route, ``0`` when ``complete``
            and ``lambda_k/(1 + lambda_k)`` otherwise: the coefficient of the
            Loewner bound ``0 <= Gamma_approx - Gamma <= coefficient P P'`` for
            exact leading pairs [EQ-INV-LG-011]. ``nan`` for the randomized and
            Lanczos routes, whose pairs are not certified to be the leading
            ones (Lanczos can return exact pairs that miss a repeated
            eigenvalue and then exceed this value).
        label: ``"exact_linear_gaussian"`` or
            ``"gauss_newton_laplace_approximation"``.
        data_dimension: ``m``.

    References:
        [EQ-INV-LG-007], [EQ-INV-LG-008], [EQ-INV-LG-011], [EQ-INV-LAPX-003].

    """

    gaussian: LowRankGaussianPosterior
    requested_rank: int
    spectrum_exact: bool
    complete: bool
    truncation_coefficient: float
    label: str
    data_dimension: int

    @property
    @_equation("EQ-INV-LG-007")
    def eigenvalues(self) -> Vector:
        """Return the retained eigenvalues ``lambda_i`` of ``K'K``, descending.

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.gaussian.eigenvalues

    @property
    @_equation("EQ-INV-LG-007")
    def eigenvectors(self) -> tuple[Vector, ...]:
        """Return the unit eigenvectors (rows of length ``r``).

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return tuple(tuple(v) for v in self.gaussian.eigenvectors)

    @property
    @_equation("EQ-INV-LG-007")
    def residual_norms(self) -> Vector:
        """Return the eigenpair residual norms of the eigensolver.

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.gaussian.residual_norms

    @property
    @_equation("EQ-INV-LG-007")
    def rank(self) -> int:
        """Return the number of retained pairs.

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.gaussian.rank

    @property
    @_equation("EQ-INV-LG-007")
    def method(self) -> str:
        """Return the eigensolver (``"dense"``, ``"randomized"``, ``"lanczos"``).

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.gaussian.method

    @property
    @_equation("EQ-INV-LG-007")
    def mean(self) -> Vector:
        """Return the centre of the Gaussian (parameter space).

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.gaussian.mean

    @property
    @_equation("EQ-INV-LG-007")
    def prior_factor(self) -> LinearOperator:
        """Return ``P`` (``n x r`` operator).

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.gaussian.prior_factor

    @property
    @_equation("EQ-INV-LG-007")
    def fewer_pairs_than_requested(self) -> bool:
        """Return whether the eigensolver stopped before ``requested_rank`` pairs.

        For Lanczos this signals an invariant subspace. It is not the only
        symptom of a missed repeated eigenvalue: the missing copy can also be
        replaced by a smaller eigenvalue with the rank unchanged.

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.rank < self.requested_rank

    @property
    @_equation("EQ-INV-LG-007")
    def parameter_dimension(self) -> int:
        """Return ``n``, the number of parameters.

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.prior_factor.shape[0]

    @property
    @_equation("EQ-INV-LG-007")
    def whitened_dimension(self) -> int:
        """Return ``r``, the number of columns of the prior factor.

        References:
            [EQ-INV-LG-007]. No further equation is evaluated.

        """
        return self.prior_factor.shape[1]

    @_equation("EQ-INV-LG-007")
    def covariance_action(self, vector: Sequence[float]) -> Vector:
        """Return ``P (I - V D V') P' v`` (delegates to the Gaussian posterior).

        Args:
            vector: ``v`` of length ``n``.

        Returns:
            The product, of length ``n``.

        Raises:
            ValueError: If the length is wrong.

        References:
            [EQ-INV-LG-007].

        """
        return self.gaussian.covariance_action(vector)

    @_equation("EQ-INV-LG-008")
    def sample(
        self, count: int, seed: int | RandomStream | None = 0
    ) -> tuple[Vector, ...]:
        """Draw samples ``mean + P S^1/2 xi`` (delegates to the Gaussian posterior).

        Args:
            count: Positive number of samples.
            seed: Integer seed or stream.

        Returns:
            ``count`` vectors of length ``n``.

        References:
            [EQ-INV-LG-008].

        """
        return self.gaussian.sample(count, seed)

    @_equation("EQ-INV-LAPX-003")
    def whitened_precision_action(self, vector: Sequence[float]) -> Vector:
        """Return ``(I + V Lambda V') z``, the inverse of the whitened covariance.

        ``(I - V D V')^-1 = I + V Lambda V'`` because ``1/(1 - d) = 1 + lambda``
        for ``d = lambda/(1 + lambda)`` (the matrix of [EQ-INV-LAPX-003]).

        Args:
            vector: ``z`` of length ``r``.

        Returns:
            The product.

        References:
            [EQ-INV-LAPX-003].

        """
        z = as_vector(vector, name="vector")
        if len(z) != self.whitened_dimension:
            raise ValueError(
                f"vector has length {len(z)}, expected {self.whitened_dimension}"
            )
        out = list(z)
        for lam, direction in zip(self.eigenvalues, self.eigenvectors, strict=True):
            coefficient = lam * _dot(direction, z)
            out = [a + coefficient * b for a, b in zip(out, direction, strict=True)]
        return tuple(out)

    @_equation("EQ-INV-LG-008")
    def square_root_action(self, vector: Sequence[float]) -> Vector:
        """Return ``P S^1/2 xi`` with ``S = I - V D V'`` (the factor inside ``sample``).

        ``S^1/2 = I + V diag(1/sqrt(1 + lambda) - 1) V'``, whose square is
        ``S`` (the form of [EQ-INV-LG-008]); ``R = P S^1/2`` satisfies
        ``R R' = P (I - V D V') P'``.

        Args:
            vector: ``xi`` of length ``r``.

        Returns:
            The product, of length ``n``.

        Raises:
            ValueError: If the length is wrong.

        References:
            [EQ-INV-LG-008].

        """
        xi = as_vector(vector, name="vector")
        if len(xi) != self.whitened_dimension:
            raise ValueError(
                f"vector has length {len(xi)}, expected {self.whitened_dimension}"
            )
        return tuple(self.prior_factor.matvec(self._whitened_root(xi)))

    @_equation("EQ-INV-LG-008")
    def _whitened_root(self, xi: Sequence[float]) -> Vector:
        """Return ``S^1/2 xi`` in whitened coordinates.

        References:
            [EQ-INV-LG-008].

        """
        z = list(xi)
        for lam, direction in zip(self.eigenvalues, self.eigenvectors, strict=True):
            coefficient = (1.0 / math.sqrt(1.0 + lam) - 1.0) * _dot(direction, xi)
            z = [a + coefficient * b for a, b in zip(z, direction, strict=True)]
        return tuple(z)

    @_equation("EQ-INV-LAPPOST-002")
    @_equation("EQ-INV-LG-009")
    def information_gain(self) -> SpectralInformationGain:
        """Return ``1/2 sum log(1 + lambda_i)`` with its exactness status.

        Returns:
            :class:`SpectralInformationGain`; ``kind == "exact"`` only for the
            dense route with a complete spectrum.

        References:
            [EQ-INV-LAPPOST-002], [EQ-INV-LG-009].

        """
        terms = tuple(0.5 * math.log1p(value) for value in self.eigenvalues)
        kind = "exact" if (self.spectrum_exact and self.complete) else "lower_bound"
        return SpectralInformationGain(math.fsum(terms), kind, self.rank, terms)


@_equation("EQ-INV-LG-007")
def _prior_factor_operator(prior_factor: object) -> LinearOperator:
    """Return the factor operator of an operator or a covariance object.

    References:
        [EQ-INV-LG-007].

    """
    if hasattr(prior_factor, "factor_operator"):
        return require_operator(prior_factor.factor_operator(), name="prior_factor")
    return require_operator(prior_factor, name="prior_factor")


@_equation("EQ-INV-LAPX-003")
@_equation("EQ-INV-LG-007")
@_equation("EQ-INV-LG-011")
@_source(
    "REF-HALKO-MARTINSSON-TROPP-2011",
    where="arXiv:0909.4061, Algorithm 5.1",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source(
    "REF-SPANTINI-ETAL-2015",
    where="arXiv:1407.3463, Section 2, Theorem 2.3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.low_rank_laplace_posterior",
    operation="inverse.laplace.low_rank_posterior",
)
def low_rank_laplace_posterior(
    jacobian: LinearOperator,
    *,
    noise: object,
    prior_factor: object,
    rank: int,
    method: LowRankMethod = "randomized",
    oversampling: int = 10,
    power_iterations: int = 2,
    seed: int | RandomStream | None = 0,
    mean: Sequence[float] | None = None,
    forward_model: Literal["linear", "linearized"] = "linearized",
) -> LowRankLaplacePosterior:
    """Return the low-rank prior-whitened Laplace posterior at a linearization.

    ``"randomized"`` and ``"lanczos"`` call
    :func:`~uncertis.inverse.low_rank_posterior` with the Jacobian as the
    linear operator and a zero data residual (data ``J mean``), so the Laplace
    posterior at the point is exactly the linear-Gaussian posterior of the
    linearized model. ``"dense"`` forms the ``r x r`` matrix ``K'K`` by ``r``
    applications and diagonalizes it by the pure-Python Jacobi method (about
    1 s at ``r = 50`` and 10 s at ``r = 100`` in the reference environment;
    ``r <= 100`` is enforced); it is the only route whose spectrum is exact
    and it returns the pairs in the same
    :class:`~uncertis.inverse.LowRankGaussianPosterior` container.

    Args:
        jacobian: ``J`` (``m x n``) at the linearization point.
        noise: Covariance of the data noise with ``whiten`` and
            ``whiten_transpose`` (a library covariance).
        prior_factor: ``P`` (``n x r`` operator) or a covariance object with
            ``factor_operator``.
        rank: Number of pairs to keep, at most ``min(m, r)``.
        method: ``"randomized"`` (default), ``"lanczos"`` or ``"dense"``.
        oversampling: Extra sample columns or Lanczos steps.
        power_iterations: Power passes (randomized only).
        seed: Seed or stream of the eigensolver.
        mean: Centre of the Gaussian (parameter space; default zeros).
        forward_model: ``"linear"`` or ``"linearized"``; decides the label.

    Returns:
        :class:`LowRankLaplacePosterior`; the rank can be lower than requested
        if Lanczos found an invariant subspace earlier.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If dimensions disagree, ``rank`` is invalid, the method is
            unknown, the dense route is too large or ``K'K`` has a negative
            eigenvalue beyond roundoff.

    References:
        [EQ-INV-LG-007], [EQ-INV-LG-011], [EQ-INV-LAPX-003],
        [REF-SPANTINI-ETAL-2015, arXiv:1407.3463, Section 2, Theorem 2.3],
        [REF-HALKO-MARTINSSON-TROPP-2011].

    """
    integer_at_least(power_iterations, "power_iterations", 0)
    check_seed(seed)
    if method not in ("randomized", "lanczos", "dense"):
        raise ValueError("method must be 'randomized', 'lanczos' or 'dense'")
    if forward_model not in ("linear", "linearized"):
        raise ValueError("forward_model must be 'linear' or 'linearized'")
    jac = require_operator(jacobian, name="jacobian")
    factor = _prior_factor_operator(prior_factor)
    m, n = jac.shape
    checked_noise = _require_noise(noise, m)
    if factor.shape[0] != n:
        raise ValueError(
            f"prior factor has {factor.shape[0]} rows, jacobian has {n} columns"
        )
    r = factor.shape[1]
    k_count = _positive_int(rank, "rank")
    full = min(m, r)
    if k_count > full:
        raise ValueError(
            "rank must not exceed min(data dimension, prior factor columns)"
        )
    if isinstance(oversampling, bool) or not isinstance(oversampling, int):
        raise TypeError("oversampling must be an integer")
    if oversampling < 0:
        raise ValueError("oversampling must be non-negative")
    centre: Vector = (0.0,) * n
    if mean is not None:
        centre = as_vector(mean, name="mean")
        if len(centre) != n:
            raise ValueError(f"mean has length {len(centre)}, expected {n}")
    if method == "dense":
        if r > _DENSE_LIMIT:
            raise ValueError(f"dense route needs r <= {_DENSE_LIMIT}, got {r}")
        k = _whitened_operator(jac, checked_noise, factor)
        columns = []
        for j in range(r):
            unit = tuple(1.0 if i == j else 0.0 for i in range(r))
            columns.append(k.rmatvec(k.matvec(unit)))
        gram = tuple(
            tuple(0.5 * (columns[j][i] + columns[i][j]) for j in range(r))
            for i in range(r)
        )
        values, basis = symmetric_eigen(gram)
        order = sorted(range(r), key=lambda i: -values[i])[:k_count]
        eigenvalues = [values[i] for i in order]
        scale = max(max(eigenvalues), 1.0)
        if min(eigenvalues) < -_PSD_ROUNDOFF * scale:
            raise ValueError(
                "negative eigenvalue of the PSD misfit Hessian beyond roundoff"
            )
        eigenvalues = [max(value, 0.0) for value in eigenvalues]
        vectors = tuple(tuple(basis[row][i] for row in range(r)) for i in order)
        residuals = tuple(
            _norm(
                tuple(
                    a - lam * b
                    for a, b in zip(k.rmatvec(k.matvec(vec)), vec, strict=True)
                )
            )
            for lam, vec in zip(eigenvalues, vectors, strict=True)
        )
        gaussian = LowRankGaussianPosterior(
            mean=centre,
            whitened_mean=(0.0,) * r,
            eigenvalues=tuple(eigenvalues),
            eigenvectors=vectors,
            rank=len(eigenvalues),
            method="dense",
            residual_norms=residuals,
            information_gain=0.5 * math.fsum(math.log1p(v) for v in eigenvalues),
            effective_dimension=math.fsum(v / (1.0 + v) for v in eigenvalues),
            smallest_retained_eigenvalue=eigenvalues[-1],
            counts=OperatorCounts(r + len(eigenvalues), r + len(eigenvalues)),
            prior_mean=centre,
            prior_factor=factor,
        )
    else:
        gaussian = low_rank_posterior(
            jac,
            tuple(jac.matvec(centre)),
            noise=checked_noise,
            prior_factor=factor,
            prior_mean=centre,
            rank=k_count,
            oversampling=oversampling,
            power_iterations=power_iterations,
            seed=seed,
            method=method,
        )
    complete = gaussian.rank == full
    last = gaussian.eigenvalues[-1]
    if method != "dense":
        coefficient = math.nan
    else:
        coefficient = 0.0 if complete else last / (1.0 + last)
    return LowRankLaplacePosterior(
        gaussian=gaussian,
        requested_rank=k_count,
        spectrum_exact=method == "dense",
        complete=complete,
        truncation_coefficient=coefficient,
        label=LABEL_LINEAR if forward_model == "linear" else LABEL_LINEARIZED,
        data_dimension=m,
    )


# ---------------------------------------------------------------------------
# Importance-sampling correction of the Laplace approximation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImportanceCorrection:
    """Self-normalized importance estimate under the Laplace Gaussian proposal.

    Everything here is an ESTIMATE from ``samples`` random draws; the label
    says so.

    Attributes:
        estimates: ``sum w_i f_i / sum w_i`` for each functional.
        standard_errors: Delta-method standard errors
            ``sqrt(sum w_i^2 (f_i - estimate)^2) / sum w_i``; they assume a
            finite weight variance (see the pitfalls of the module).
        laplace_estimates: ``mean f(m_i)`` over the unweighted proposal draws:
            the Monte Carlo value of the Laplace approximation itself.
        effective_sample_size: ``(sum w)^2 / sum w^2``.
        ess_fraction: ``effective_sample_size / samples``.
        max_weight_fraction: ``max w / sum w``.
        samples: Number of draws.
        failed: Draws whose forward evaluation raised or was not finite
            (weight zero).
        log_evidence: ``log mean(w)``, an estimate of
            ``log int exp(-Phi(z)) dz`` for the whitened potential ``Phi``.
        log_evidence_laplace: ``-Phi(z*) + r/2 log 2 pi - 1/2 sum log(1 +
            lambda_i)`` over the retained eigenvalues (an upper bias for a
            truncated spectrum).
        label: ``"importance_sampling_estimate"``.
        warning: A text when ``ess_fraction`` is below the threshold, else
            ``None``; not a certificate either way.
        evaluations: Forward evaluations (the draws plus the one at the mode).

    References:
        [EQ-INV-LAPPOST-003].

    """

    estimates: Vector
    standard_errors: Vector
    laplace_estimates: Vector
    effective_sample_size: float
    ess_fraction: float
    max_weight_fraction: float
    samples: int
    failed: int
    log_evidence: float
    log_evidence_laplace: float
    label: str
    warning: str | None
    evaluations: int


@_equation("EQ-INV-LAPPOST-003")
@_scientific_method(
    "uncertis.laplace_importance_correction",
    operation="inverse.laplace.posterior_expectation",
)
def laplace_importance_correction(
    forward: Callable[[Vector], Sequence[float]],
    data: Sequence[float],
    *,
    noise: object,
    prior_mean: Sequence[float],
    laplace: LowRankLaplacePosterior,
    whitened_mode: Sequence[float],
    functionals: Sequence[Callable[[Vector], float]],
    samples: int = 2000,
    seed: int | RandomStream | None = 0,
    ess_threshold: float = 0.1,
) -> ImportanceCorrection:
    """Return importance-sampling estimates of posterior expectations.

    In whitened coordinates ``m = m0 + P z`` the target is
    ``pi(z) ~ exp(-Phi(z))``, ``Phi(z) = 1/2 ||W (G(m) - y)||^2 + 1/2 ||z||^2``
    with ``W'W = Gamma_e^-1``; the proposal is the Laplace Gaussian
    ``q = N(z*, S)``, ``S = I - V D V'`` at the mode ``z*``, whose precision
    ``I + V Lambda V'`` is applied exactly [EQ-INV-LAPPOST-003]. With weights
    ``w_i = exp(-Phi(z_i)) / q(z_i)`` the estimator ``sum w f / sum w`` is
    consistent for ``E_pi[f]``, and ``mean w`` is an unbiased estimate of
    ``int exp(-Phi)``. The retained rank may be anything: ``S`` is positive
    definite either way, so the proposal is always a valid Gaussian; a small
    rank only lowers the efficiency.

    The caller supplies ``laplace`` built from the Jacobian at the mode
    (:func:`low_rank_laplace_posterior`) and the mode itself; this function
    does not search for it. The estimate is meaningful only when the proposal
    covers the target (check ``effective_sample_size``); a multimodal target
    with the proposal at one mode can give a confident wrong answer, and when
    the weight variance is infinite (for example a saturating forward map, whose
    target tail follows the prior, heavier than the Laplace proposal) the
    delta-method standard error can mislead even with a healthy effective
    sample size. For a linear ``G`` with the exact mode and every nonzero
    eigenvalue retained the proposal is the target and the weights are equal.

    Args:
        forward: ``G``: parameter vector to data vector.
        data: ``y``.
        noise: Covariance with ``whiten`` and ``dimension`` (a library
            covariance).
        prior_mean: ``m0``.
        laplace: Low-rank Laplace posterior at the mode.
        whitened_mode: ``z*``, the mode in whitened coordinates.
        functionals: Callables ``f(m)`` returning a real number.
        samples: Number of draws (at least 2).
        seed: Integer seed or stream.
        ess_threshold: Fraction of ``samples`` below which ``warning`` is set.

    Returns:
        :class:`ImportanceCorrection`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If dimensions disagree, no functional is given, or every
            weight vanished.

    References:
        [EQ-INV-LAPPOST-003].

    """
    if not isinstance(laplace, LowRankLaplacePosterior):
        raise TypeError("laplace must be a LowRankLaplacePosterior")
    if not callable(forward):
        raise TypeError("forward must be callable")
    y = as_vector(data, name="data")
    m0 = as_vector(prior_mean, name="prior_mean")
    z_mode = as_vector(whitened_mode, name="whitened_mode")
    n, r = laplace.parameter_dimension, laplace.whitened_dimension
    if len(m0) != n:
        raise ValueError(f"prior_mean has length {len(m0)}, expected {n}")
    if len(z_mode) != r:
        raise ValueError(f"whitened_mode has length {len(z_mode)}, expected {r}")
    if len(y) != laplace.data_dimension:
        raise ValueError(f"data has length {len(y)}, expected {laplace.data_dimension}")
    if not hasattr(noise, "whiten"):
        raise TypeError("noise must provide whiten")
    funcs = tuple(functionals)
    if not funcs or not all(callable(f) for f in funcs):
        raise ValueError("functionals must be a non-empty sequence of callables")
    count = _positive_int(samples, "samples")
    if count < 2:
        raise ValueError("samples must be at least 2")
    threshold = _positive_real(ess_threshold, "ess_threshold")
    generator = resolve_stream(seed).child("laplace_importance").generator()

    def potential(z: Vector) -> float:
        """Return ``Phi(z)`` or raise ``ValueError`` for a failed evaluation.

        References:
            [EQ-INV-LAPPOST-003].

        """
        point = tuple(
            a + b for a, b in zip(m0, laplace.prior_factor.matvec(z), strict=True)
        )
        predicted = as_vector(forward(point), name="forward result")
        gap = tuple(p - d for p, d in zip(predicted, y, strict=True))
        whitened = noise.whiten(gap)
        value = 0.5 * _dot(whitened, whitened) + 0.5 * _dot(z, z)
        if not math.isfinite(value):
            raise ValueError("nonfinite potential")
        return value

    phi_mode = potential(z_mode)
    log_gain = math.fsum(math.log1p(value) for value in laplace.eigenvalues)
    constant = -0.5 * r * _TWO_PI_LOG + 0.5 * log_gain
    log_weights: list[float] = []
    values: list[list[float]] = [[] for _ in funcs]
    failed = 0
    evaluations = 1
    for _ in range(count):
        xi = _normals(generator, r)
        shift = laplace._whitened_root(xi)
        z = tuple(a + b for a, b in zip(z_mode, shift, strict=True))
        point = tuple(
            a + b for a, b in zip(m0, laplace.prior_factor.matvec(z), strict=True)
        )
        evaluations += 1
        try:
            phi = potential(z)
            f_values = [float(f(point)) for f in funcs]
        except (ValueError, ArithmeticError):
            failed += 1
            continue
        if not all(math.isfinite(v) for v in f_values):
            failed += 1
            continue
        precision_shift = laplace.whitened_precision_action(shift)
        log_q = -0.5 * _dot(shift, precision_shift) + constant
        log_weights.append(-phi - log_q)
        for index, value in enumerate(f_values):
            values[index].append(value)
    if not log_weights:
        raise ValueError("every importance weight vanished")
    peak = max(log_weights)
    weights = [math.exp(lw - peak) for lw in log_weights]
    total = math.fsum(weights)
    squares = math.fsum(w * w for w in weights)
    ess = total * total / squares
    estimates = []
    errors = []
    for series in values:
        mean = math.fsum(w * f for w, f in zip(weights, series, strict=True)) / total
        estimates.append(mean)
        variance = math.fsum(
            w * w * (f - mean) ** 2 for w, f in zip(weights, series, strict=True)
        ) / (total * total)
        errors.append(math.sqrt(variance))
    laplace_estimates = tuple(math.fsum(series) / len(series) for series in values)
    log_evidence = peak + math.log(total) - math.log(count)
    log_evidence_laplace = -phi_mode + 0.5 * r * _TWO_PI_LOG - 0.5 * log_gain
    fraction = ess / count
    warning = None
    if fraction < threshold:
        warning = (
            f"effective sample size fraction {fraction:.3g} is below "
            f"{threshold:.3g}: the estimate is unreliable"
        )
    return ImportanceCorrection(
        estimates=tuple(estimates),
        standard_errors=tuple(errors),
        laplace_estimates=laplace_estimates,
        effective_sample_size=ess,
        ess_fraction=fraction,
        max_weight_fraction=max(weights) / total,
        samples=count,
        failed=failed,
        log_evidence=log_evidence,
        log_evidence_laplace=log_evidence_laplace,
        label=LABEL_IMPORTANCE,
        warning=warning,
        evaluations=evaluations,
    )


__all__ = [
    "ImportanceCorrection",
    "LowRankLaplacePosterior",
    "PosteriorCovarianceAction",
    "SpectralInformationGain",
    "laplace_importance_correction",
    "low_rank_laplace_posterior",
    "posterior_covariance_action",
]
