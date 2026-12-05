"""Laplace posterior: covariance actions, low-rank form, samples, information gain.

Setting [EQ-INV-LAPPOST-001]: ``y = G(m) + eps``, ``eps ~ N(0, Gamma_e)``,
prior ``m ~ N(m0, Gamma0)`` with ``Gamma0 = P P'`` for a prior factor ``P``
(``n x r``), and the Gauss-Newton Hessian ``H = J' Gamma_e^-1 J + Gamma0^-1``
at a point ``m*`` with Jacobian ``J = G'(m*)``. The Laplace posterior is
``N(m*, H^-1)``; it is the posterior itself for a linear ``G`` and an
approximation otherwise. This module adds four things on top of
:class:`~probstat.inverse.GaussNewtonOperator` and does not duplicate it.

* :func:`posterior_covariance_action` applies ``H^-1 v`` by conjugate gradients
  on the Gauss-Newton operator, optionally preconditioned by the prior
  covariance. Success is declared only on the residual ``v - H x`` recomputed
  from the returned iterate, and a one-sided error bound
  ``||x - H^-1 v|| <= ||v - H x|| / lambda_min`` is reported whenever a
  guaranteed lower eigenvalue bound of ``H`` is known [EQ-INV-LAPPOST-002].
* :func:`low_rank_laplace_posterior` forms the leading eigenpairs
  ``(lambda_i, v_i)`` of the prior-preconditioned misfit Hessian
  ``K'K``, ``K = Gamma_e^-1/2 J P``, and the approximation
  ``Gamma_post ~ P (I - V D V') P'``, ``D = diag(lambda/(1 + lambda))``
  [EQ-INV-LAPPOST-003]. The covariance is exact when the retained rank equals
  ``min(m, r)`` (``K'K`` has no further nonzero eigenvalue) and the
  eigenpairs are exact. A square-root action ``P S^1/2 xi`` with
  ``S = I - V D V'`` gives samples [EQ-INV-LAPPOST-004].
* :meth:`LowRankLaplacePosterior.information_gain` returns
  ``1/2 sum log(1 + lambda_i)`` [EQ-INV-LAPPOST-005], labelled ``"exact"`` only
  for a complete exact spectrum and ``"lower_bound"`` otherwise (the Ritz and
  randomized values are below the true ones in exact arithmetic; rounding is
  not bounded).
* :func:`laplace_importance_correction` corrects the Laplace approximation of
  a nonlinear forward map by self-normalized importance sampling with the
  Laplace Gaussian as proposal [EQ-INV-LAPPOST-006]. The result is an
  ESTIMATE: it carries its effective sample size, a standard error from the
  delta method for ratio estimators, the failed-evaluation count and a warning
  when the effective sample size is small.

Relation to existing code. ``inverse.goal_posterior`` gives the Hessian
operator and one goal variance; ``inverse.low_rank_posterior`` is the
linear-Gaussian low-rank posterior from data; ``inverse.laplace_approximation``
is the Laplace posterior of a ``NonlinearBayesProblem`` with its own MAP
search and a randomize-then-optimize importance correction. This module takes
a Jacobian operator at a point the caller supplies (no MAP search), works for
any prior factor, and its importance correction uses the Laplace Gaussian
itself as the proposal. Tests compare it with the first two.

Common pitfalls:
    - ``method="lanczos"`` starts from one vector and therefore finds one copy
      of a repeated eigenvalue; use ``"randomized"`` or ``"dense"`` when
      ``K'K`` can have repeated eigenvalues (for example an isotropic prior
      and a Jacobian with equal singular values).
    - The importance estimate is consistent but its variance can be huge when
      the posterior is multimodal or has heavy tails relative to the Laplace
      Gaussian; the effective sample size is the diagnostic, not a certificate.
    - A truncated information gain is a lower bound, not an estimate with an
      error bar.

Experimental (unreleased; ADR-0444).

References:
    [EQ-INV-LAPPOST-001], [EQ-INV-LAPPOST-002], [EQ-INV-LAPPOST-003],
    [EQ-INV-LAPPOST-004], [EQ-INV-LAPPOST-005], [EQ-INV-LAPPOST-006],
    [REF-BUI-THANH-ETAL-2013], [REF-SPANTINI-ETAL-2015],
    [REF-KAIPIO-SOMERSALO-2007].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from probstat.foundations.random_streams import RandomStream, resolve_stream
from probstat.linalg import (
    CallbackOperator,
    LinearOperator,
    OperatorCounts,
    Vector,
    as_vector,
    conjugate_gradient,
    lanczos_eigenpairs,
    randomized_svd,
    require_operator,
    symmetric_eigen,
)

from .goal_posterior import LABEL_LINEAR, LABEL_LINEARIZED, GaussNewtonOperator

LowRankMethod = Literal["randomized", "lanczos", "dense"]
Preconditioner = Literal["auto", "prior", "none"]

LABEL_IMPORTANCE = "importance_sampling_estimate"

_TWO_PI_LOG = math.log(2.0 * math.pi)
_PSD_ROUNDOFF = 1e-10
_DENSE_LIMIT = 600


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the compensated inner product.

    References:
        [EQ-INV-LAPPOST-001].

    """
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _norm(vector: Sequence[float]) -> float:
    """Return the Euclidean norm without overflow.

    References:
        [EQ-INV-LAPPOST-001].

    """
    return math.hypot(*vector) if vector else 0.0


def _positive_int(value: object, name: str) -> int:
    """Return ``value`` as a positive integer or raise.

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _positive_real(value: object, name: str) -> float:
    """Return ``value`` as a positive finite float or raise.

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _normals(generator: random.Random, size: int) -> Vector:
    """Return ``size`` independent standard normal draws.

    References:
        [EQ-INV-LAPPOST-004].

    """
    return tuple(generator.gauss(0.0, 1.0) for _ in range(size))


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
        [EQ-INV-LAPPOST-002].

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
    iterations in exact arithmetic [EQ-INV-LAPPOST-002]. The default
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
        [EQ-INV-LAPPOST-002], [REF-HESTENES-STIEFEL-1952].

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
        [EQ-INV-LAPPOST-005].

    """

    value: float
    kind: str
    rank: int
    terms: Vector


# ---------------------------------------------------------------------------
# Low-rank Laplace posterior
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LowRankLaplacePosterior:
    """Low-rank prior-whitened Laplace posterior ``N(mean, P (I - V D V') P')``.

    Attributes:
        eigenvalues: Retained eigenvalues ``lambda_i`` of ``K'K``, descending.
        eigenvectors: Their unit eigenvectors (rows of length ``r``).
        residual_norms: ``||K'K v_i - lambda_i v_i||`` (``0`` is not claimed;
            computed for every method).
        rank: Number of retained pairs.
        method: ``"dense"``, ``"randomized"`` or ``"lanczos"``.
        spectrum_exact: Whether the eigenpairs are those of the dense
            decomposition (exact up to its rounding).
        complete: ``rank == min(m, r)``: ``K'K`` has at most ``min(m, r)``
            nonzero eigenvalues, so with exact pairs the approximation is the
            exact Laplace covariance.
        truncation_coefficient: ``lambda_k/(1 + lambda_k)`` for the last
            retained pair, or ``0`` when ``complete``. For exact leading pairs
            ``0 <= Gamma_approx - Gamma <= coefficient P P'`` in the Loewner
            order [EQ-INV-LAPPOST-003]; not certified for inexact pairs.
        label: ``"exact_linear_gaussian"`` or
            ``"gauss_newton_laplace_approximation"``.
        mean: Centre of the Gaussian (parameter space), or ``None``.
        data_dimension: ``m``.
        prior_factor: ``P`` (``n x r`` operator).
        misfit_applications: Applications of ``K`` and ``K'`` made to build
            the eigenpairs.

    References:
        [EQ-INV-LAPPOST-003], [EQ-INV-LAPPOST-004].

    """

    eigenvalues: Vector
    eigenvectors: tuple[Vector, ...]
    residual_norms: Vector
    rank: int
    method: str
    spectrum_exact: bool
    complete: bool
    truncation_coefficient: float
    label: str
    mean: Vector | None
    data_dimension: int
    prior_factor: LinearOperator
    misfit_applications: OperatorCounts

    @property
    def parameter_dimension(self) -> int:
        """Return ``n``, the number of parameters.

        References:
            [EQ-INV-LAPPOST-001]. No further equation is evaluated.

        """
        return self.prior_factor.shape[0]

    @property
    def whitened_dimension(self) -> int:
        """Return ``r``, the number of columns of the prior factor.

        References:
            [EQ-INV-LAPPOST-001]. No further equation is evaluated.

        """
        return self.prior_factor.shape[1]

    def _whitened_shrink(self, z: Sequence[float]) -> list[float]:
        """Return ``(I - V D V') z``.

        References:
            [EQ-INV-LAPPOST-003].

        """
        out = list(z)
        for lam, direction in zip(self.eigenvalues, self.eigenvectors, strict=True):
            coefficient = lam / (1.0 + lam) * _dot(direction, z)
            out = [a - coefficient * b for a, b in zip(out, direction, strict=True)]
        return out

    def whitened_precision_action(self, vector: Sequence[float]) -> Vector:
        """Return ``(I + V Lambda V') z``, the inverse of the whitened covariance.

        ``(I - V D V')^-1 = I + V Lambda V'`` because ``1/(1 - d) = 1 + lambda``
        for ``d = lambda/(1 + lambda)``.

        Args:
            vector: ``z`` of length ``r``.

        Returns:
            The product.

        References:
            [EQ-INV-LAPPOST-003].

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

    def covariance_action(self, vector: Sequence[float]) -> Vector:
        """Return ``P (I - V D V') P' v``, the approximate ``Gamma_post v``.

        Args:
            vector: ``v`` of length ``n``.

        Returns:
            The product, of length ``n``.

        Raises:
            ValueError: If the length is wrong.

        References:
            [EQ-INV-LAPPOST-003].

        """
        v = as_vector(vector, name="vector")
        if len(v) != self.parameter_dimension:
            raise ValueError(
                f"vector has length {len(v)}, expected {self.parameter_dimension}"
            )
        u = self._whitened_shrink(self.prior_factor.rmatvec(v))
        return tuple(self.prior_factor.matvec(tuple(u)))

    def square_root_action(self, vector: Sequence[float]) -> Vector:
        """Return ``P S^1/2 xi`` with ``S = I - V D V'``.

        ``S^1/2 = I + V diag(1/sqrt(1 + lambda) - 1) V'``, whose square is
        ``S``; so ``R = P S^1/2`` satisfies ``R R' = P (I - V D V') P'``
        [EQ-INV-LAPPOST-004].

        Args:
            vector: ``xi`` of length ``r``.

        Returns:
            The product, of length ``n``.

        Raises:
            ValueError: If the length is wrong.

        References:
            [EQ-INV-LAPPOST-004].

        """
        xi = as_vector(vector, name="vector")
        if len(xi) != self.whitened_dimension:
            raise ValueError(
                f"vector has length {len(xi)}, expected {self.whitened_dimension}"
            )
        z = self._whitened_root(xi)
        return tuple(self.prior_factor.matvec(z))

    def _whitened_root(self, xi: Sequence[float]) -> Vector:
        """Return ``S^1/2 xi`` in whitened coordinates.

        References:
            [EQ-INV-LAPPOST-004].

        """
        z = list(xi)
        for lam, direction in zip(self.eigenvalues, self.eigenvectors, strict=True):
            coefficient = (1.0 / math.sqrt(1.0 + lam) - 1.0) * _dot(direction, xi)
            z = [a + coefficient * b for a, b in zip(z, direction, strict=True)]
        return tuple(z)

    def sample(
        self,
        count: int,
        seed: int | RandomStream | None = 0,
        *,
        mean: Sequence[float] | None = None,
    ) -> tuple[Vector, ...]:
        """Draw samples ``mean + P S^1/2 xi`` of the Laplace Gaussian.

        Args:
            count: Positive number of samples.
            seed: Integer seed or stream.
            mean: Centre; defaults to the stored mean, or zeros.

        Returns:
            ``count`` vectors of length ``n``.

        References:
            [EQ-INV-LAPPOST-004].

        """
        draws = _positive_int(count, "count")
        n = self.parameter_dimension
        centre = (
            as_vector(mean, name="mean")
            if mean is not None
            else (self.mean if self.mean is not None else (0.0,) * n)
        )
        if len(centre) != n:
            raise ValueError(f"mean has length {len(centre)}, expected {n}")
        generator = resolve_stream(seed).child("laplace_posterior").generator()
        samples: list[Vector] = []
        for _ in range(draws):
            shift = self.square_root_action(
                _normals(generator, self.whitened_dimension)
            )
            samples.append(tuple(c + s for c, s in zip(centre, shift, strict=True)))
        return tuple(samples)

    def information_gain(self) -> SpectralInformationGain:
        """Return ``1/2 sum log(1 + lambda_i)`` with its exactness status.

        Returns:
            :class:`SpectralInformationGain`; ``kind == "exact"`` only for the
            dense route with a complete spectrum.

        References:
            [EQ-INV-LAPPOST-005].

        """
        terms = tuple(0.5 * math.log1p(value) for value in self.eigenvalues)
        kind = "exact" if (self.spectrum_exact and self.complete) else "lower_bound"
        return SpectralInformationGain(math.fsum(terms), kind, self.rank, terms)


def _prior_factor_operator(prior_factor: object) -> LinearOperator:
    """Return the factor operator of an operator or a covariance object.

    References:
        [EQ-INV-LAPPOST-001].

    """
    if hasattr(prior_factor, "factor_operator"):
        return require_operator(prior_factor.factor_operator(), name="prior_factor")
    return require_operator(prior_factor, name="prior_factor")


def _whitened_misfit(
    jacobian: LinearOperator, noise: object, factor: LinearOperator
) -> CallbackOperator:
    """Return ``K = Gamma_e^-1/2 J P`` with ``rmatvec = K'``.

    References:
        [EQ-INV-LAPPOST-003].

    """
    m = jacobian.shape[0]
    r = factor.shape[1]

    def forward(z: Vector) -> Vector:
        """Return ``W J P z``.

        References:
            [EQ-INV-LAPPOST-003].

        """
        return tuple(noise.whiten(jacobian.matvec(factor.matvec(z))))  # type: ignore[attr-defined]

    def adjoint(v: Vector) -> Vector:
        """Return ``P' J' W' v``.

        References:
            [EQ-INV-LAPPOST-003].

        """
        w = noise.whiten_transpose(v)  # type: ignore[attr-defined]
        return tuple(factor.rmatvec(jacobian.rmatvec(w)))

    return CallbackOperator((m, r), forward, adjoint, name="whitened misfit")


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
    """Return the low-rank prior-whitened Laplace posterior.

    The leading ``rank`` eigenpairs of ``K'K`` come from the dense symmetric
    eigendecomposition of the ``r x r`` matrix (``"dense"``: ``r``
    applications of ``K'K``, ``r <= 600``), from the randomized SVD of ``K``
    (``"randomized"``: ``lambda = sigma^2``) or from Lanczos with full
    reorthogonalization on ``K'K`` (``"lanczos"``). Only products with ``J``,
    ``J'`` and the factors are used except in the dense route, which also forms
    an ``r x r`` matrix.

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
        mean: Centre of the Gaussian for sampling (parameter space).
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
        [EQ-INV-LAPPOST-003], [REF-BUI-THANH-ETAL-2013],
        [REF-SPANTINI-ETAL-2015], [REF-HALKO-MARTINSSON-TROPP-2011].

    """
    if method not in ("randomized", "lanczos", "dense"):
        raise ValueError("method must be 'randomized', 'lanczos' or 'dense'")
    if forward_model not in ("linear", "linearized"):
        raise ValueError("forward_model must be 'linear' or 'linearized'")
    jac = require_operator(jacobian, name="jacobian")
    factor = _prior_factor_operator(prior_factor)
    if not (hasattr(noise, "whiten") and hasattr(noise, "whiten_transpose")):
        raise TypeError("noise must provide whiten and whiten_transpose")
    m, n = jac.shape
    if factor.shape[0] != n:
        raise ValueError(
            f"prior factor has {factor.shape[0]} rows, jacobian has {n} columns"
        )
    if noise.dimension != m:  # type: ignore[attr-defined]
        raise ValueError(f"noise has dimension {noise.dimension}, expected {m}")  # type: ignore[attr-defined]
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
    centre = None
    if mean is not None:
        centre = as_vector(mean, name="mean")
        if len(centre) != n:
            raise ValueError(f"mean has length {len(centre)}, expected {n}")
    k = _whitened_misfit(jac, noise, factor)
    forward_calls = 0
    transpose_calls = 0
    eigenvalues: list[float]
    vectors: list[Vector]
    if method == "dense":
        if r > _DENSE_LIMIT:
            raise ValueError(f"dense route needs r <= {_DENSE_LIMIT}, got {r}")
        columns = []
        for j in range(r):
            unit = tuple(1.0 if i == j else 0.0 for i in range(r))
            columns.append(k.rmatvec(k.matvec(unit)))
            forward_calls += 1
            transpose_calls += 1
        gram = tuple(
            tuple(0.5 * (columns[j][i] + columns[i][j]) for j in range(r))
            for i in range(r)
        )
        values, basis = symmetric_eigen(gram)
        order = sorted(range(r), key=lambda i: -values[i])[:k_count]
        eigenvalues = [values[i] for i in order]
        vectors = [tuple(basis[row][i] for row in range(r)) for i in order]
    elif method == "randomized":
        svd = randomized_svd(
            k,
            k_count,
            oversampling=oversampling,
            power_iterations=power_iterations,
            seed=seed,
        )
        eigenvalues = [s * s for s in svd.singular_values]
        vectors = [
            tuple(svd.v[i][j] for i in range(r)) for j in range(len(eigenvalues))
        ]
        forward_calls, transpose_calls = svd.counts.forward, svd.counts.transpose
    else:
        gram_op = CallbackOperator(
            (r, r),
            lambda z: k.rmatvec(k.matvec(z)),
            lambda z: k.rmatvec(k.matvec(z)),
            name="K'K",
        )
        lanczos = lanczos_eigenpairs(gram_op, min(k_count + oversampling, r), seed=seed)
        kept = min(k_count, len(lanczos.eigenvalues))
        eigenvalues = list(lanczos.eigenvalues[:kept])
        vectors = [tuple(v) for v in lanczos.eigenvectors[:kept]]
        forward_calls = lanczos.counts.forward
        transpose_calls = lanczos.counts.transpose
    scale = max(max(eigenvalues), 1.0)
    if min(eigenvalues) < -_PSD_ROUNDOFF * scale:
        raise ValueError(
            "negative eigenvalue of the PSD misfit Hessian beyond roundoff"
        )
    eigenvalues = [max(value, 0.0) for value in eigenvalues]
    residuals = tuple(
        _norm(
            tuple(
                a - lam * b for a, b in zip(k.rmatvec(k.matvec(vec)), vec, strict=True)
            )
        )
        for lam, vec in zip(eigenvalues, vectors, strict=True)
    )
    complete = len(eigenvalues) == full
    last = eigenvalues[-1]
    return LowRankLaplacePosterior(
        eigenvalues=tuple(eigenvalues),
        eigenvectors=tuple(vectors),
        residual_norms=residuals,
        rank=len(eigenvalues),
        method=method,
        spectrum_exact=method == "dense",
        complete=complete,
        truncation_coefficient=0.0 if complete else last / (1.0 + last),
        label=LABEL_LINEAR if forward_model == "linear" else LABEL_LINEARIZED,
        mean=centre,
        data_dimension=m,
        prior_factor=factor,
        misfit_applications=OperatorCounts(forward_calls, transpose_calls),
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
            ``sqrt(sum w_i^2 (f_i - estimate)^2) / sum w_i``.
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
        [EQ-INV-LAPPOST-006].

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
    ``I + V Lambda V'`` is applied exactly [EQ-INV-LAPPOST-006]. With weights
    ``w_i = exp(-Phi(z_i)) / q(z_i)`` the estimator ``sum w f / sum w`` is
    consistent for ``E_pi[f]``, and ``mean w`` is an unbiased estimate of
    ``int exp(-Phi)``. The retained rank may be anything: ``S`` is positive
    definite either way, so the proposal is always a valid Gaussian; a small
    rank only lowers the efficiency.

    The caller supplies ``laplace`` built from the Jacobian at the mode
    (:func:`low_rank_laplace_posterior`) and the mode itself; this function
    does not search for it. The estimate is meaningful only when the proposal
    covers the target (check ``effective_sample_size``); a multimodal target
    with the proposal at one mode can give a confident wrong answer.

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
        [EQ-INV-LAPPOST-006], [REF-KAIPIO-SOMERSALO-2007].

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
            [EQ-INV-LAPPOST-006].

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
