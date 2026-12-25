"""MINRES-QLP for symmetric, possibly singular or incompatible systems.

:func:`minres_qlp` implements Algorithm 1 (preconditioned MINRES-QLP, with
the shift ``sigma = 0``) of Choi, Paige and Saunders [REF-CHOI-PAIGE-SAUNDERS-2011],
read in the arXiv preprint (arXiv:1003.4042, sections 5 to 7 and Table 6.1),
not in the journal version. The Lanczos process of ``A`` from ``b`` gives the
tridiagonal ``T_k``; the least-squares problem ``min ||T_(k+1,k) y - beta_1
e_1||`` is solved by the QR factorization of ``T`` (one left reflection per
step, as in MINRES) followed by a QLP step: right reflections that reduce the
upper triangle ``R_k`` to the lower tridiagonal ``L_k``. The estimate is
``x_k = W_k u_k`` with ``L_k u_k = t_k`` and ``W_k = V_k P_k``, updated by
short recurrences in the last three columns of ``W_k``. For a symmetric ``A``
that may be singular the method returns the MINIMUM-LENGTH solution of a
compatible system and the minimum-length least-squares solution of an
incompatible one (Theorem 5.1 of the paper), where plain MINRES returns some
solution (a least-squares one, but not the shortest) and may drift.

What was checked against the paper and what was changed:

- The recurrences are those of Algorithm 1 lines 8 to 36. The printed line 33
  uses ``w_(k-2)^(3)``; equation (5.8) of the same paper uses ``w_(k-2)^(4)``
  (the vector finished at line 28). This implementation follows (5.8); the
  tests check the result against a pseudo-inverse solution computed exactly.
- The condition ``k > 2`` printed on line 29 is not used: the second right
  reflection ``P_(k-1,k)`` is nontrivial already for ``k = 2`` (and is the
  identity for ``k = 1``), so it is applied for every ``k``; the tests show
  the difference.
- ``SymOrtho(0, 0)`` is taken as ``(c, s, r) = (1, 0, 0)``; the paper does not
  define it. Any ``c = +-1, s = 0`` gives the same ``x``.
- Stopping tests follow Table 6.1 in kind: the normwise relative backward
  error test ``||r_k|| <= tol (||A|| ||x_k|| + ||b||)``, Lanczos termination,
  and the regularization stops ``cond >= maxcond`` and ``||x_k|| >= maxxnorm``
  (the latter here in the relative form ``||A|| ||x_k|| / ||b|| >=
  max_condition``). They differ from the table in three places. (i) Lanczos
  termination is ``beta_(k+1) <= 256 eps max(A_k, rho_k)`` where the table
  prints ``beta_(k+1) <= n ||A|| eps``. (ii) The run also ends when the last
  pivot ``|gamma_k^(4)|`` of ``L_k`` is at most ``singular_tolerance`` times
  ``max(A_k, rho_k)``, whatever ``beta_(k+1)`` is: in exact arithmetic
  ``|gamma_k^(4)| >= sigma_min(T_(k+1,k)) > 0`` while the Lanczos process has
  not ended (``T_(k+1,k)`` has full column rank), so a negligible pivot means
  termination, and the last component is then dropped (``mu_k = 0``) as at an
  exact termination (Theorem 5.1). Waiting for ``beta_(k+1)`` to be small as
  well let the run continue into the loss-of-orthogonality regime, where the
  recursive residual test became vacuous. (iii) The second NRBE test
  ``||A r_k|| <= tol ||A|| ||r_k||`` is evaluated one iteration late
  (``psi_(k-1)`` is formed in iteration ``k``); when it fires, ``x_k`` with
  ``mu_k = 0`` is returned, not ``x_(k-1)``, because only ``x_k`` is
  minimum-length (the residuals agree, Lemma 6.1). Every "converged"
  outcome is re-checked against the true residual (see the pitfalls). The
  default values of ``max_condition``, ``singular_tolerance`` and
  ``transfer_condition`` are choices of this library; the paper has input
  parameters of those roles but they are not copied.
- Not implemented: the shift ``sigma``, a start vector ``x_0`` (the minimum-
  length solution refers to ``x_0 = 0``), complex Hermitian systems and the
  matrix-norm schemes of section 6.3 other than (6.2).

Preconditioning (section 7): the SPD operator ``P`` applies ``M^-1`` (the
convention of :func:`uncertis.numerics.linalg.minres`). The method then runs on the
equivalent system ``M^(-1/2) A M^(-1/2) y = M^(-1/2) b``. A compatible system
is solved, but the solution is minimum-length for the ``M``-norm and is NOT
the minimum-length solution in general (paper, section 7.2, Example 7.1); an
incompatible system gets a different least-squares problem (section 7).
``residual_norm``, ``normal_residual_norm`` and ``solution_norm`` of the
recursion refer to the transformed system; ``true_residual_norm`` is always
the Euclidean ``||b - A x||``. A preconditioner is therefore best used on
compatible systems.

Common pitfalls:
    - ``stop_reason = "normal_tolerance"`` is the normal outcome for an
      incompatible singular system: the residual stays positive and
      ``||A r||`` is small. Do not read ``residual_norm`` alone.
    - The numerical rank decision is a threshold (``singular_tolerance``
      times the norm estimate) applied to the last pivot in every iteration:
      a true eigenvalue below that threshold is treated as zero, and
      ``rank_deficient`` reports the decision of the last iteration.
    - ``||A r_k||`` is known one iteration late (``psi_(k-1)`` is formed in
      iteration ``k``): ``normal_residual_history[j]`` is ``||A r_j||`` for
      ``j`` below the last index. A run that ends at a negligible pivot
      returns ``x_k`` with ``mu_k = 0`` and ``iterations = k``; the previous
      iterate ``x_(k-1)`` is generally not the minimum-length solution.
    - The re-check against the true residual is only as strict as its scale:
      ``tol (||A|| ||x|| + ||b||)`` is vacuous for an iterate of huge norm,
      which is why ``solution_norm_limit`` exists. Scale invariance in ``b``
      holds without a preconditioner; with one, ``A`` and ``M^-1`` of extreme
      size can under- or overflow in ``q'z``, and so can ``b`` near ``1e-300``
      (the solution is then correct but the run is reported not converged).
    - The absence of wrong acceptances on mildly incompatible singular data
      holds at the default ``tolerance = 1e-10`` only. An independent review
      measured, at ``tolerance = 1e-8``, 34 of 3000 random systems (3 of 2400
      in the order-2-to-14 battery, 31 of 600 mildly incompatible ones) reported
      ``converged`` with ``"residual_tolerance"`` and an answer that is not the
      minimum-length solution (errors up to 6.5e6, condition estimates 1e11 to
      1e12, just under ``max_condition``). A looser tolerance should be paired
      with a smaller ``max_condition`` (library advice, not tested here).
    - A callback stop reports ``converged = False`` (ADR-0426).

Experimental: the module is new and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [REF-CHOI-PAIGE-SAUNDERS-2011], [EQ-LINALG-QLP-001], [EQ-LINALG-KRY-012].

"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_int as _require_positive_int
from uncertis.core._dense import hypot_norm as _norm
from uncertis.core.random_streams import RandomStream, check_seed
from uncertis.numerics.linalg.krylov import (
    IterationCallback,
    KrylovResult,
    _axpy,
    _dot,
    _require_tolerance,
    _setup,
    _sym_ortho,
)
from uncertis.numerics.linalg.minres import check_operator_symmetry
from uncertis.numerics.linalg.operators import (
    CountingOperator,
    LinearOperator,
    require_operator,
)

_EPS = 2.220446049250313e-16
_LANCZOS_END = 256.0 * _EPS
"""Relative size of beta_(k+1) that counts as Lanczos termination."""
_SLACK = 10.0
"""Allowed ratio of the true to the tolerated quantity at a recursive stop."""

__all__ = ["MinresQlpResult", "minres_qlp"]


@dataclass(frozen=True, slots=True)
class MinresQlpResult(KrylovResult):
    """A :class:`~uncertis.numerics.linalg.KrylovResult` of :func:`minres_qlp`.

    The inherited fields hold: ``residual_norm = phi_k`` (recursive
    ``||r_k||``), ``normal_residual_norm = psi_k`` (``||A r_k||``, recursive),
    ``operator_norm_estimate = ||A||`` estimate (6.2), ``condition_estimate =
    kappa`` (6.3, a lower bound for ``cond(A)`` restricted to the numerical
    range), ``solution_norm`` the Euclidean ``||x||``, and
    ``true_residual_norm`` the recomputed Euclidean ``||b - A x||``.

    Attributes:
        preconditioner_applications: Applications of ``P`` (0 without one).
        qlp_switch_iteration: First iteration ``k`` whose condition estimate
            reached ``transfer_condition`` (the rule of section 5.5 for the
            transfer from MINRES to MINRES-QLP), or ``None``. The iterates
            are computed by the QLP recurrences from iteration 1 throughout
            (the ``trancond = 1`` choice of the paper), so this is a
            diagnostic of when the right reflections began to matter.
        lanczos_terminated: Whether the Lanczos process reached an invariant
            subspace (``beta_(k+1) = 0`` to rounding).
        rank_deficient: Whether, in the last iteration, the last diagonal of
            ``L_k`` was treated as zero (``|gamma_k^(4)| <=
            singular_tolerance`` times the norm scale, so ``mu_k = 0``). The
            decision is taken in every iteration, not only at termination.
        data_norm: ``beta_1``, the (``M^-1``-) norm of ``b``.

    References:
        [REF-CHOI-PAIGE-SAUNDERS-2011], [EQ-LINALG-QLP-001].

    """

    preconditioner_applications: int = 0
    qlp_switch_iteration: int | None = None
    lanczos_terminated: bool = False
    rank_deficient: bool = False
    data_norm: float = math.nan

    @property
    @_source(
        "REF-CHOI-PAIGE-SAUNDERS-2011",
        where="Table 6.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived arXiv copy.",
    )
    def status(self) -> str:
        """Return the document 01 status of the run.

        ``"converged"`` for ``"zero_rhs"``, ``"residual_tolerance"`` and
        ``"normal_tolerance"``; ``"singular"`` for ``"condition_limit"`` and
        ``"solution_norm_limit"`` (not converged); ``"breakdown"`` for
        ``"true_residual_check"``, ``"preconditioner_breakdown"`` and
        ``"breakdown"``; ``"cancelled"`` for ``"callback"``;
        ``"max_iterations"``. Any other reason maps to ``"unsupported"``,
        never to success.

        References:
            [REF-CHOI-PAIGE-SAUNDERS-2011, Table 6.1]. No equation is evaluated.

        """
        return _STATUS.get(self.stop_reason, "unsupported")


_CONVERGED = frozenset({"zero_rhs", "residual_tolerance", "normal_tolerance"})

_STATUS = {
    "zero_rhs": "converged",
    "residual_tolerance": "converged",
    "normal_tolerance": "converged",
    "condition_limit": "singular",
    "solution_norm_limit": "singular",
    "true_residual_check": "breakdown",
    "preconditioner_breakdown": "breakdown",
    "breakdown": "breakdown",
    "callback": "cancelled",
    "max_iterations": "max_iterations",
}
"""Specification status of every stop reason of :func:`minres_qlp`."""


@_source(
    "REF-CHOI-PAIGE-SAUNDERS-2011",
    where="Section 6",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _assemble(
    counted: CountingOperator,
    pre: CountingOperator | None,
    b: Sequence[float],
    x: Sequence[float],
    *,
    reason: str,
    iterations: int,
    phi: float,
    psi: float,
    norm_estimate: float,
    condition: float,
    residuals: list[float],
    normals: list[float],
    switch: int | None,
    terminated: bool,
    deficient: bool,
    data_norm: float,
    true_residual: float | None = None,
) -> MinresQlpResult:
    """Build the result (the true residual is passed in or recomputed).

    References:
        [REF-CHOI-PAIGE-SAUNDERS-2011, Section 6]. No equation is evaluated.

    """
    solution = tuple(x)
    if true_residual is None:
        ax = counted.matvec(solution)
        true_residual = _norm([bi - ai for bi, ai in zip(b, ax, strict=True)])
    return MinresQlpResult(
        solution=solution,
        iterations=iterations,
        stop_reason=reason,
        converged=reason in _CONVERGED,
        residual_norm=phi,
        augmented_residual_norm=phi,
        normal_residual_norm=psi,
        solution_norm=_norm(solution),
        true_residual_norm=true_residual,
        operator_norm_estimate=norm_estimate,
        condition_estimate=condition,
        residual_history=tuple(residuals),
        normal_residual_history=tuple(normals),
        counts=counted.counts,
        damping=0.0,
        method="minres_qlp",
        preconditioner_applications=0 if pre is None else pre.counts.forward,
        qlp_switch_iteration=switch,
        lanczos_terminated=terminated,
        rank_deficient=deficient,
        data_norm=data_norm,
    )


@_source(
    "REF-CHOI-PAIGE-SAUNDERS-2011",
    where="Algorithm 1, lines 12 to 21",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _reflections(
    beta_next: float,
    alpha: float,
    delta: float,
    epsilon: float,
    c1_prev: float,
    s1_prev: float,
    gam_km2: float,
    gam_km1: float,
    theta_km1: float,
) -> tuple[float, ...]:
    """Return the reflection data of lines 12 to 21 of Algorithm 1.

    The tuple holds ``delta2, gamma_k, eps_next, delta_next, c1, s1, gam2, c2,
    s2, r6, gam3, theta_prev, c3, s3, r5, theta_k, gam4`` in the notation of
    the paper (``delta2 = delta_k^(2)``, ``gam2 = gamma_k^(2)``, ``r6 =
    gamma_(k-2)^(6)``, ``r5 = gamma_(k-1)^(5)``, ``theta_prev =
    vartheta_(k-1)^(2)``, ``gam4 = gamma_k^(4)``). Nothing is stored, so the
    caller can evaluate it for a trial ``beta_(k+1)``.

    References:
        [REF-CHOI-PAIGE-SAUNDERS-2011, Algorithm 1, lines 12 to 21].

    """
    d2 = c1_prev * delta + s1_prev * alpha
    g = s1_prev * delta - c1_prev * alpha
    e_next = s1_prev * beta_next
    d_next = -c1_prev * beta_next
    c1, s1, g2 = _sym_ortho(g, beta_next)
    c2, s2, r6 = _sym_ortho(gam_km2, epsilon)
    d3 = s2 * theta_km1 - c2 * d2
    g3 = -c2 * g2
    th_prev = c2 * theta_km1 + s2 * d2
    c3, s3, r5 = _sym_ortho(gam_km1, d3)
    return (
        d2, g, e_next, d_next, c1, s1, g2, c2, s2, r6, g3, th_prev, c3, s3, r5,
        s3 * g3, -c3 * g3,
    )  # fmt: skip


@_equation("EQ-LINALG-QLP-001")
@_source(
    "REF-CHOI-PAIGE-SAUNDERS-2011",
    where="Algorithm 1, Table 6.1, Theorem 5.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.minres_qlp", operation="numerics.linalg.symmetric_system_solve"
)
def minres_qlp(
    operator: LinearOperator,
    data: Sequence[float],
    *,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    max_condition: float = 1e12,
    singular_tolerance: float = 1e-12,
    transfer_condition: float = 1e7,
    callback: IterationCallback | None = None,
    symmetry_tolerance: float | None = 1e-8,
    seed: int | RandomStream | None = 0,
    preconditioner: LinearOperator | None = None,
) -> MinresQlpResult:
    """Solve ``A x ~= b`` for a symmetric, possibly singular ``A`` by MINRES-QLP.

    Returns the minimum-length solution of a compatible system and the
    minimum-length least-squares solution of an incompatible one (exact
    arithmetic, no preconditioner, Theorem 5.1 of the paper). Only products
    ``A v`` are used (and ``P v`` with a preconditioner); the operator is
    symmetry-probed like :func:`uncertis.numerics.linalg.minres` unless
    ``symmetry_tolerance`` is ``None``. The start is ``x_0 = 0``.

    Stop reasons (``status`` is the document 01 vocabulary through
    :class:`~uncertis.numerics.linalg.KrylovResult`): ``"zero_rhs"``;
    ``"residual_tolerance"`` (the true residual meets ``||r|| <= 10 tol
    (||A|| ||x|| + ||b||) + 64 eps ||b||``); ``"normal_tolerance"`` (the true
    ``||A r|| <= (10 tol + 64 eps) ||A|| ||r||``, a least-squares solution of
    an incompatible system, or, when the last pivot was negligible,
    ``||A r|| <= (10 tol + 64 eps) ||A|| (||A|| ||x|| + ||b||)``, a library
    choice that is not in the paper: the first form cannot hold when ``||r||``,
    the null part of ``b``, is tiny); ``"true_residual_check"`` (a recursive
    test fired but no true test holds; ``converged`` false, status
    ``"breakdown"``); ``"condition_limit"`` (estimated condition above
    ``max_condition``; ``converged`` false, status ``"singular"``);
    ``"solution_norm_limit"`` (``||A|| ||x|| / ||b||`` reached
    ``max_condition``, the relative form of the ``maxxnorm`` stop of Table 6.1:
    a legitimate solution has ``||x|| <= ||A^+|| ||b||``; ``converged`` false,
    status ``"singular"``); ``"preconditioner_breakdown"`` (``q'z <= 0``);
    ``"breakdown"`` (a non-finite ``rho_k`` or ``beta_(k+1)``, or ``b'M^-1 b``
    not positive without a preconditioner; status ``"breakdown"``);
    ``"callback"``; ``"max_iterations"``. The recursive tests are ``phi_k <=
    tol (A_k chi_k + beta_1)``, Lanczos termination (``beta_(k+1) <= 256 eps
    max(A_k, rho_k)``, or both ``beta_(k+1)`` and ``|gamma_k^(4)|`` at most
    ``singular_tolerance`` times that scale), a negligible last pivot
    ``|gamma_k^(4)| <= singular_tolerance max(A_k, rho_k)`` and the late
    test ``psi_(k-1) <= tol A_k phi_(k-1)``. Every success is
    re-checked with the true residual and the true ``||A r||`` (counted
    products); the check is as strict as its scale ``tol (||A|| ||x|| +
    ||b||)``, which the ``solution_norm_limit`` stop keeps meaningful.

    Args:
        operator: Square symmetric operator.
        data: ``b``.
        tolerance: Finite ``tol >= 0`` of the backward-error tests.
        max_iterations: Iteration cap (default ``2 n``; exact Lanczos
            terminates in at most ``n`` steps).
        max_condition: Stop when the condition estimate reaches this value.
        singular_tolerance: In every iteration the last diagonal
            ``|gamma_k^(4)|`` of ``L_k`` counts as zero when it is at most this
            multiple of ``max(A_k, rho_k)``: then ``mu_k = 0`` and the run
            ends (library choice).
        transfer_condition: Threshold of the diagnostic ``qlp_switch_iteration``.
        callback: Optional ``callback(k, x_k, phi_k)``; ``True`` stops.
        symmetry_tolerance: ``None`` or ``tol >= 0`` of the symmetry probe.
        seed: Seed of the probe vectors.
        preconditioner: ``None`` or a square SPD operator applying ``M^-1``.

    Returns:
        :class:`MinresQlpResult`.

    Raises:
        ValueError: If the operator is not square, an argument is invalid,
            the preconditioner has another shape or the probe fails.

    Equation:
        [EQ-LINALG-QLP-001].

    References:
        [REF-CHOI-PAIGE-SAUNDERS-2011, Algorithm 1, Table 6.1, Theorem 5.1].

    """
    check_seed(seed)
    counted, b, _ = _setup(operator, data, None)
    n = counted.shape[1]
    if counted.shape[0] != n:
        raise ValueError("minres_qlp needs a square operator")
    tol = _require_tolerance(tolerance, "tolerance")
    sing_tol = _require_tolerance(singular_tolerance, "singular_tolerance")
    max_cond = _require_tolerance(max_condition, "max_condition", allow_zero=False)
    transfer = _require_tolerance(
        transfer_condition, "transfer_condition", allow_zero=False
    )
    limit = (
        2 * n
        if max_iterations is None
        else _require_positive_int(max_iterations, "max_iterations")
    )
    pre: CountingOperator | None = None
    if preconditioner is not None:
        pre = CountingOperator(require_operator(preconditioner, name="preconditioner"))
        if pre.shape != (n, n):
            raise ValueError("preconditioner must be square of the operator's size")
    if symmetry_tolerance is not None:
        sym_tol = _require_tolerance(symmetry_tolerance, "symmetry_tolerance")
        if n > 1:
            check_operator_symmetry(counted, tolerance=sym_tol, seed=seed)
            if preconditioner is not None:
                try:
                    check_operator_symmetry(
                        require_operator(preconditioner, name="preconditioner"),
                        tolerance=sym_tol,
                        seed=seed,
                    )
                except ValueError as error:
                    raise ValueError(
                        f"preconditioner is not symmetric: {error}"
                    ) from error
    nan = math.nan

    def apply_pre(vector: Sequence[float]) -> Sequence[float]:
        """Apply ``M^-1`` (identity without a preconditioner).

        References:
            [REF-CHOI-PAIGE-SAUNDERS-2011, Section 7]. No equation evaluated.

        """
        return vector if pre is None else pre.matvec(vector)

    def pnorm(vector: Sequence[float]) -> float:
        """Return ``sqrt(v' M^-1 v)`` (Euclidean norm without ``P``).

        The norm of the zero vector is ``0`` for every ``M^-1``; for another
        vector a form that is not positive and finite (an indefinite
        ``M^-1``) gives ``nan``.

        References:
            [REF-CHOI-PAIGE-SAUNDERS-2011, Section 7]. No equation evaluated.

        """
        if pre is None:
            return _norm(vector)
        value = _dot(vector, pre.matvec(vector))
        if value == 0.0 and not any(vector):
            return 0.0
        return math.sqrt(value) if value > 0.0 and math.isfinite(value) else nan

    if not any(b):
        return _assemble(
            counted,
            pre,
            b,
            [0.0] * n,
            reason="zero_rhs",
            iterations=0,
            phi=0.0,
            psi=0.0,
            norm_estimate=nan,
            condition=nan,
            residuals=[0.0],
            normals=[0.0],
            switch=None,
            terminated=False,
            deficient=False,
            data_norm=0.0,
            true_residual=0.0,
        )
    z: list[float] = list(b)
    # beta_1 = sqrt(b' M^-1 b) is formed from b / max|b_i| so that neither the
    # products nor their square root underflow or overflow (as in linalg.minres).
    b_scale = max(abs(v) for v in b)
    b_unit = [v / b_scale for v in b]
    q_unit = apply_pre(b_unit)
    bq = _dot(b_unit, q_unit)
    q: Sequence[float] = [b_scale * v for v in q_unit]
    if not (bq > 0.0 and math.isfinite(bq)):
        return _assemble(
            counted,
            pre,
            b,
            [0.0] * n,
            reason="breakdown" if pre is None else "preconditioner_breakdown",
            iterations=0,
            phi=nan,
            psi=nan,
            norm_estimate=nan,
            condition=nan,
            residuals=[nan],
            normals=[nan],
            switch=None,
            terminated=False,
            deficient=False,
            data_norm=nan,
        )
    beta1 = b_scale * math.sqrt(bq)
    zeros = [0.0] * n
    z_old: list[float] = list(zeros)
    wa: list[float] = list(zeros)  # w_(k-2)^(3) at the start of iteration k
    wb: list[float] = list(zeros)  # w_(k-1)^(2)
    x_k2: list[float] = list(zeros)  # x_(k-2)^(2)
    x: list[float] = list(zeros)
    # Row entries of L_k and right-hand side, by index (zero for index <= 0).
    gam: defaultdict[int, float] = defaultdict(float)
    eta: defaultdict[int, float] = defaultdict(float)
    theta: defaultdict[int, float] = defaultdict(float)
    tau: defaultdict[int, float] = defaultdict(float)
    mu: defaultdict[int, float] = defaultdict(float)
    c1_prev, s1_prev = -1.0, 0.0  # c_(k-1,1), s_(k-1,1)
    delta = 0.0  # delta_k
    epsilon = 0.0  # epsilon_k
    beta = beta1
    beta_old = 0.0
    phi = beta1
    omega = 0.0
    chi_k3 = 0.0  # chi_(k-3)^(2)
    chi = 0.0
    big_a = 0.0
    gamma_min = math.inf
    kappa = 1.0
    switch: int | None = None
    residuals = [phi]
    normals = [nan]
    terminated = False
    deficient = False
    reason = "max_iterations"
    iterations = 0
    psi = nan
    for k in range(1, limit + 1):
        # u = q_k / beta_k and zb = z_k / beta_k are formed first, so that the
        # products below are those of unit-size vectors (alpha_k = u' A u).
        u = [qi / beta for qi in q]
        zb = u if pre is None else [zi / beta for zi in z]
        p_hat = counted.matvec(u)
        alpha = _dot(u, p_hat)
        z_new = [
            ph - alpha * zi - ((beta / beta_old) * zo if k > 1 else 0.0)
            for ph, zi, zo in zip(p_hat, zb, z_old, strict=True)
        ]
        q_new = apply_pre(z_new)
        if pre is None:
            beta_next = _norm(z_new)
            if not math.isfinite(beta_next):
                reason = "breakdown"
                break
        else:
            zq = _dot(q_new, z_new)
            if not any(z_new):
                beta_next = 0.0
            elif zq > 0.0 and math.isfinite(zq):
                beta_next = math.sqrt(zq)
            else:
                reason = "preconditioner_breakdown"
                break
        rho = _norm([alpha, beta_next] if k == 1 else [beta, alpha, beta_next])
        if not math.isfinite(rho):
            reason = "breakdown"
            break
        scale = max(big_a, rho)

        data = _reflections(
            beta_next,
            alpha,
            delta,
            epsilon,
            c1_prev,
            s1_prev,
            gam[k - 2],
            gam[k - 1],
            theta[k - 1],
        )
        tiny = sing_tol * scale
        if beta_next <= _LANCZOS_END * scale or (
            beta_next <= tiny and abs(data[16]) <= tiny
        ):
            beta_next = 0.0
            terminated = True
            data = _reflections(
                0.0,
                alpha,
                delta,
                epsilon,
                c1_prev,
                s1_prev,
                gam[k - 2],
                gam[k - 1],
                theta[k - 1],
            )
        (delta2, gamma_k, eps_next, delta_next, c1, s1, gam2, c2, s2, r6, gam3,
         theta_prev, c3, s3, r5, theta_k, gam4) = data  # fmt: skip
        gam[k - 2] = r6
        eta[k] = s2 * gam2
        theta[k - 1] = theta_prev
        gam[k - 1] = r5
        theta[k] = theta_k
        gam[k] = gam4
        tau[k] = c1 * phi
        psi_prev = phi * _norm([gamma_k, delta_next])  # ||A r_(k-1)||
        phi_old = phi
        phi = s1 * phi
        # Condition and norm estimates (lines 24-26, 6.2, 6.3).
        zero_last = abs(gam4) <= tiny
        finals = [
            gam[k - 2] if k - 2 >= 1 else None,
            gam[k - 1] if k - 1 >= 1 else None,
        ]
        if not zero_last:
            finals.append(abs(gam4))
        for value in finals:
            if value is not None and value > 0.0:
                gamma_min = min(gamma_min, value)
        big_a = max(
            big_a,
            rho,
            *(v for v in finals if v is not None),
        )
        omega = _norm([omega, tau[k]])
        kappa = big_a / gamma_min if gamma_min < math.inf else math.inf
        if switch is None and kappa >= transfer:
            switch = k
        # Basis vectors (lines 27-29).
        wk = [-c2 * ui + s2 * a for ui, a in zip(u, wa, strict=True)]
        w4 = [s2 * ui + c2 * a for ui, a in zip(u, wa, strict=True)]
        new_wb = [s3 * v - c3 * w for v, w in zip(wb, wk, strict=True)]
        new_wa = [c3 * v + s3 * w for v, w in zip(wb, wk, strict=True)]
        # Solution components (lines 30-32).
        if k > 2:
            mu[k - 2] = (
                tau[k - 2] - eta[k - 2] * mu[k - 4] - theta[k - 2] * mu[k - 3]
            ) / gam[k - 2]
        if k > 1:
            mu[k - 1] = (
                tau[k - 1] - eta[k - 1] * mu[k - 3] - theta[k - 1] * mu[k - 2]
            ) / gam[k - 1]
        deficient = zero_last
        if not zero_last:
            mu[k] = (tau[k] - eta[k] * mu[k - 2] - theta[k] * mu[k - 1]) / gam4
        else:
            mu[k] = 0.0
        if k > 2:
            x_k2 = _axpy(mu[k - 2], w4, x_k2)
        x = _axpy(mu[k], new_wb, _axpy(mu[k - 1], new_wa, x_k2))
        if k > 2:
            chi_k2 = _norm([chi_k3, mu[k - 2]])
            chi_k3 = chi_k2
        else:
            chi_k2 = chi_k3
        chi = _norm([chi_k2, mu[k - 1], mu[k]])
        wa, wb = new_wa, new_wb
        z_old, z = z, z_new
        q = q_new
        c1_prev, s1_prev = c1, s1
        delta, epsilon = delta_next, eps_next
        beta_old, beta = beta, beta_next
        iterations = k
        residuals.append(phi)
        normals.append(nan)
        if k > 1:
            normals[k - 1] = psi_prev
        if callback is not None and callback(k, tuple(x), phi):
            reason = "callback"
            psi = nan
            break
        threshold_res = tol * (big_a * chi + beta1)
        if big_a * chi >= max_cond * beta1 and not (terminated or zero_last):
            # A legitimate solution has ||x|| <= ||A^+|| ||b||, so
            # ||A|| ||x|| / ||b|| is at most the condition number; beyond the
            # limit the iterate is the product of a near-singular T_k.
            reason = "solution_norm_limit"
            break
        if terminated or zero_last:
            # A negligible last pivot of L_k ends the run whatever beta_(k+1)
            # is (ADR-0430): see the module docstring.
            reason = "lanczos_termination"
            psi = 0.0
            normals[k] = 0.0
            break
        if phi <= threshold_res:
            reason = "residual_tolerance"
            psi = nan
            break
        if k > 1 and psi_prev <= tol * big_a * phi_old:
            # Table 6.1, second NRBE test, known one iteration late:
            # psi_(k-1) = ||A r_(k-1)|| ~ 0 means that gamma_k and
            # delta_(k+1) are negligible, so the Lanczos process has ended
            # with a singular T_k; the last component is dropped as at an
            # exact termination (Lemma 6.2, Theorem 5.1). x_(k-1) itself is
            # generally not the minimum-length solution.
            mu[k] = 0.0
            x = _axpy(mu[k - 1], new_wa, x_k2)
            # chi_k was formed with the dropped mu_k: rebuild it for the new x
            # (it enters the final residual check).
            chi = _norm([chi_k2, mu[k - 1]])
            deficient = True
            reason = "normal_tolerance"
            psi = psi_prev
            break
        if kappa >= max_cond:
            reason = "condition_limit"
            break
    else:
        reason = "max_iterations"
    if reason in {
        "residual_tolerance",
        "normal_tolerance",
        "lanczos_termination",
    }:
        ax = counted.matvec(x)
        r_true = [bi - ai for bi, ai in zip(b, ax, strict=True)]
        res_true = pnorm(r_true)
        pr = apply_pre(r_true)
        a_pr = counted.matvec(pr)
        psi_true = pnorm(a_pr)
        slack = _SLACK * tol
        res_ok = res_true <= slack * (big_a * chi + beta1) + 64 * _EPS * beta1
        nrm_ok = psi_true <= (slack + 64 * _EPS) * big_a * res_true
        # Library choice (not from the paper): at a rank-deficient end the
        # NRBE test of ||A r|| against ||r|| cannot hold when ||r|| (the null
        # part of b) is tiny, so ||A r|| is also compared with the scale of
        # the whole system, ||A|| (||A|| ||x|| + ||b||).
        def_ok = deficient and psi_true <= (slack + 64 * _EPS) * big_a * (
            big_a * chi + beta1
        )
        if res_ok:
            reason = "residual_tolerance"
        elif nrm_ok or def_ok:
            reason = "normal_tolerance"
        else:
            reason = "true_residual_check"
        psi = psi_true
        return _assemble(
            counted,
            pre,
            b,
            x,
            reason=reason,
            iterations=iterations,
            phi=phi,
            psi=psi,
            norm_estimate=big_a,
            condition=kappa,
            residuals=residuals[: iterations + 1],
            normals=normals[: iterations + 1],
            switch=switch,
            terminated=terminated,
            deficient=deficient,
            data_norm=beta1,
            true_residual=_norm(r_true),
        )
    return _assemble(
        counted,
        pre,
        b,
        x,
        reason=reason,
        iterations=iterations,
        phi=phi,
        psi=psi,
        norm_estimate=big_a,
        condition=kappa,
        residuals=residuals,
        normals=normals,
        switch=switch,
        terminated=terminated,
        deficient=deficient,
        data_norm=beta1,
    )
