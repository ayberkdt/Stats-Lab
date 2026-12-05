"""Integrated case B1: inverse estimation of a spatially varying diffusion coefficient.

Usage (from the repository root; standard library only)::

    python benchmarks/case_b1_inverse_diffusion.py --profile full \
        --output benchmarks/results/case_b1_inverse_diffusion.json
    python benchmarks/case_b1_inverse_diffusion.py --profile reduced   # seconds, no file

The problem is steady one-dimensional diffusion ``-(k u')' = q`` on ``(0, 1)``
with ``u(0) = u(1) = 0``, discretized by the conservative finite-volume scheme
of :class:`uncertis.inverse.EllipticDiffusion1D` (harmonic face means). The
unknown is the log-conductivity ``x_i = log k_i`` on the ``n`` cells; the data
are the profile at fixed sensor positions with known Gaussian noise. The
prior is a smoothness prior with the precision matrix of an ``H^1`` energy,
``P = alpha (beta h I + D'D / h)`` (``D`` the first difference), so that the
prior and the misfit have a mesh-independent meaning.

This script is a study, not a library API: it imports only the public API of
``uncertis`` and holds its own finite-volume model (generic in the number
type, so a ``Fraction`` instance gives an exact discrete case) next to the
library model. The studies it runs:

* verification: the discrete model, its adjoint gradient and the reduced
  functional against the library model and, for ``Fraction`` data, against
  exact arithmetic;
* mesh refinement of the forward map, with the observed order;
* the gradient Taylor test of ``uncertis.inverse.ReducedFunctional``;
* three routes to the same MAP point: dense Gauss-Newton with a dense
  Jacobian, matrix-free Gauss-Newton-Krylov
  (``uncertis.inverse.gauss_newton_krylov``) and L-BFGS on the reduced adjoint
  functional;
* the choice of the prior strength on validation data (test data are not used
  for any choice) and the test error of the chosen value;
* a decomposition of the error into prior bias, measurement noise and model
  discrepancy (truth generated on a finer mesh, no inverse crime, against the
  exact-discrete case on the inversion mesh);
* the identifiability spectrum of the prior-preconditioned Gauss-Newton
  Hessian and the posterior variance of four spatial averages
  (``uncertis.inverse.goal_posterior_covariance``), with sensor layouts;
* memory of the matrix-free route against a dense route;
* replicates over independent noise draws.

Nothing here is part of ``benchmarks/run.py``. Timings describe one machine and
one run. The data are synthetic: no statement about a physical system is made.

References:
    [EQ-INV-PDE-001], [EQ-INV-PDE-002], [EQ-INV-PDE-004], [EQ-INV-REDUCED-001],
    [EQ-INV-REDUCED-003], [EQ-INV-GOAL-001], [EQ-INV-GOAL-002],
    [REF-KAIPIO-SOMERSALO-2007], [REF-BUI-THANH-ETAL-2013],
    [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import tracemalloc
from bisect import bisect_right
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uncertis  # noqa: E402
from uncertis.core import RandomStream  # noqa: E402
from uncertis.inverse import (  # noqa: E402
    EllipticDiffusion1D,
    ForwardMapFunctional,
    GaussNewtonOperator,
    ReducedFunctional,
    ResidualModel,
    StateObjective,
    gauss_newton_krylov,
    goal_posterior_covariance,
    taylor_test,
)
from uncertis.numerics.linalg import (  # noqa: E402
    CallbackOperator,
    DiagonalCovariance,
    FirstDifferenceOperator,
    IdentityOperator,
    ScaledOperator,
    VStackOperator,
    cholesky,
    cholesky_solve,
    symmetric_eigen,
)
from uncertis.numerics.optimize import minimize_lbfgs  # noqa: E402

# ruff: noqa: E501
SCHEMA_VERSION = 1
CASE_ID = "B1-inverse-diffusion"
ROOT_SEED = 20261205
COMMAND = (
    "python benchmarks/case_b1_inverse_diffusion.py --profile full "
    "--output benchmarks/results/case_b1_inverse_diffusion.json"
)

Vec = list[float]


# ---------------------------------------------------------------------------
# Generic tridiagonal algebra and the discrete model
# ---------------------------------------------------------------------------


def _chol(matrix: Sequence[Sequence[float]]) -> Any:
    """Return the dense Cholesky factor (library routine, tuple conversion).

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    return cholesky(tuple(tuple(row) for row in matrix))


def _chol_solve(lower: Any, rhs: Sequence[float]) -> list[float]:
    """Return the solution of ``L L' x = rhs``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    return list(cholesky_solve(lower, tuple(rhs)))


def _eig(matrix: Sequence[Sequence[float]]) -> tuple[Any, Any]:
    """Return the ascending eigenvalues and eigenvectors of a symmetric matrix.

    References:
        [EQ-LINALG-005].

    """
    return symmetric_eigen(tuple(tuple(row) for row in matrix))


def thomas_solve(
    off: Sequence[Any], diag: Sequence[Any], rhs: Sequence[Any]
) -> list[Any]:
    """Solve a symmetric tridiagonal system in the number type of its entries.

    The matrix has diagonal ``diag`` and both off-diagonals ``off``
    (``off[i]`` couples unknowns ``i`` and ``i + 1``). Only ``+ - * /`` are
    used, so ``Fraction`` entries give an exact result. No pivoting: the
    matrices of this study are symmetric positive definite and diagonally
    dominant. A zero pivot raises ``ZeroDivisionError``.

    Args:
        off: The ``n - 1`` off-diagonal entries.
        diag: The ``n`` diagonal entries.
        rhs: The right-hand side.

    Returns:
        The solution as a list.

    References:
        [EQ-INV-PDE-001].

    """
    n = len(diag)
    if n == 1:
        return [rhs[0] / diag[0]]
    c: list[Any] = [0] * (n - 1)
    d: list[Any] = [0] * n
    den = diag[0]
    c[0] = off[0] / den
    d[0] = rhs[0] / den
    for i in range(1, n):
        den = diag[i] - off[i - 1] * c[i - 1]
        if i < n - 1:
            c[i] = off[i] / den
        d[i] = (rhs[i] - off[i - 1] * d[i - 1]) / den
    x: list[Any] = [0] * n
    x[n - 1] = d[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def _dot(a: Sequence[Any], b: Sequence[Any]) -> Any:
    """Return ``a'b`` in the number type of the entries (plain left-to-right sum).

    References:
        No mathematical equation beyond the inner product is evaluated.

    """
    total: Any = 0
    for x, y in zip(a, b, strict=True):
        total = total + x * y
    return total


class Diffusion1D:
    """Finite-volume model ``-(k u')' = q`` with a per-cell conductivity.

    The scheme is that of [EQ-INV-PDE-001] and [EQ-INV-PDE-002], written here
    independently of the library class: cell ``i`` has conductivity ``k_i``;
    an interior face ``f`` between cells ``f - 1`` and ``f`` has conductance
    ``c_f = 2 k_a k_b / ((k_a + k_b) h)``, a boundary face ``2 k / h``; with
    the jumps ``w_f = u_f - u_(f-1)`` (``u_(-1) = u_L``, ``u_n = u_R``) the
    residual of cell ``i`` is ``R_i = c_i w_i - c_(i+1) w_(i+1) - h q_i``. The
    parameter is ``x = log k`` (``log_parameter=True``) or ``k`` itself. Only
    ``+ - * /`` act on the numbers when ``log_parameter`` is false, so
    ``Fraction`` inputs give exact states, values and gradients.

    Attributes:
        n: Number of cells.
        h: Cell width.
        sensors: Sensor positions in the open interval.
        source: Cell-centre values ``q_i``.
        boundary: Dirichlet values ``(u_L, u_R)``.
        log_parameter: Whether the parameter is ``log k``.

    References:
        [EQ-INV-PDE-001], [EQ-INV-PDE-002], [REF-KAIPIO-SOMERSALO-2007].

    """

    def __init__(
        self,
        cells: int,
        sensors: Sequence[Any],
        source: Callable[[Any], Any] | Sequence[Any],
        *,
        boundary: tuple[Any, Any] = (0, 0),
        length: Any = 1.0,
        log_parameter: bool = True,
    ) -> None:
        """Store the geometry and precompute the sensor weights.

        Args:
            cells: Number of cells ``n >= 2``.
            sensors: Strictly interior sensor positions.
            source: ``q(s)`` evaluated at the cell centres, or the ``n`` values.
            boundary: Dirichlet values.
            length: Domain length (a ``Fraction`` for an exact model).
            log_parameter: ``True`` for ``x = log k``, ``False`` for ``x = k``.

        Raises:
            ValueError: On fewer than two cells or a sensor outside the domain.

        References:
            [EQ-INV-PDE-001].

        """
        if cells < 2:
            raise ValueError("cells must be at least 2")
        self.n = cells
        self.length = length
        self.h = length / cells
        half = Fraction(1, 2) if isinstance(length, Fraction) else 0.5
        self.centres = [(i + half) * self.h for i in range(cells)]
        if callable(source):
            self.source = [source(s) for s in self.centres]
        else:
            if len(source) != cells:
                raise ValueError("source must have one value per cell")
            self.source = list(source)
        self.boundary = boundary
        self.log_parameter = log_parameter
        self.sensors = list(sensors)
        nodes = [self.h * 0, *self.centres, length]
        self._obs: list[tuple[int, Any, int, Any]] = []
        for s in self.sensors:
            if not 0 < s < length:
                raise ValueError("sensors must lie inside the domain")
            m = min(max(bisect_right(nodes, s) - 1, 0), cells)
            t = (s - nodes[m]) / (nodes[m + 1] - nodes[m])
            self._obs.append((m - 1, 1 - t, m, t))
        self.offset = [
            (wa * boundary[0] if a == -1 else 0)
            + (wb * boundary[1] if b == cells else 0)
            for a, wa, b, wb in self._obs
        ]

    # -- parameter, faces, system ---------------------------------------

    def conductivity(self, m: Sequence[Any]) -> tuple[list[Any], list[Any]]:
        """Return ``k`` and ``dk/dm`` for the parameter ``m``.

        References:
            [EQ-INV-PDE-002].

        """
        if self.log_parameter:
            k = [math.exp(v) for v in m]
            return k, list(k)
        return list(m), [1] * len(m)

    def conductances(self, k: Sequence[Any]) -> list[Any]:
        """Return the face conductances ``c_0 .. c_n``.

        References:
            [EQ-INV-PDE-001], [EQ-INV-PDE-002].

        """
        h, n = self.h, self.n
        c = [2 * k[0] / h]
        for f in range(1, n):
            c.append(2 * k[f - 1] * k[f] / ((k[f - 1] + k[f]) * h))
        c.append(2 * k[n - 1] / h)
        return c

    def system(
        self, m: Sequence[Any]
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        """Return ``(c, off, diag, rhs)`` of ``K(m) u = f(m)``.

        References:
            [EQ-INV-PDE-001].

        """
        n = self.n
        k, _ = self.conductivity(m)
        c = self.conductances(k)
        diag = [c[i] + c[i + 1] for i in range(n)]
        off = [-c[i] for i in range(1, n)]
        rhs = [self.h * q for q in self.source]
        rhs[0] = rhs[0] + c[0] * self.boundary[0]
        rhs[n - 1] = rhs[n - 1] + c[n] * self.boundary[1]
        return c, off, diag, rhs

    def solve(self, m: Sequence[Any]) -> list[Any]:
        """Return the cell values ``u(m)`` by one tridiagonal solve.

        References:
            [EQ-INV-PDE-001].

        """
        _, off, diag, rhs = self.system(m)
        return thomas_solve(off, diag, rhs)

    # -- observation ----------------------------------------------------

    def observe(self, u: Sequence[Any]) -> list[Any]:
        """Return the sensor values ``C u + b`` (piecewise-linear interpolation).

        References:
            [EQ-INV-PDE-001].

        """
        n = self.n
        left, right = self.boundary

        def at(i: int) -> Any:
            """Return the extended profile ``u_(-1) = u_L``, ``u_n = u_R``.

            References:
                [EQ-INV-PDE-001].

            """
            return left if i == -1 else right if i == n else u[i]

        return [wa * at(a) + wb * at(b) for a, wa, b, wb in self._obs]

    def observe_transpose(self, w: Sequence[Any]) -> list[Any]:
        """Return ``C' w`` (the boundary offset is not part of ``C``).

        References:
            [EQ-INV-PDE-004].

        """
        out: list[Any] = [0] * self.n
        for (a, wa, b, wb), wj in zip(self._obs, w, strict=True):
            if 0 <= a < self.n:
                out[a] = out[a] + wa * wj
            if 0 <= b < self.n:
                out[b] = out[b] + wb * wj
        return out

    def value(self, m: Sequence[Any]) -> list[Any]:
        """Return the forward map ``G(m)`` at the sensors.

        References:
            [EQ-INV-PDE-001].

        """
        return self.observe(self.solve(m))

    # -- products of the residual R(u, m) = K(m) u - f(m) --------------------

    def residual(self, u: Sequence[Any], m: Sequence[Any]) -> list[Any]:
        """Return ``R(u, m) = K u - f`` as ``c_i w_i - c_(i+1) w_(i+1) - h q_i``.

        References:
            [EQ-INV-PDE-001].

        """
        n, c = self.n, self.conductances(self.conductivity(m)[0])
        w = self.jumps(u)
        return [
            c[i] * w[i] - c[i + 1] * w[i + 1] - self.h * self.source[i]
            for i in range(n)
        ]

    def jumps(self, u: Sequence[Any]) -> list[Any]:
        """Return the face jumps ``w_f = u_f - u_(f-1)`` for ``f = 0 .. n``.

        References:
            [EQ-INV-PDE-001].

        """
        ext = [self.boundary[0], *u, self.boundary[1]]
        return [ext[f + 1] - ext[f] for f in range(self.n + 1)]

    def _face_derivatives(self, k: Sequence[Any]) -> tuple[list[Any], list[Any]]:
        """Return ``dc_f/dk_(f-1)`` and ``dc_f/dk_f`` (index ``f = 0 .. n``).

        The boundary faces depend on one cell only (the other entry is zero).

        References:
            [EQ-INV-PDE-002].

        """
        h, n = self.h, self.n
        da: list[Any] = [0] * (n + 1)
        db: list[Any] = [0] * (n + 1)
        db[0] = 2 / h
        da[n] = 2 / h
        for f in range(1, n):
            s2 = (k[f - 1] + k[f]) ** 2
            da[f] = 2 * k[f] * k[f] / (s2 * h)
            db[f] = 2 * k[f - 1] * k[f - 1] / (s2 * h)
        return da, db

    def parameter_transpose_product(
        self, u: Sequence[Any], m: Sequence[Any], p: Sequence[Any]
    ) -> list[Any]:
        """Return ``R_m' p``: ``sum_f (dc_f/dm_j) w_f (p_f - p_(f-1))``.

        With ``p_(-1) = p_n = 0``. Derived here by summation by parts of
        ``p'R`` (see the ADR); the discrete adjoint is that of the residual
        actually solved.

        References:
            [EQ-INV-REDUCED-001], [EQ-INV-PDE-004].

        """
        n = self.n
        k, dk = self.conductivity(m)
        da, db = self._face_derivatives(k)
        w = self.jumps(u)
        out: list[Any] = [0] * n
        for f in range(n + 1):
            pf = p[f] if f < n else 0
            pm = p[f - 1] if f > 0 else 0
            g = w[f] * (pf - pm)
            if f >= 1:
                out[f - 1] = out[f - 1] + da[f] * dk[f - 1] * g
            if f <= n - 1:
                out[f] = out[f] + db[f] * dk[f] * g
        return out

    def parameter_product(
        self, u: Sequence[Any], m: Sequence[Any], dm: Sequence[Any]
    ) -> list[Any]:
        """Return ``R_m dm``: the change of the residual with the parameter.

        References:
            [EQ-INV-REDUCED-001].

        """
        n = self.n
        k, dk = self.conductivity(m)
        da, db = self._face_derivatives(k)
        w = self.jumps(u)
        dc = []
        for f in range(n + 1):
            value: Any = 0
            if f >= 1:
                value = value + da[f] * dk[f - 1] * dm[f - 1]
            if f <= n - 1:
                value = value + db[f] * dk[f] * dm[f]
            dc.append(value)
        return [dc[i] * w[i] - dc[i + 1] * w[i + 1] for i in range(n)]

    def state_product(self, m: Sequence[Any], v: Sequence[Any]) -> list[Any]:
        """Return ``R_u v = K v`` (``K`` is symmetric, so also ``K' v``).

        References:
            [EQ-INV-PDE-001].

        """
        n = self.n
        c = self.conductances(self.conductivity(m)[0])
        out = []
        for i in range(n):
            value = (c[i] + c[i + 1]) * v[i]
            if i > 0:
                value = value - c[i] * v[i - 1]
            if i < n - 1:
                value = value - c[i + 1] * v[i + 1]
            out.append(value)
        return out

    def residual_scale(self, u: Sequence[Any], m: Sequence[Any]) -> Any:
        """Return ``| |K||u| + |f| |_inf``, the backward-error scale of ``R``.

        References:
            [EQ-INV-REDUCED-002].

        """
        n = self.n
        c, _, _, rhs = self.system(m)
        best: Any = 0
        for i in range(n):
            value = (c[i] + c[i + 1]) * abs(u[i]) + abs(rhs[i])
            if i > 0:
                value = value + c[i] * abs(u[i - 1])
            if i < n - 1:
                value = value + c[i + 1] * abs(u[i + 1])
            if value > best:
                best = value
        return best

    def residual_model(self) -> ResidualModel:
        """Return the :class:`~uncertis.inverse.ResidualModel` of this model.

        The state is solved by one Thomas solve (``solve_state``); the adjoint
        and tangent solves refactor the tridiagonal matrix (``O(n)``).

        References:
            [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-002].

        """

        def solve_callback(
            u: Sequence[Any], m: Sequence[Any], rhs: Sequence[Any], transpose: bool
        ) -> list[Any]:
            """Return ``K^-1 rhs`` (``K`` is symmetric, so ``transpose`` is moot).

            References:
                [EQ-INV-REDUCED-001].

            """
            _, off, diag, _ = self.system(m)
            return thomas_solve(off, diag, rhs)

        return ResidualModel(
            state_size=self.n,
            parameter_size=self.n,
            residual=lambda u, m: self.residual(u, m),
            state_solve=solve_callback,
            state_product=lambda u, m, v, transpose: self.state_product(m, v),
            parameter_transpose_product=self.parameter_transpose_product,
            parameter_product=self.parameter_product,
            solve_state=lambda m, start: self.solve(m),
            residual_scale=self.residual_scale,
            name="finite-volume diffusion",
        )


# ---------------------------------------------------------------------------
# Prior, objective, reduced functional
# ---------------------------------------------------------------------------


class SmoothnessPrior:
    """Gaussian prior with precision ``P = alpha (beta h I + D'D / h)``.

    ``D`` is the ``(n - 1) x n`` first difference with unit spacing, so
    ``x'P x = alpha (beta h sum x_i^2 + h sum ((x_(i+1) - x_i)/h)^2)`` is the
    midpoint rule of the ``H^1`` energy ``alpha int (beta x^2 + x'^2) ds``:
    the prior has the same meaning on every mesh. ``P`` is symmetric positive
    definite and tridiagonal.

    Attributes:
        n: Number of parameters.
        h: Cell width.
        alpha: Prior strength.
        beta: Weight of the zeroth-order term.

    References:
        [EQ-INV-GOAL-001], [REF-KAIPIO-SOMERSALO-2007].

    """

    def __init__(self, n: int, h: Any, alpha: Any, beta: Any = 0.1) -> None:
        """Build the tridiagonal bands of ``P``.

        Args:
            n: Number of parameters ``>= 2``.
            h: Cell width.
            alpha: Strength ``> 0``.
            beta: Zeroth-order weight ``> 0``.

        Raises:
            ValueError: If a number is not positive or ``n < 2``.

        References:
            [EQ-INV-GOAL-001].

        """
        if n < 2 or not alpha > 0 or not beta > 0:
            raise ValueError("n >= 2, alpha > 0 and beta > 0 are required")
        self.n, self.h, self.alpha, self.beta = n, h, alpha, beta
        zero_order = alpha * beta * h
        stiff = alpha / h
        self.diag = [
            zero_order + (stiff if i in (0, n - 1) else 2 * stiff) for i in range(n)
        ]
        self.off = [-stiff] * (n - 1)

    def matvec(self, v: Sequence[Any]) -> list[Any]:
        """Return ``P v``.

        References:
            [EQ-INV-GOAL-001].

        """
        n = self.n
        out = []
        for i in range(n):
            value = self.diag[i] * v[i]
            if i > 0:
                value = value + self.off[i - 1] * v[i - 1]
            if i < n - 1:
                value = value + self.off[i] * v[i + 1]
            out.append(value)
        return out

    def solve(self, rhs: Sequence[Any]) -> list[Any]:
        """Return ``P^-1 rhs`` by the Thomas algorithm.

        References:
            [EQ-INV-GOAL-001].

        """
        return thomas_solve(self.off, self.diag, rhs)

    def dense(self) -> list[list[float]]:
        """Return ``P`` as a dense list of rows (small ``n`` only).

        References:
            [EQ-INV-GOAL-001].

        """
        n = self.n
        rows = [[0.0] * n for _ in range(n)]
        for i in range(n):
            rows[i][i] = float(self.diag[i])
            if i < n - 1:
                rows[i][i + 1] = rows[i + 1][i] = float(self.off[i])
        return rows

    def operator(self) -> CallbackOperator:
        """Return ``P`` as a library operator (a callback pair).

        References:
            [EQ-INV-GOAL-001].

        """
        return CallbackOperator(
            (self.n, self.n), self.matvec, self.matvec, name="smoothness precision"
        )

    def penalty_operator(self) -> VStackOperator:
        """Return ``L`` with ``L'L = P / alpha`` (for ``gauss_newton_krylov``).

        ``L = [sqrt(beta h) I; D / sqrt(h)]``, so ``lambda = sqrt(alpha)``
        gives ``lambda^2 ||L x||^2 / 2 = x'P x / 2``.

        References:
            [EQ-INV-GN-003].

        """
        n, h = self.n, float(self.h)
        return VStackOperator(
            [
                ScaledOperator(IdentityOperator(n), math.sqrt(float(self.beta) * h)),
                ScaledOperator(
                    FirstDifferenceOperator(n, spacing=1.0, boundary="none"),
                    1.0 / math.sqrt(h),
                ),
            ]
        )

    def quad(self, v: Sequence[Any]) -> Any:
        """Return ``v'P v``.

        References:
            [EQ-INV-GOAL-001].

        """
        return _dot(v, self.matvec(v))


def misfit_state_objective(
    model: Diffusion1D,
    data: Sequence[Any],
    sigma: Sequence[Any],
    prior: SmoothnessPrior,
    mean: Sequence[Any],
) -> StateObjective:
    """Return ``Q(u, m) = 1/2 |(C u + b - y)/sigma|^2 + 1/2 (m - m0)'P(m - m0)``.

    This is the negative log posterior (up to a constant) of the Gaussian
    problem; ``Q_u = C'(r / sigma^2)`` and ``Q_m = P (m - m0)``.

    References:
        [EQ-INV-REDUCED-001], [EQ-INV-GOAL-001].

    """
    weights = [1 / (s * s) for s in sigma]

    def value(u: Sequence[Any], m: Sequence[Any]) -> Any:
        """Return ``Q(u, m)``.

        References:
            [EQ-INV-REDUCED-001].

        """
        r = [a - b for a, b in zip(model.observe(u), data, strict=True)]
        d = [a - b for a, b in zip(m, mean, strict=True)]
        return (_dot(weights, [x * x for x in r]) + prior.quad(d)) / 2

    def state_gradient(u: Sequence[Any], m: Sequence[Any]) -> list[Any]:
        """Return ``Q_u``.

        References:
            [EQ-INV-REDUCED-001].

        """
        r = [a - b for a, b in zip(model.observe(u), data, strict=True)]
        return model.observe_transpose([w * x for w, x in zip(weights, r, strict=True)])

    def parameter_gradient(u: Sequence[Any], m: Sequence[Any]) -> list[Any]:
        """Return ``Q_m = P (m - m0)``.

        References:
            [EQ-INV-REDUCED-001].

        """
        return prior.matvec([a - b for a, b in zip(m, mean, strict=True)])

    return StateObjective(value, state_gradient, parameter_gradient, model.n)


def reduced_functional(
    model: Diffusion1D,
    data: Sequence[Any],
    sigma: Sequence[Any],
    prior: SmoothnessPrior,
    mean: Sequence[Any],
    **options: Any,
) -> ReducedFunctional:
    """Return the :class:`~uncertis.inverse.ReducedFunctional` of the MAP objective.

    References:
        [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-002].

    """
    return ReducedFunctional(
        model.residual_model(),
        misfit_state_objective(model, data, sigma, prior, mean),
        **options,
    )


def library_model(model: Diffusion1D) -> EllipticDiffusion1D:
    """Return the library model with the same mesh, sensors, source and boundary.

    References:
        [EQ-INV-PDE-001], [EQ-INV-PDE-002].

    """
    return EllipticDiffusion1D(
        model.n,
        sensors=[float(s) for s in model.sensors],
        length=float(model.length),
        source=[float(q) for q in model.source],
        boundary=(float(model.boundary[0]), float(model.boundary[1])),
    )


# ---------------------------------------------------------------------------
# Synthetic experiment
# ---------------------------------------------------------------------------

SOURCE = "q(s) = 10 + 4 s"
TRUTH = "x(s) = 0.5 sin(2 pi s) + 0.3 cos(5 pi s)"
ROLES = ("train", "validation", "test")


def source_term(s: float) -> float:
    """Return the source ``q(s) = 10 + 4 s`` (units of ``k u'' ``).

    References:
        [EQ-INV-PDE-001].

    """
    return 10.0 + 4.0 * s


def true_log_conductivity(s: float) -> float:
    """Return the true log-conductivity ``0.5 sin(2 pi s) + 0.3 cos(5 pi s)``.

    A smooth synthetic field with one full period and a faster component;
    ``k = exp(x)`` lies in about ``[0.4, 2.3]``.

    References:
        [EQ-INV-PDE-002].

    """
    return 0.5 * math.sin(2.0 * math.pi * s) + 0.3 * math.cos(5.0 * math.pi * s)


def sensor_positions(count: int) -> list[float]:
    """Return ``count`` equispaced sensor positions ``(j + 1/2) / count``.

    References:
        [EQ-INV-PDE-001].

    """
    return [(j + 0.5) / count for j in range(count)]


def sensor_roles(count: int) -> list[str]:
    """Return the role of each sensor: ``j % 6 == 2`` validation, ``5`` test.

    The roles are interleaved so that each role covers the whole domain. The
    count must be a multiple of six; two thirds of the sensors train, one sixth
    validate and one sixth test.

    References:
        No mathematical equation is evaluated.

    """
    if count % 6:
        raise ValueError("the number of sensors must be a multiple of six")
    return [
        "validation" if j % 6 == 2 else "test" if j % 6 == 5 else "train"
        for j in range(count)
    ]


def noise_stream(*path: int | str) -> RandomStream:
    """Return the noise stream ``root -> "noise" -> path`` (a separate seeded stream).

    References:
        [REF-STEELE-LEA-FLOOD-2014].

    """
    return RandomStream(ROOT_SEED).child("noise", *path)


def noise_vector(stream: RandomStream, count: int, sigma: float) -> Vec:
    """Return ``count`` independent ``N(0, sigma^2)`` draws from ``stream``.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998].

    """
    rng = stream.generator()
    return [rng.gauss(0.0, sigma) for _ in range(count)]


def cell_average(values: Sequence[float], coarse: int) -> Vec:
    """Return the averages of ``values`` over ``coarse`` equal groups of cells.

    References:
        No mathematical equation beyond the arithmetic mean is evaluated.

    """
    ratio = len(values) // coarse
    if ratio * coarse != len(values):
        raise ValueError("the fine mesh must be a multiple of the coarse mesh")
    return [
        math.fsum(values[i * ratio : (i + 1) * ratio]) / ratio for i in range(coarse)
    ]


def goal_vectors(n: int, goals: int = 4) -> list[Vec]:
    """Return the goals ``c_k``: the mean of the parameter over ``goals`` equal blocks.

    ``n`` must be a multiple of ``goals``.

    References:
        [EQ-INV-GOAL-001].

    """
    size = n // goals
    if size * goals != n:
        raise ValueError("n must be a multiple of the number of goals")
    return [
        [1.0 / size if k * size <= i < (k + 1) * size else 0.0 for i in range(n)]
        for k in range(goals)
    ]


class Experiment:
    """One synthetic experiment: truth on a fine mesh, data at all sensors.

    Attributes:
        n: Cells of the inversion mesh.
        n_fine: Cells of the mesh that generates the truth.
        sigma: Noise standard deviation (one value for every sensor).
        sensors: All sensor positions.
        roles: Role of each sensor.
        fine: The fine model.
        x_fine: True log-conductivity on the fine cells (midpoint samples).
        x_coarse: Cell averages of ``x_fine`` on the inversion mesh.
        clean_fine: ``G_fine(x_fine)`` at all sensors (the noise-free data).
        clean_coarse: ``G_n(x_coarse)`` at all sensors (the exact-discrete data).

    References:
        [EQ-INV-PDE-001], [REF-KAIPIO-SOMERSALO-2007].

    """

    def __init__(self, n: int, n_fine: int, sensor_count: int, sigma: float) -> None:
        """Build the truth and the noise-free data of both kinds.

        Args:
            n: Inversion cells.
            n_fine: Truth cells (a multiple of ``n``, larger than ``n``).
            sensor_count: Number of sensors (a multiple of six).
            sigma: Noise standard deviation.

        References:
            [EQ-INV-PDE-001].

        """
        self.n, self.n_fine, self.sigma = n, n_fine, sigma
        self.sensors = sensor_positions(sensor_count)
        self.roles = sensor_roles(sensor_count)
        self.fine = Diffusion1D(n_fine, self.sensors, source_term)
        self.x_fine = [true_log_conductivity(s) for s in self.fine.centres]
        self.x_coarse = cell_average(self.x_fine, n)
        self.clean_fine = self.fine.value(self.x_fine)
        self.coarse = Diffusion1D(n, self.sensors, source_term)
        self.clean_coarse = self.coarse.value(self.x_coarse)
        self.goals = goal_vectors(n)
        self.goal_truth = [_dot(c, self.x_coarse) for c in self.goals]

    def indices(self, role: str) -> list[int]:
        """Return the sensor indices with the given role.

        References:
            No mathematical equation is evaluated.

        """
        return [j for j, r in enumerate(self.roles) if r == role]

    def model(self, role: str, n: int | None = None) -> Diffusion1D:
        """Return the model restricted to the sensors of ``role`` (mesh ``n``).

        References:
            [EQ-INV-PDE-001].

        """
        cells = self.n if n is None else n
        return Diffusion1D(
            cells, [self.sensors[j] for j in self.indices(role)], source_term
        )

    def data(self, role: str, kind: str, stream: RandomStream | None) -> Vec:
        """Return the data of ``role``.

        Args:
            role: ``"train"``, ``"validation"`` or ``"test"``.
            kind: ``"fine"`` (truth from the fine mesh) or ``"discrete"``
                (the exact-discrete data of the inversion mesh).
            stream: Noise stream, or ``None`` for noise-free data. The draw
                has one value per sensor and role, so the roles are
                independent.

        References:
            [EQ-INV-PDE-001].

        """
        clean = self.clean_fine if kind == "fine" else self.clean_coarse
        noise = (
            [0.0] * len(clean)
            if stream is None
            else noise_vector(stream, len(clean), self.sigma)
        )
        return [clean[j] + noise[j] for j in self.indices(role)]


def rms_in_sigma(residual: Sequence[float], sigma: float) -> float:
    """Return the root mean square of ``residual / sigma``.

    References:
        No mathematical equation beyond the root mean square is evaluated.

    """
    return math.sqrt(math.fsum((r / sigma) ** 2 for r in residual) / len(residual))


def norm2(v: Sequence[float]) -> float:
    """Return the Euclidean norm.

    References:
        No mathematical equation beyond the Euclidean norm is evaluated.

    """
    return math.sqrt(math.fsum(x * x for x in v))


def finite_or_none(value: float) -> float | None:
    """Return ``value`` or ``None`` when it is not finite (strict JSON).

    References:
        No mathematical equation is evaluated.

    """
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------------------
# Three routes to the MAP point
# ---------------------------------------------------------------------------


def reduced_record(rf: ReducedFunctional, x: Sequence[float]) -> dict[str, Any]:
    """Return the common evidence at ``x``: value, gradient norm and residuals.

    The value and the gradient come from the reduced adjoint functional for
    every route, so the routes are compared by one objective and one gradient.

    References:
        [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-002].

    """
    r = rf.gradient(x)
    return {
        "objective": float(r.value),
        "gradient_norm": norm2(r.gradient),
        "state_residual_norm": finite_or_none(float(r.state_residual_norm or 0.0)),
        "adjoint_residual": finite_or_none(float(r.adjoint_residual or 0.0)),
        "status": r.status,
    }


def map_krylov(
    exp_model: Diffusion1D,
    data: Sequence[float],
    sigma: float,
    prior: SmoothnessPrior,
    mean: Sequence[float],
    *,
    max_iterations: int = 60,
    gradient_tolerance: float = 1e-10,
    inner_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Return the MAP point by matrix-free Gauss-Newton-Krylov (library solver).

    The forward model is the library model; the penalty is ``lambda L`` with
    ``lambda = sqrt(alpha)`` and ``L'L = P / alpha``. The solver is
    :func:`uncertis.inverse.gauss_newton_krylov` (LSQR on the stacked
    linearization); no Jacobian and no Hessian is formed.

    References:
        [EQ-INV-GN-003], [EQ-INV-GN-004], [REF-NOCEDAL-WRIGHT-2006].

    """
    lib = library_model(exp_model)
    result = gauss_newton_krylov(
        lib,
        list(data),
        noise=DiagonalCovariance([sigma * sigma] * len(data)),
        regularization=math.sqrt(float(prior.alpha)),
        penalty=prior.penalty_operator(),
        reference=list(mean),
        initial=[0.0] * exp_model.n,
        max_iterations=max_iterations,
        gradient_tolerance=gradient_tolerance,
        inner_tolerance=inner_tolerance,
        inner_solver="lsqr",
    )
    counts = lib.counts
    trials = sum(len(h.rejected_objectives) for h in result.history)
    return {
        "x": list(result.estimate),
        "stop_reason": result.stop_reason,
        "converged": result.converged,
        "iterations": result.iterations,
        "inner_iterations": result.total_inner_iterations,
        "rejected_trials": trials,
        "forward_solves": counts.forward,
        "tangent_solves": counts.tangent,
        "adjoint_solves": counts.adjoint,
        "history": [
            {
                "iteration": h.iteration,
                "objective": h.objective,
                "misfit": h.misfit,
                "penalty": h.penalty,
                "gradient_norm": h.gradient_norm,
                "step_length": finite_or_none(h.step_length),
                "inner_iterations": h.inner_iterations,
            }
            for h in result.history
        ],
    }


def dense_jacobian(lib: EllipticDiffusion1D, x: Sequence[float]) -> list[Vec]:
    """Return the dense Jacobian ``J(x)`` (``m`` rows) from ``m`` adjoint products.

    A dense array of ``m n`` numbers; the matrix-free routes never form it.

    References:
        [EQ-INV-PDE-004].

    """
    m = lib.output_dimension
    return [
        list(lib.vjp(x, [1.0 if j == k else 0.0 for j in range(m)])) for k in range(m)
    ]


def dense_hessian(
    rows: Sequence[Sequence[float]], sigma: float, prior: SmoothnessPrior
) -> list[Vec]:
    """Return the dense Gauss-Newton Hessian ``J'J / sigma^2 + P``.

    References:
        [EQ-INV-GOAL-001].

    """
    n = prior.n
    h = prior.dense()
    inv = 1.0 / (sigma * sigma)
    for row in rows:
        for i in range(n):
            ri = row[i] * inv
            if ri != 0.0:
                hi = h[i]
                for j in range(n):
                    hi[j] += ri * row[j]
    return h


def map_dense(
    exp_model: Diffusion1D,
    data: Sequence[float],
    sigma: float,
    prior: SmoothnessPrior,
    mean: Sequence[float],
    *,
    max_iterations: int = 200,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Return the MAP point by Gauss-Newton with a dense Jacobian and Cholesky.

    Each step forms ``J`` (``m`` adjoint products), the dense Hessian
    ``J'J / sigma^2 + P`` and solves with a dense Cholesky factor; a
    backtracking Armijo search on the objective follows. Only
    :func:`uncertis.numerics.linalg.cholesky` and ``cholesky_solve`` are reused.

    References:
        [EQ-INV-GOAL-001], [REF-NOCEDAL-WRIGHT-2006].

    """
    lib = library_model(exp_model)
    n = exp_model.n
    inv = 1.0 / (sigma * sigma)

    def phi(x: Sequence[float]) -> float:
        """Return the objective at ``x``.

        References:
            [EQ-INV-REDUCED-001].

        """
        r = [a - b for a, b in zip(lib.value(x), data, strict=True)]
        d = [a - b for a, b in zip(x, mean, strict=True)]
        return 0.5 * (inv * math.fsum(v * v for v in r) + float(prior.quad(d)))

    x = [0.0] * n
    value = phi(x)
    history = []
    g0 = math.nan
    reason = "max_iterations"
    iterations = 0
    for _ in range(max_iterations + 1):
        r = [a - b for a, b in zip(lib.value(x), data, strict=True)]
        rows = dense_jacobian(lib, x)
        d = [a - b for a, b in zip(x, mean, strict=True)]
        pd = prior.matvec(d)
        grad = [
            math.fsum(rows[k][i] * r[k] for k in range(len(rows))) * inv + pd[i]
            for i in range(n)
        ]
        gnorm = norm2(grad)
        if math.isnan(g0):
            g0 = gnorm
        history.append(
            {"iteration": iterations, "objective": value, "gradient_norm": gnorm}
        )
        if gnorm <= tolerance * max(1.0, g0):
            reason = "gradient"
            break
        if iterations == max_iterations:
            break
        step = _chol_solve(_chol(dense_hessian(rows, sigma, prior)), [-g for g in grad])
        slope = _dot(grad, step)
        t = 1.0
        for _ in range(30):
            trial = [a + t * b for a, b in zip(x, step, strict=True)]
            new = phi(trial)
            if new <= value + 1e-4 * t * slope + 4 * 2.2e-16 * abs(value):
                break
            t *= 0.5
        else:
            reason = "line_search_failure"
            break
        moved = max(abs(a - b) for a, b in zip(trial, x, strict=True))
        if moved <= 1e-12 * (1.0 + max(abs(v) for v in x)):
            # The accepted step changes nothing at the rounding level: the
            # gradient cannot fall further (its floor is set by the rounding
            # of the residual), so the iteration has converged as far as it can.
            reason = "step"
            break
        x, value = trial, new
        iterations += 1
    return {
        "x": x,
        "stop_reason": reason,
        "converged": reason in ("gradient", "step"),
        "iterations": iterations,
        "adjoint_solves": lib.counts.adjoint,
        "history": history,
    }


def map_lbfgs(
    rf: ReducedFunctional,
    *,
    max_iterations: int = 4000,
    gradient_tolerance: float = 1e-8,
    memory: int = 30,
) -> dict[str, Any]:
    """Return the MAP point by L-BFGS on the reduced adjoint functional.

    Value and gradient come from :class:`uncertis.inverse.ReducedFunctional`
    (one state solve and one adjoint solve per point); a refused state counts
    as a failed evaluation and shortens the step.

    References:
        [EQ-INV-REDUCED-001], [REF-NOCEDAL-WRIGHT-2006].

    """
    failures = 0
    trace: list[float] = []

    def value(x: Sequence[float]) -> float:
        """Return ``J(x)`` or raise ``ValueError`` for a refused evaluation.

        References:
            [EQ-INV-REDUCED-001].

        """
        nonlocal failures
        try:
            v = float(rf.value(x))
        except (RuntimeError, ArithmeticError, OverflowError) as error:
            failures += 1
            raise ValueError(str(error)) from error
        if not math.isfinite(v):
            failures += 1
            raise ValueError("nonfinite objective")
        trace.append(v)
        return v

    def gradient(x: Sequence[float]) -> Vec:
        """Return the adjoint gradient at ``x``.

        References:
            [EQ-INV-REDUCED-001].

        """
        return [float(g) for g in rf.gradient(x).gradient]

    result = minimize_lbfgs(
        value,
        gradient,
        [0.0] * rf.model.parameter_size,
        memory=memory,
        gradient_tolerance=gradient_tolerance,
        max_iterations=max_iterations,
    )
    counts = rf.counts
    return {
        "x": list(result.x),
        "stop_reason": result.stop_reason,
        "converged": result.converged,
        "iterations": result.iterations,
        "function_evaluations": result.function_evaluations,
        "gradient_evaluations": result.gradient_evaluations,
        "failed_evaluations": failures,
        "state_solves": counts.state_solves,
        "adjoint_solves": counts.adjoint_solves,
        "cache_hits": counts.cache_hits,
        "trace": trace,
    }


def decimate(values: Sequence[float], limit: int = 60) -> list[float]:
    """Return at most about ``limit`` values: the first, evenly spaced ones and the last.

    References:
        No mathematical equation is evaluated.

    """
    if len(values) <= limit:
        return list(values)
    step = (len(values) - 1) / (limit - 1)
    return [values[round(i * step)] for i in range(limit)]


# ---------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------

PROFILES: dict[str, dict[str, Any]] = {
    "full": {
        "n": 32,
        "n_fine": 512,
        "sensors": 24,
        "sigma": 0.01,
        "alphas": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
        "forward_meshes": [8, 16, 32, 64, 128, 256, 512],
        "forward_reference": 2048,
        "map_meshes": [16, 32, 64, 128],
        "taylor_meshes": [32, 128],
        "memory_meshes": [32, 64, 128, 256],
        "replicates": 30,
        "tiny": 8,
    },
    "reduced": {
        "n": 16,
        "n_fine": 64,
        "sensors": 12,
        "sigma": 0.01,
        "alphas": [1e-3, 1e-2, 1e-1, 1.0],
        "forward_meshes": [8, 16, 32, 64],
        "forward_reference": 256,
        "map_meshes": [8, 16],
        "taylor_meshes": [16],
        "memory_meshes": [64],
        "replicates": 0,
        "tiny": 8,
    },
}


def verify_exact_discrete() -> dict[str, Any]:
    """Return the exact (``Fraction``) state, value and adjoint gradient of a tiny case.

    Three cells with conductivities ``(1, 2, 3/2)`` (parameter ``k`` itself),
    two sensors, ``q = 1`` on every cell, ``sigma = 1/10``, prior mean ``1``
    and ``P`` with ``alpha = 1/2``, ``beta = 1/10``. Every number is a rational
    produced by ``+ - * /`` only.

    References:
        [EQ-INV-REDUCED-001], [EQ-INV-PDE-001].

    """
    one = Fraction(1)
    model = Diffusion1D(
        3, [Fraction(1, 3), Fraction(5, 6)], [one] * 3, length=one, log_parameter=False
    )
    prior = SmoothnessPrior(3, model.h, Fraction(1, 2), Fraction(1, 10))
    data = [Fraction(1, 10), Fraction(1, 7)]
    sigma = [Fraction(1, 10)] * 2
    mean = [one] * 3
    rf = reduced_functional(model, data, sigma, prior, mean)
    m = [one, Fraction(2), Fraction(3, 2)]
    record = rf.gradient(m)
    return {
        "conductivity": [str(v) for v in m],
        "state": [str(v) for v in record.state],
        "value": str(record.value),
        "gradient": [str(v) for v in record.gradient],
        "adjoint": [str(v) for v in record.adjoint],
        "status": record.status,
        "exact_types": all(isinstance(v, Fraction) for v in record.gradient),
    }


def study_forward_consistency(profile: dict[str, Any]) -> dict[str, Any]:
    """Compare the own model and the library model (state, adjoint gradient, dot test).

    References:
        [EQ-INV-PDE-004], [EQ-INV-REDUCED-001].

    """
    out = []
    for n in profile["taylor_meshes"] + [profile["tiny"]]:
        model = Diffusion1D(n, sensor_positions(profile["sensors"]), source_term)
        lib = library_model(model)
        x = [true_log_conductivity(s) for s in model.centres]
        g1, g2 = model.value(x), lib.value(x)
        data = [a + 0.003 for a in g1]
        sigma = [profile["sigma"]] * len(data)
        prior = SmoothnessPrior(n, model.h, 0.01)
        rf = reduced_functional(model, data, sigma, prior, [0.0] * n)
        rec = rf.gradient(x)
        lg = ForwardMapFunctional(lib, data, sigma).gradient(x).gradient
        pg = prior.matvec(x)
        ref = [a + b for a, b in zip(lg, pg, strict=True)]
        scale = max(abs(v) for v in ref)
        out.append(
            {
                "cells": n,
                "forward_max_abs_difference": max(
                    abs(a - b) for a, b in zip(g1, g2, strict=True)
                ),
                "gradient_max_rel_difference": max(
                    abs(a - b) for a, b in zip(rec.gradient, ref, strict=True)
                )
                / scale,
            }
        )
    return {"against_library_model": out}


def study_mesh_refinement(profile: dict[str, Any]) -> dict[str, Any]:
    """Return the forward-map error of a fixed smooth field under mesh refinement.

    The field is sampled at the cell centres of every mesh; the error is the
    maximum over sensors against the reference mesh, in units of the noise
    level, and the observed order is ``log2`` of the ratio of successive
    differences ``|G_n - G_2n|``.

    References:
        [EQ-INV-PDE-001], [REF-KAIPIO-SOMERSALO-2007].

    """
    sensors = sensor_positions(profile["sensors"])

    def solve(n: int) -> Vec:
        """Return ``G_n`` of the sampled truth.

        References:
            [EQ-INV-PDE-001].

        """
        model = Diffusion1D(n, sensors, source_term)
        return [
            float(v)
            for v in model.value([true_log_conductivity(s) for s in model.centres])
        ]

    ref = solve(profile["forward_reference"])
    meshes = profile["forward_meshes"]
    profiles = [solve(n) for n in meshes]
    diffs: list[float] = [math.nan]
    for i in range(1, len(meshes)):
        diffs.append(
            max(abs(a - b) for a, b in zip(profiles[i], profiles[i - 1], strict=True))
        )
    rows = []
    for i, n in enumerate(meshes):
        err = max(abs(a - b) for a, b in zip(profiles[i], ref, strict=True))
        order = (
            math.log2(diffs[i - 1] / diffs[i]) if i >= 2 and diffs[i] > 0 else math.nan
        )
        rows.append(
            {
                "cells": n,
                "max_error_to_reference": err,
                "error_in_noise_units": err / profile["sigma"],
                "difference_to_previous_mesh": finite_or_none(diffs[i]),
                "observed_order": finite_or_none(order),
            }
        )
    return {"reference_cells": profile["forward_reference"], "rows": rows}


def study_taylor(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Run the Taylor test of the reduced functional on several meshes and directions.

    References:
        [EQ-INV-REDUCED-003].

    """
    out = []
    for n in profile["taylor_meshes"]:
        model = Diffusion1D(n, sensor_positions(profile["sensors"]), source_term)
        data = [
            a + 0.002
            for a in model.value([true_log_conductivity(s) for s in model.centres])
        ]
        rf = reduced_functional(
            model,
            data,
            [profile["sigma"]] * len(data),
            SmoothnessPrior(n, model.h, 0.01),
            [0.0] * n,
        )
        directions = []
        for d in range(3):
            rng = RandomStream(ROOT_SEED).child("taylor", n, d).generator()
            point = [0.3 * rng.gauss(0, 1) for _ in range(n)]
            direction = [rng.gauss(0, 1) for _ in range(n)]
            t = taylor_test(rf, point, direction, step=0.5, levels=12)
            directions.append(
                {
                    "outcome": t.outcome,
                    "passed": t.passed,
                    "mean_slope": finite_or_none(t.slope),
                    "window_points": t.window_points,
                    "window": list(t.window) if t.window else None,
                }
            )
        c = rf.counts
        out.append(
            {
                "cells": n,
                "directions": directions,
                "state_solves": c.state_solves,
                "adjoint_solves": c.adjoint_solves,
            }
        )
    return out


def study_routes(
    exp: Experiment, alpha: float, data: Sequence[float]
) -> dict[str, Any]:
    """Compare dense, matrix-free and reduced-adjoint L-BFGS routes to the MAP point.

    References:
        [EQ-INV-REDUCED-001], [EQ-INV-GN-003].

    """
    model = exp.model("train")
    sigma = exp.sigma
    prior = SmoothnessPrior(exp.n, model.h, alpha)
    mean = [0.0] * exp.n
    rf = reduced_functional(model, data, [sigma] * len(data), prior, mean)
    t0 = time.perf_counter()
    dense = map_dense(model, data, sigma, prior, mean)
    t1 = time.perf_counter()
    krylov = map_krylov(model, data, sigma, prior, mean)
    t2 = time.perf_counter()
    lbfgs = map_lbfgs(rf)
    t3 = time.perf_counter()
    routes = {
        "dense_gauss_newton": dense,
        "gauss_newton_krylov": krylov,
        "lbfgs_reduced_adjoint": lbfgs,
    }
    evidence = {}
    for name, r in routes.items():
        evidence[name] = reduced_record(rf, r["x"])
    ref = dense["x"]
    summary = {}
    for name, r in routes.items():
        summary[name] = {
            "stop_reason": r["stop_reason"],
            "converged": r["converged"],
            "iterations": r["iterations"],
            "max_abs_difference_to_dense": max(
                abs(a - b) for a, b in zip(r["x"], ref, strict=True)
            ),
            **evidence[name],
        }
    summary["dense_gauss_newton"]["adjoint_products"] = dense["adjoint_solves"]
    summary["gauss_newton_krylov"].update(
        {
            k: krylov[k]
            for k in (
                "inner_iterations",
                "rejected_trials",
                "forward_solves",
                "tangent_solves",
                "adjoint_solves",
            )
        }
    )
    summary["lbfgs_reduced_adjoint"].update(
        {
            k: lbfgs[k]
            for k in (
                "function_evaluations",
                "gradient_evaluations",
                "failed_evaluations",
                "state_solves",
                "adjoint_solves",
                "cache_hits",
            )
        }
    )
    weak = alpha * float(prior.beta) * float(prior.h)
    return {
        "alpha": alpha,
        "routes": summary,
        "smallest_prior_eigenvalue_lower_bound": weak,
        "history_gauss_newton_krylov": krylov["history"],
        "history_dense_gauss_newton": dense["history"],
        "history_lbfgs_objective": decimate(lbfgs["trace"]),
        "wall_seconds": {"dense": t1 - t0, "krylov": t2 - t1, "lbfgs": t3 - t2},
        "x_krylov": krylov["x"],
    }


def fit_and_score(
    train_model: Diffusion1D,
    validation_model: Diffusion1D,
    sigma: float,
    alpha: float,
    train: Sequence[float],
    validation: Sequence[float],
) -> dict[str, Any]:
    """Fit on the training data and score on the validation data only.

    The arguments are the models of the training and validation sensors and
    their data; the truth, the test sensors and the test data are not
    reachable from here.

    References:
        [EQ-INV-GN-003].

    """
    model = train_model
    prior = SmoothnessPrior(model.n, model.h, alpha)
    fit = map_krylov(model, train, sigma, prior, [0.0] * model.n)
    pred = validation_model.value(fit["x"])
    train_pred = model.value(fit["x"])
    return {
        "alpha": alpha,
        "x": fit["x"],
        "stop_reason": fit["stop_reason"],
        "train_rms": rms_in_sigma(
            [a - b for a, b in zip(train_pred, train, strict=True)], sigma
        ),
        "validation_rms": rms_in_sigma(
            [a - b for a, b in zip(pred, validation, strict=True)], sigma
        ),
    }


def select_prior_strength(
    train_model: Diffusion1D,
    validation_model: Diffusion1D,
    sigma: float,
    alphas: Sequence[float],
    train: Sequence[float],
    validation: Sequence[float],
) -> dict[str, Any]:
    """Choose ``alpha`` by the smallest validation misfit (first minimum wins).

    Only the training and validation models and data enter (no experiment
    object, hence no truth and no test sensors). The fitted points are returned
    under ``fits`` so that the caller can add diagnostics outside.

    References:
        [EQ-INV-GN-003].

    """
    rows = []
    fits = []
    for a in alphas:
        r = fit_and_score(train_model, validation_model, sigma, a, train, validation)
        fits.append(r["x"])
        rows.append(
            {
                "alpha": a,
                "train_rms_sigma": r["train_rms"],
                "validation_rms_sigma": r["validation_rms"],
                "stop_reason": r["stop_reason"],
            }
        )
    best = min(range(len(rows)), key=lambda i: rows[i]["validation_rms_sigma"])
    return {
        "rows": rows,
        "selected_alpha": rows[best]["alpha"],
        "selected_index": best,
        "fits": fits,
    }


def goal_report(
    exp: Experiment,
    x: Sequence[float],
    alpha: float,
    sensor_model: Diffusion1D | None = None,
) -> list[dict[str, Any]]:
    """Return posterior statistics of the four block averages at ``x``.

    The Gauss-Newton Hessian is ``J'J/sigma^2 + P`` with the Jacobian at ``x``
    of the sensor model (default: the training sensors); the variance is the
    Gauss-Newton Laplace approximation (``forward_model="linearized"``). The
    conjugate-gradient result is compared with a dense Cholesky solve.

    References:
        [EQ-INV-GOAL-001], [EQ-INV-GOAL-002].

    """
    model = sensor_model or exp.model("train")
    lib = library_model(model)
    prior = SmoothnessPrior(model.n, model.h, alpha)
    jac = CallbackOperator(
        (lib.output_dimension, model.n),
        lambda v: lib.jvp(x, v),
        lambda w: lib.vjp(x, w),
        name="Jacobian",
    )
    hessian = GaussNewtonOperator(
        jac,
        noise=DiagonalCovariance([exp.sigma**2] * lib.output_dimension),
        prior_precision=prior.operator(),
    )
    lower = _chol(dense_hessian(dense_jacobian(lib, x), exp.sigma, prior))
    out = []
    for c, truth in zip(goal_vectors(model.n), exp.goal_truth, strict=True):
        r = goal_posterior_covariance(hessian, c, tolerance=1e-12)
        dense_var = _dot(c, _chol_solve(lower, c))
        prior_var = _dot(c, prior.solve(c))
        est = _dot(c, x)
        out.append(
            {
                "estimate": est,
                "truth": truth,
                "error": est - truth,
                "posterior_variance": r.variance,
                "posterior_sd": math.sqrt(r.variance),
                "dense_variance": dense_var,
                "relative_difference_to_dense": abs(r.variance - dense_var) / dense_var,
                "prior_sd": math.sqrt(prior_var),
                "variance_ratio_posterior_to_prior": r.variance / prior_var,
                "z": (est - truth) / math.sqrt(r.variance),
                "status": r.status,
                "iterations": r.iterations,
                "error_bound": finite_or_none(r.error_bound),
                "jacobian_products": [
                    r.jacobian_counts.forward,
                    r.jacobian_counts.transpose,
                ],
                "label": r.label,
            }
        )
    return out


def information_spectrum(
    lib: EllipticDiffusion1D, x: Sequence[float], sigma: float, prior: SmoothnessPrior
) -> dict[str, Any]:
    """Return the nonzero spectrum of ``P^-1/2 J' J P^-1/2 / sigma^2``.

    The nonzero eigenvalues equal those of the ``m x m`` matrix
    ``J P^-1 J' / sigma^2`` (one ``P`` solve per sensor). Values above one
    are directions that the data inform more than the prior does. Also
    returns the singular values of ``J / sigma`` (data only).

    References:
        [EQ-INV-GOAL-001], [REF-BUI-THANH-ETAL-2013].

    """
    rows = dense_jacobian(lib, x)
    solved = [prior.solve(row) for row in rows]
    m = len(rows)
    s2 = sigma * sigma
    mat = [[_dot(rows[a], solved[b]) / s2 for b in range(m)] for a in range(m)]
    mat = [[0.5 * (mat[a][b] + mat[b][a]) for b in range(m)] for a in range(m)]
    values = sorted(_eig(mat)[0], reverse=True)
    gram = [[_dot(rows[a], rows[b]) / s2 for b in range(m)] for a in range(m)]
    gram = [[0.5 * (gram[a][b] + gram[b][a]) for b in range(m)] for a in range(m)]
    data_only = sorted((math.sqrt(max(v, 0.0)) for v in _eig(gram)[0]), reverse=True)
    return {
        "prior_preconditioned_eigenvalues": values,
        "count_above_one": sum(1 for v in values if v > 1.0),
        "count_above_0_1": sum(1 for v in values if v > 0.1),
        "data_only_singular_values": data_only,
        "data_only_condition_of_nonzero_part": data_only[0]
        / max(data_only[-1], 1e-300),
        "sensors": m,
        "parameters": prior.n,
    }


def study_decomposition(exp: Experiment, alpha: float) -> dict[str, Any]:
    """Separate prior bias, measurement noise and model discrepancy.

    Four data sets on the training sensors, each fitted with the same prior
    strength: the exact-discrete data (generated by the inversion model) and
    the fine-mesh data (no inverse crime), each without and with noise. The
    noise-free exact-discrete fit measures the prior bias alone.

    References:
        [EQ-INV-GN-003], [EQ-INV-GOAL-001].

    """
    model = exp.model("train")
    prior = SmoothnessPrior(exp.n, model.h, alpha)
    idx = exp.indices("train")
    discrepancy = [
        exp.clean_fine[j] - exp.clean_coarse[j] for j in range(len(exp.sensors))
    ]
    out: dict[str, Any] = {
        "model_discrepancy_in_noise_units": {
            "max": max(abs(discrepancy[j]) for j in idx) / exp.sigma,
            "rms": rms_in_sigma([discrepancy[j] for j in idx], exp.sigma),
        },
        "cases": [],
    }
    for kind in ("discrete", "fine"):
        for noisy in (False, True):
            stream = noise_stream("decomposition", "train") if noisy else None
            data = exp.data("train", kind, stream)
            fit = map_krylov(model, data, exp.sigma, prior, [0.0] * exp.n)
            x = fit["x"]
            pred = model.value(x)
            goals = [
                _dot(c, x) - t for c, t in zip(exp.goals, exp.goal_truth, strict=True)
            ]
            out["cases"].append(
                {
                    "data": kind,
                    "noise": noisy,
                    "stop_reason": fit["stop_reason"],
                    "train_rms_sigma": rms_in_sigma(
                        [a - b for a, b in zip(pred, data, strict=True)], exp.sigma
                    ),
                    "parameter_rmse": math.sqrt(
                        math.fsum(
                            (p - q) ** 2 for p, q in zip(x, exp.x_coarse, strict=True)
                        )
                        / exp.n
                    ),
                    "goal_errors": goals,
                    "max_abs_goal_error": max(abs(g) for g in goals),
                }
            )
    return out


def study_map_refinement(
    exp: Experiment, alpha: float, meshes: Sequence[int]
) -> list[dict[str, Any]]:
    """Return the MAP goals on several inversion meshes with the same noisy data.

    The truth is generated on ``exp.n_fine`` cells, always finer than the
    inversion mesh, and the prior is the mesh-consistent ``H^1`` prior.

    References:
        [EQ-INV-GN-003].

    """
    data = exp.data("train", "fine", noise_stream("train", 0))
    rows = []
    for n in meshes:
        model = exp.model("train", n)
        prior = SmoothnessPrior(n, model.h, alpha)
        t0 = time.perf_counter()
        fit = map_krylov(model, data, exp.sigma, prior, [0.0] * n)
        rows.append(
            {
                "cells": n,
                "stop_reason": fit["stop_reason"],
                "iterations": fit["iterations"],
                "goal_estimates": [_dot(c, fit["x"]) for c in goal_vectors(n)],
                "wall_seconds": time.perf_counter() - t0,
            }
        )
    for a, b in zip(rows, rows[1:], strict=False):
        b["max_goal_change_from_previous"] = max(
            abs(p - q)
            for p, q in zip(a["goal_estimates"], b["goal_estimates"], strict=True)
        )
    return rows


def study_layouts(exp: Experiment, alpha: float, count: int) -> list[dict[str, Any]]:
    """Return posterior goal standard deviations for three sensor layouts.

    The posterior of the Gauss-Newton Laplace approximation depends on the
    Jacobian at the linearization point (here the truth on the inversion mesh)
    and not on the data.

    References:
        [EQ-INV-GOAL-001], [REF-BUI-THANH-ETAL-2013].

    """
    layouts = {
        "uniform": [(j + 0.5) / count for j in range(count)],
        "left_half": [0.5 * (j + 0.5) / count for j in range(count)],
        "middle_half": [0.25 + 0.5 * (j + 0.5) / count for j in range(count)],
    }
    out = []
    for name, positions in layouts.items():
        model = Diffusion1D(exp.n, positions, source_term)
        goals = goal_report(exp, exp.x_coarse, alpha, model)
        spec = information_spectrum(
            library_model(model),
            exp.x_coarse,
            exp.sigma,
            SmoothnessPrior(exp.n, model.h, alpha),
        )
        out.append(
            {
                "layout": name,
                "sensors": count,
                "goal_posterior_sd": [g["posterior_sd"] for g in goals],
                "goal_prior_sd": [g["prior_sd"] for g in goals],
                "count_eigenvalues_above_one": spec["count_above_one"],
            }
        )
    return out


def _dense_goal_variance(
    lib: EllipticDiffusion1D,
    x: Sequence[float],
    goal: Sequence[float],
    sigma: float,
    prior: SmoothnessPrior,
) -> float:
    """Return ``c'H^-1 c`` by a dense Hessian and Cholesky factor.

    References:
        [EQ-INV-GOAL-001].

    """
    lower = _chol(dense_hessian(dense_jacobian(lib, x), sigma, prior))
    return float(_dot(goal, _chol_solve(lower, goal)))


def _free_goal_variance(
    lib: EllipticDiffusion1D,
    x: Sequence[float],
    goal: Sequence[float],
    sigma: float,
    prior: SmoothnessPrior,
) -> float:
    """Return ``c'H^-1 c`` by the matrix-free route (no dense array).

    References:
        [EQ-INV-GOAL-001].

    """
    count = lib.output_dimension
    jac = CallbackOperator(
        (count, prior.n),
        lambda v: lib.jvp(x, v),
        lambda w: lib.vjp(x, w),
        name="Jacobian",
    )
    op = GaussNewtonOperator(
        jac,
        noise=DiagonalCovariance([sigma**2] * count),
        prior_precision=prior.operator(),
    )
    return float(goal_posterior_covariance(op, goal, tolerance=1e-12).variance)


def memory_worker(request: dict[str, Any]) -> dict[str, Any]:
    """Measure one route in this (fresh) process and return its peak and value.

    The model is built here, before the measured window, and the garbage
    collector is run first; nothing is shared with the other route.

    References:
        [EQ-INV-GOAL-001].

    """
    import gc

    n = request["cells"]
    model = Diffusion1D(n, request["sensors"], source_term)
    lib = library_model(model)
    prior = SmoothnessPrior(n, model.h, request["alpha"])
    x = request["x"]
    goal = goal_vectors(n)[0]
    fn = _dense_goal_variance if request["route"] == "dense" else _free_goal_variance
    gc.collect()
    tracemalloc.start()
    value = fn(lib, x, goal, request["sigma"], prior)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"peak_bytes": peak, "value": value}


def study_memory(
    exp: Experiment, alpha: float, meshes: Sequence[int]
) -> list[dict[str, Any]]:
    """Return peak memory of a dense and a matrix-free goal variance, per mesh.

    The dense route forms ``J`` (``m n``), the Hessian (``n^2``) and its
    Cholesky factor (``n^2``); the matrix-free route applies the operator by
    callbacks. Peaks come from ``tracemalloc`` (Python allocations only). Each
    route runs in its own fresh Python process with its own model, so neither
    inherits the evaluation cache or the allocator history of the other.

    References:
        [EQ-INV-GOAL-001].

    """
    import subprocess

    count = len(exp.indices("train"))
    sensors = [exp.sensors[j] for j in exp.indices("train")]
    fine_centres = Diffusion1D(exp.n_fine, [0.5], source_term).centres
    truth = [true_log_conductivity(s) for s in fine_centres]
    out = []
    for n in meshes:
        results = {}
        for route in ("dense", "matrix_free"):
            request = {
                "cells": n,
                "sensors": sensors,
                "alpha": alpha,
                "sigma": exp.sigma,
                "x": cell_average(truth, n),
                "route": route,
            }
            done = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--memory-worker"],
                input=json.dumps(request),
                capture_output=True,
                text=True,
                check=True,
            )
            results[route] = json.loads(done.stdout.strip().splitlines()[-1])
        dense, free = results["dense"], results["matrix_free"]
        out.append(
            {
                "cells": n,
                "dense_peak_bytes": dense["peak_bytes"],
                "matrix_free_peak_bytes": free["peak_bytes"],
                "peak_ratio_dense_to_matrix_free": dense["peak_bytes"]
                / free["peak_bytes"],
                "relative_difference_of_variance": abs(dense["value"] - free["value"])
                / dense["value"],
                "dense_stored_numbers": 2 * n * n + count * n,
                "matrix_free_stored_numbers_order": "a few vectors of length n and m",
                "measurement": "one fresh process and one fresh model per route; gc before tracemalloc",
            }
        )
    return out


def study_replicates(exp: Experiment, alpha: float, count: int) -> dict[str, Any]:
    """Repeat the MAP fit and the goal statistics over independent noise draws.

    Reports, per data kind, the mean and root mean square of the goal
    ``z`` scores and the share of runs with ``|z| <= 2``. The truth is not a
    draw from the prior, and the posterior is a Gauss-Newton Laplace
    approximation, so no coverage is promised.

    References:
        [EQ-INV-GOAL-001], [EQ-INV-GOAL-002].

    """
    out: dict[str, Any] = {"count": count}
    if count == 0:
        return out
    model = exp.model("train")
    for kind in ("discrete", "fine"):
        zs: list[list[float]] = [[] for _ in range(4)]
        failures = 0
        for r in range(count):
            data = exp.data("train", kind, noise_stream("replicate", r))
            prior = SmoothnessPrior(exp.n, model.h, alpha)
            fit = map_krylov(model, data, exp.sigma, prior, [0.0] * exp.n)
            if not fit["converged"]:
                failures += 1
                continue
            for k, g in enumerate(goal_report(exp, fit["x"], alpha)):
                zs[k].append(g["z"])
        out[kind] = {
            "failed_fits": failures,
            "per_goal": [
                {
                    "mean_z": math.fsum(z) / len(z),
                    "rms_z": math.sqrt(math.fsum(v * v for v in z) / len(z)),
                    "share_within_two": sum(1 for v in z if abs(v) <= 2.0) / len(z),
                    "runs": len(z),
                }
                for z in zs
                if z
            ],
        }
    return out


def study_tiny_dense(profile: dict[str, Any], alpha: float) -> dict[str, Any]:
    """Compare the spectrum of the small ``m x m`` route with a dense ``n x n`` one.

    At ``n = tiny`` the matrix ``P^-1/2 J'J P^-1/2 / sigma^2`` is formed with
    the dense Cholesky factor of ``P``; its nonzero eigenvalues must equal
    those of the ``m x m`` matrix used on the main problem.

    References:
        [EQ-INV-GOAL-001].

    """
    n = profile["tiny"]
    sensors = sensor_positions(6)
    model = Diffusion1D(n, sensors, source_term)
    lib = library_model(model)
    x = [true_log_conductivity(s) for s in model.centres]
    sigma = profile["sigma"]
    prior = SmoothnessPrior(n, model.h, alpha)
    fast = information_spectrum(lib, x, sigma, prior)[
        "prior_preconditioned_eigenvalues"
    ]
    rows = dense_jacobian(lib, x)
    lower = _chol(prior.dense())
    # B = L^-1 (J'J/sigma^2) L^-T, formed column by column with triangular solves.
    jtj = [
        [_dot([r[i] for r in rows], [r[j] for r in rows]) / sigma**2 for j in range(n)]
        for i in range(n)
    ]

    def forward(rhs: Sequence[float]) -> Vec:
        """Return ``L^-1 rhs`` for the lower factor.

        References:
            No mathematical equation beyond a triangular solve is evaluated.

        """
        y = [0.0] * n
        for i in range(n):
            y[i] = (rhs[i] - math.fsum(lower[i][k] * y[k] for k in range(i))) / lower[
                i
            ][i]
        return y

    cols = [forward([jtj[i][j] for i in range(n)]) for j in range(n)]
    b = [forward([cols[j][i] for j in range(n)]) for i in range(n)]
    b = [[0.5 * (b[i][j] + b[j][i]) for j in range(n)] for i in range(n)]
    dense_values = sorted(_eig(b)[0], reverse=True)
    return {
        "cells": n,
        "sensors": len(sensors),
        "top_eigenvalues_m_by_m_route": fast,
        "top_eigenvalues_dense_route": dense_values[: len(fast)],
        "max_relative_difference": max(
            abs(a - c) / max(abs(c), 1e-300)
            for a, c in zip(fast, dense_values, strict=False)
        ),
        "smallest_dense_eigenvalue_in_the_null_space": dense_values[-1],
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def seed_lineage(profile: dict[str, Any]) -> dict[str, Any]:
    """Return the seed tree used by the run (integers derived by SplitMix64).

    References:
        [REF-STEELE-LEA-FLOOD-2014].

    """
    root = RandomStream(ROOT_SEED)
    names: dict[str, int] = {
        f"noise/{role}/0": noise_stream(role, 0).seed for role in ROLES
    }
    names["noise/decomposition/train"] = noise_stream("decomposition", "train").seed
    names["noise/replicate/0"] = noise_stream("replicate", 0).seed
    names["taylor/<cells>/<direction>"] = root.child(
        "taylor", profile["taylor_meshes"][0], 0
    ).seed
    return {
        "root_seed": ROOT_SEED,
        "derivation": "RandomStream(root).child(path); SplitMix64 of the path keys",
        "examples": names,
        "independence": "train, validation and test noise come from different child streams",
    }


def compose_findings(
    routes: dict[str, Any], replicates: dict[str, Any], profile: dict[str, Any]
) -> list[str]:
    """Return the unresolved findings, with every number taken from the run.

    References:
        No mathematical equation is evaluated.

    """
    items = []
    parts = []
    spread = max(r["max_abs_difference_to_dense"] for r in routes.values())
    for name, r in routes.items():
        parts.append(
            f"{name}: stop '{r['stop_reason']}', converged {r['converged']}, "
            f"gradient norm {r['gradient_norm']:.2g}"
        )
    items.append(
        "the routes stop at different gradient norms (" + "; ".join(parts) + "); "
        f"the three points differ by at most {spread:.2g} in the maximum norm, "
        "which is all the agreement that is claimed"
    )
    unconverged = [n for n, r in routes.items() if not r["converged"]]
    if unconverged:
        items.append(
            "routes that did not report convergence: " + ", ".join(unconverged)
        )
    if replicates.get("count"):
        goals = replicates["fine"]["per_goal"]
        means = ", ".join(f"{g['mean_z']:.2f}" for g in goals)
        shares = ", ".join(f"{g['share_within_two']:.2f}" for g in goals)
        items.append(
            f"the goal z scores of the replicate study ({replicates['count']} runs, "
            f"fine-mesh data) are biased for every block (mean z {means}; share "
            f"with |z| <= 2: {shares}): the smoothness prior shrinks the truth and "
            "the Gauss-Newton posterior sd does not contain that bias; the sd is "
            "not a coverage statement here"
        )
        items.append(
            f"with {replicates['count']} replicates a share has a binomial standard "
            "error of up to 0.09"
        )
    items.append(
        "one noise realization for the selection and the single-run tables; "
        "the prior strength is tuned on one mesh and one noise draw and reused "
        "on the other meshes"
    )
    items.append("a two-dimensional case was not run")
    return items


def run_case(profile_name: str = "full") -> dict[str, Any]:
    """Run every study of the case and return the report as a dictionary.

    References:
        [EQ-INV-REDUCED-001], [EQ-INV-GOAL-001], [EQ-INV-GN-003].

    """
    profile = PROFILES[profile_name]
    clock = time.perf_counter()
    timing: dict[str, float] = {}

    def stamp(name: str, since: float) -> float:
        """Record the elapsed seconds of a stage.

        References:
            No mathematical equation is evaluated.

        """
        now = time.perf_counter()
        timing[name] = now - since
        return now

    exp = Experiment(
        profile["n"], profile["n_fine"], profile["sensors"], profile["sigma"]
    )
    t = stamp("setup", clock)
    verification = {
        "exact_discrete_fraction_case": verify_exact_discrete(),
        **study_forward_consistency(profile),
    }
    t = stamp("verification", t)
    mesh = study_mesh_refinement(profile)
    t = stamp("forward_mesh_refinement", t)
    taylor = study_taylor(profile)
    t = stamp("taylor", t)
    train = exp.data("train", "fine", noise_stream("train", 0))
    validation = exp.data("validation", "fine", noise_stream("validation", 0))
    test = exp.data("test", "fine", noise_stream("test", 0))
    selection = select_prior_strength(
        exp.model("train"),
        exp.model("validation"),
        exp.sigma,
        profile["alphas"],
        train,
        validation,
    )
    for row, x_alpha in zip(selection["rows"], selection.pop("fits"), strict=True):
        row["diagnostic_parameter_rmse_vs_truth_not_used"] = math.sqrt(
            math.fsum((p - q) ** 2 for p, q in zip(x_alpha, exp.x_coarse, strict=True))
            / exp.n
        )
    alpha = selection["selected_alpha"]
    t = stamp("prior_selection", t)
    fit = fit_and_score(
        exp.model("train"), exp.model("validation"), exp.sigma, alpha, train, validation
    )
    test_pred = exp.model("test").value(fit["x"])
    selection["test_rms_sigma_at_selected_alpha"] = rms_in_sigma(
        [a - b for a, b in zip(test_pred, test, strict=True)], exp.sigma
    )
    selection["test_used_for_tuning"] = False
    routes = study_routes(exp, alpha, train)
    x_map = routes.pop("x_krylov")
    t = stamp("routes", t)
    decomposition = study_decomposition(exp, alpha)
    t = stamp("decomposition", t)
    refinement = study_map_refinement(exp, alpha, profile["map_meshes"])
    t = stamp("map_mesh_refinement", t)
    goals = goal_report(exp, x_map, alpha)
    spectrum = information_spectrum(
        library_model(exp.model("train")),
        x_map,
        exp.sigma,
        SmoothnessPrior(exp.n, exp.model("train").h, alpha),
    )
    tiny = study_tiny_dense(profile, alpha)
    t = stamp("goals_and_spectrum", t)
    layouts = study_layouts(exp, alpha, len(exp.indices("train")))
    t = stamp("layouts", t)
    memory = study_memory(exp, alpha, profile["memory_meshes"])
    t = stamp("memory", t)
    replicates = study_replicates(exp, alpha, profile["replicates"])
    t = stamp("replicates", t)
    krylov_hist = routes["history_gauss_newton_krylov"]
    failed = routes["routes"]["lbfgs_reduced_adjoint"]["failed_evaluations"]
    evals = routes["routes"]["lbfgs_reduced_adjoint"]["function_evaluations"]
    rejected = routes["routes"]["gauss_newton_krylov"]["rejected_trials"]
    command = (
        COMMAND
        if profile_name == "full"
        else ("python benchmarks/case_b1_inverse_diffusion.py --profile reduced")
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "case": CASE_ID,
        "profile": profile_name,
        "command": command,
        "problem_definition": {
            "equation": "-(k u')' = q on (0, 1), u(0) = u(1) = 0",
            "source": SOURCE,
            "unknown": "x_i = log k_i on n equal cells",
            "truth": TRUTH + " sampled at the centres of the fine cells",
            "data": "piecewise-linear interpolation of the profile at fixed sensors + N(0, sigma^2)",
            "prior": "N(0, P^-1), P = alpha (beta h I + D'D / h), beta = 0.1, mean 0",
            "objective": "1/2 |(G(x) - y)/sigma|^2 + 1/2 x'P x",
            "goals": "four block averages of x over the quarters of the domain",
            "inversion_cells": profile["n"],
            "truth_cells": profile["n_fine"],
            "sensors": profile["sensors"],
            "sensor_roles": "j % 6 == 2 validation, j % 6 == 5 test, others train",
            "noise_sd": profile["sigma"],
            "dimension": "one space dimension; a two-dimensional case was not run",
        },
        "units": {
            "x": "dimensionless (log of k in units of the reference conductivity)",
            "k": "reference conductivity unit",
            "u": "source units / (k unit) times length squared; sigma has the units of u",
            "length": "domain length 1",
        },
        "assumptions": [
            "the noise is independent Gaussian with known standard deviation",
            "the forward model is the discrete finite-volume model; the fine-mesh truth differs from it by a model discrepancy reported separately",
            "the posterior is the Gauss-Newton Laplace approximation at the MAP point; it is not exact for the nonlinear map",
            "the truth is not a draw from the prior, so no coverage is promised",
            "synthetic data: no statement about a physical system",
        ],
        "derivative_provider": {
            "reduced_functional": "hand-coded discrete adjoint of the residual actually solved (R_m' p, one adjoint solve), checked by the Taylor test and against the library adjoint",
            "gauss_newton_krylov_and_dense": "uncertis.inverse.EllipticDiffusion1D jvp and vjp (tangent and adjoint solves)",
            "finite_differences": "not used for any result",
        },
        "backend": {
            "linalg_backend": repr(uncertis.numerics.linalg.get_backend()),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "uncertis": uncertis.__version__,
            "arithmetic": "float64 except the verification case (Fraction)",
        },
        "optimizer_settings": {
            "gauss_newton_krylov": "inner LSQR, tolerance 1e-10, gradient tolerance 1e-10 (relative), max 60 iterations, Armijo 1e-4",
            "dense_gauss_newton": "Cholesky of J'J/sigma^2 + P, Armijo 1e-4, relative gradient tolerance 1e-10, max 200 iterations",
            "lbfgs": "memory 30, absolute gradient tolerance 1e-8, max 4000 iterations",
        },
        "linear_solver_settings": {
            "state_and_adjoint": "Thomas algorithm (direct, O(n))",
            "krylov": "LSQR for the Gauss-Newton step; CG with tolerance 1e-12 for goal variances",
            "reduced_functional": "state tolerance 1e-10 (backward-error scale), adjoint tolerance 1e-8",
        },
        "model_and_mesh_version": {
            "model": "conservative finite volume with harmonic face means (EQ-INV-PDE-001, -002)",
            "inversion_cells": profile["n"],
            "truth_cells": profile["n_fine"],
            "forward_reference_cells": profile["forward_reference"],
            "model_version_of_reduced_functional": 0,
        },
        "seed_lineage": seed_lineage(profile),
        "budgets": {
            "gauss_newton_krylov_iterations": 60,
            "dense_gauss_newton_iterations": 200,
            "lbfgs_iterations": 4000,
            "prior_grid": profile["alphas"],
            "replicates": profile["replicates"],
        },
        "failure_handling": {
            "rule": "a refused or nonfinite evaluation shortens the step and is counted; a non-converged state is never used as a value",
            "lbfgs_failed_evaluations": failed,
            "lbfgs_function_evaluations": evals,
            "lbfgs_failure_rate": failed / max(evals, 1),
            "gauss_newton_rejected_trials": rejected,
            "replicate_failed_fits": {
                k: replicates[k]["failed_fits"]
                for k in ("discrete", "fine")
                if k in replicates
            },
        },
        "objective_history": {
            "gauss_newton_krylov": [
                {
                    "iteration": h["iteration"],
                    "objective": h["objective"],
                    "gradient_norm": h["gradient_norm"],
                }
                for h in krylov_hist
            ],
            "dense_gauss_newton": routes["history_dense_gauss_newton"],
            "lbfgs_objective_trace_decimated": routes["history_lbfgs_objective"],
        },
        "kkt_or_residual_evidence": {
            "meaning": "the problem is unconstrained: stationarity is the gradient norm of the reduced objective, plus the state and adjoint residuals of the reduced functional at the returned point",
            "routes": routes["routes"],
        },
        "studies": {
            "verification": verification,
            "forward_mesh_refinement": mesh,
            "taylor_test": taylor,
            "map_routes": {
                k: v for k, v in routes.items() if not k.startswith("history")
            },
            "prior_selection": selection,
            "error_decomposition": decomposition,
            "map_mesh_refinement": refinement,
            "goal_posterior": goals,
            "identifiability_spectrum": spectrum,
            "spectrum_dense_check": tiny,
            "sensor_layouts": layouts,
            "memory": memory,
            "replicates": replicates,
        },
        "validation_plan": {
            "split": "train fits, validation chooses alpha, test is scored once at the chosen alpha",
            "test_used_for_tuning": False,
            "independent_checks": [
                "Fraction case against exact arithmetic (tests)",
                "own adjoint against the library adjoint and the Taylor test",
                "three MAP routes against each other",
                "CG goal variance against a dense Cholesky solve",
            ],
        },
        "unresolved_findings": compose_findings(routes["routes"], replicates, profile),
        "timing_seconds": {**timing, "total": time.perf_counter() - clock},
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the case from the command line and write the JSON report.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--memory-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.memory_worker:
        print(json.dumps(memory_worker(json.loads(sys.stdin.read()))))
        return 0
    report = run_case(args.profile)
    text = json.dumps(report, indent=1, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
