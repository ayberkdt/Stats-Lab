"""Systems of stochastic differential equations and their simulation.

A system is given by its drift and its noise matrix, both functions of time and
state, once and in the usual notation. Everything a scheme of higher order needs,
the derivatives of the noise along itself and the corrections between the
calculus of Ito and that of Stratonovich, follows from the recording of these two
functions ([EQ-SDE-VEC-001]). Schemes for single paths and schemes for mean values
are different things and both are provided ([EQ-SDE-VEC-002],
[EQ-SDE-VEC-003]).

Main entry points:
    ``DiffusionProcess``: drift, noise, interpretation.
    ``simulate_paths``: many paths at once.

Assumptions:
    Smooth coefficients; NumPy for the simulation.

Common pitfalls:
    - The same formula means two different processes in the two calculi when the
      noise depends on the state. A physical noise with a short memory leads to
      ``"stratonovich"``, a model for prices or jumps in small numbers to
      ``"ito"``.
    - ``"weak2"`` uses three-point variables. Its paths look like nothing in
      nature; its mean values are accurate.

References:
    [EQ-SDE-VEC-001], [EQ-SDE-VEC-002], [EQ-SDE-VEC-003],
    [REF-KLOEDEN-PLATEN-1992], [REF-MILSTEIN-TRETYAKOV-2004].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.ode.ensemble import _numpy, evaluate_arrays

__all__ = ["SCHEMES", "DiffusionProcess", "PathEnsemble", "simulate_paths"]

Drift = Callable[[Any, Sequence[Any]], Sequence[Any]]
Noise = Callable[[Any, Sequence[Any]], Sequence[Sequence[Any]]]

#: Schemes with their order for single paths and for mean values.
SCHEMES: Final[dict[str, tuple[float, float]]] = {
    "euler": (0.5, 1.0),
    "heun": (1.0, 1.0),
    "milstein": (1.0, 1.0),
    "weak2": (0.5, 2.0),
}


class DiffusionProcess:
    """``dX = a(t, X) dt + b(t, X) dW`` in one of the two calculi.

    Args:
        drift: ``a(t, x)`` with one value per state.
        noise: ``b(t, x)`` as rows, one per state, with one entry per Wiener
            process.
        dimension: Number of states.
        calculus: ``"ito"`` or ``"stratonovich"``.

    References:
        [EQ-SDE-VEC-001], [REF-KLOEDEN-PLATEN-1992].

    """

    __slots__ = ("_calculus", "_terms", "coefficients", "dimension", "noises")

    @_equation("EQ-SDE-VEC-001")
    def __init__(
        self,
        drift: Drift,
        noise: Noise,
        dimension: int,
        *,
        calculus: Literal["ito", "stratonovich"] = "ito",
    ) -> None:
        """Record the coefficients in the calculus of Ito.

        Raises:
            ValueError: If a shape does not fit or the calculus is unknown.

        References:
            [EQ-SDE-VEC-001]. The drift is corrected when the calculus is that of
            Stratonovich.

        """
        if calculus not in ("ito", "stratonovich"):
            raise ValueError("calculus must be 'ito' or 'stratonovich'")
        n = self.dimension = integer_at_least(dimension, "dimension")
        sizes: list[int] = []

        @_equation("EQ-SDE-VEC-001")
        def both(z: Sequence[Any]) -> tuple[Any, ...]:
            """Return drift and noise as one list.

            References:
                [EQ-SDE-VEC-001]. The functions of the user are recorded.

            """
            a, b = list(drift(z[0], z[1:])), [list(r) for r in noise(z[0], z[1:])]
            if len(a) != n or len(b) != n or len({len(row) for row in b}) != 1:
                raise ValueError(
                    "drift needs one value and noise one row per state, and all rows "
                    "of the noise the same length"
                )
            sizes.append(len(b[0]))
            return (*a, *(v for row in b for v in row))

        given = trace_program(both, 1 + n)
        m = self.noises = sizes[0]
        self._calculus = calculus
        if calculus == "stratonovich":
            given = _shifted(given, n, m, 0.5)
        self.coefficients: Program = given
        self._terms: dict[str, Program] = {}

    @_equation("EQ-SDE-VEC-001")
    def drift(self, t: float, x: Sequence[float]) -> list[float]:
        """Return the drift in the calculus of Ito.

        References:
            [EQ-SDE-VEC-001]. The recorded function is evaluated.

        """
        found = self.coefficients.evaluate([t, *x])
        return [float(v) for v in found[: self.dimension]]

    @_equation("EQ-SDE-VEC-001")
    def noise(self, t: float, x: Sequence[float]) -> list[list[float]]:
        """Return the noise matrix.

        References:
            [EQ-SDE-VEC-001]. The recorded function is evaluated.

        """
        n, m = self.dimension, self.noises
        flat = [float(v) for v in self.coefficients.evaluate([t, *x])[n:]]
        return [flat[m * i : m * (i + 1)] for i in range(n)]

    @_equation("EQ-SDE-VEC-001")
    @_equation("EQ-SDE-VEC-002")
    @_equation("EQ-SDE-VEC-003")
    def terms(self, scheme: str) -> Program:
        """Return the program of all coefficients that a scheme needs.

        Equation:
            [EQ-SDE-VEC-001], [EQ-SDE-VEC-002], [EQ-SDE-VEC-003].

        References:
            [EQ-SDE-VEC-001], [EQ-SDE-VEC-002], [EQ-SDE-VEC-003]. The derivatives
            follow from the chain rule and are formed once.

        """
        if scheme not in self._terms:
            n, m = self.dimension, self.noises
            if scheme == "euler":
                found = self.coefficients
            elif scheme == "heun":
                found = _shifted(self.coefficients, n, m, -0.5)
            else:
                found = _expanded(self.coefficients, n, m, scheme == "weak2")
            self._terms[scheme] = found
        return self._terms[scheme]


@_equation("EQ-SDE-VEC-001")
def _shifted(program: Program, n: int, m: int, factor: float) -> Program:
    """Return the coefficients with a drift changed by the noise correction.

    References:
        [EQ-SDE-VEC-001]. ``a_i + c sum_(j,k) b_(kj) d b_(ij)/d x_k``.

    """
    slope = program.jacobian(range(1, 1 + n))

    @_equation("EQ-SDE-VEC-001")
    def changed(z: Sequence[Any]) -> tuple[Any, ...]:
        """Return the changed drift and the noise.

        References:
            [EQ-SDE-VEC-001]. The recorded derivatives are combined.

        """
        values, slopes = program.evaluate(z), slope.evaluate(z)
        fresh = []
        for i in range(n):
            total = values[i]
            for j in range(m):
                row = n + m * i + j
                for k in range(n):
                    total = total + factor * values[n + m * k + j] * slopes[n * row + k]
            fresh.append(total)
        return (*fresh, *values[n:])

    return trace_program(changed, 1 + n)


@_equation("EQ-SDE-VEC-002")
@_equation("EQ-SDE-VEC-003")
def _expanded(program: Program, n: int, m: int, second: bool) -> Program:
    """Return the coefficients of the expansion of Ito and Taylor.

    The outputs are ``a``, ``b^j`` and ``L^j b^k``; for the scheme of weak order
    two also ``L^0 a`` and ``L^0 b^j + L^j a``.

    Equation:
        [EQ-SDE-VEC-002], [EQ-SDE-VEC-003].

    References:
        [EQ-SDE-VEC-002], [EQ-SDE-VEC-003]. ``L^j = b^j . grad`` and ``L^0`` is the
        generator with the derivative in time.

    """
    slope = program.jacobian(range(1 + n))
    bend = slope.jacobian(range(1 + n)) if second else None
    width = 1 + n

    @_equation("EQ-SDE-VEC-002")
    @_equation("EQ-SDE-VEC-003")
    def terms(z: Sequence[Any]) -> tuple[Any, ...]:
        """Return all coefficients.

        References:
            [EQ-SDE-VEC-002], [EQ-SDE-VEC-003]. The recorded derivatives are
            combined.

        """
        f, d = program.evaluate(z), slope.evaluate(z)
        columns = [[f[n + m * i + j] for i in range(n)] for j in range(m)]

        @_equation("EQ-SDE-VEC-002")
        def along(row: int, j: int) -> Any:
            """Return ``L^j`` of one coefficient.

            References:
                [EQ-SDE-VEC-002]. A derivative along one column of the noise.

            """
            total: Any = 0.0
            for k in range(n):
                total = total + columns[j][k] * d[width * row + 1 + k]
            return total

        mixed = [
            along(n + m * i + k, j)
            for j in range(m)
            for k in range(m)
            for i in range(n)
        ]
        if bend is None:
            return (*f, *mixed)
        h = bend.evaluate(z)

        @_equation("EQ-SDE-VEC-003")
        def ahead(row: int) -> Any:
            """Return ``L^0`` of one coefficient.

            References:
                [EQ-SDE-VEC-003]. Drift, time and curvature contribute.

            """
            total = d[width * row]
            for k in range(n):
                total = total + f[k] * d[width * row + 1 + k]
                for r in range(n):
                    entry = h[width * (width * row + 1 + k) + 1 + r]
                    for j in range(m):
                        total = total + 0.5 * columns[j][k] * columns[j][r] * entry
            return total

        first = [ahead(i) for i in range(n)]
        cross = [ahead(n + m * i + j) + along(i, j) for j in range(m) for i in range(n)]
        return (*f, *mixed, *first, *cross)

    return trace_program(terms, 1 + n)


@dataclass(frozen=True, slots=True)
class PathEnsemble:
    """Many paths of a process at the recorded times.

    Attributes:
        times: The recorded times.
        states: Array with the shape ``(times, paths, states)``.
        scheme: The scheme.

    References:
        [EQ-SDE-VEC-001], [REF-KLOEDEN-PLATEN-1992].

    """

    times: tuple[float, ...]
    states: Any = field(repr=False)
    scheme: str

    @_equation("EQ-SDE-VEC-001")
    def mean(self) -> Any:
        """Return the mean of every state at every time.

        References:
            [EQ-SDE-VEC-001]. An average over the paths.

        """
        return self.states.mean(axis=1)

    @_equation("EQ-SDE-VEC-001")
    def covariance(self) -> Any:
        """Return the covariance of the states at every time.

        References:
            [EQ-SDE-VEC-001]. An average over the paths.

        """
        np = _numpy()
        away = self.states - self.states.mean(axis=1, keepdims=True)
        return np.einsum("tpi,tpj->tij", away, away) / (self.states.shape[1] - 1)


@_equation("EQ-SDE-VEC-002")
@_equation("EQ-SDE-VEC-003")
def advance(
    process: DiffusionProcess,
    scheme: str,
    t: float,
    x: Sequence[Any],
    h: float,
    kicks: Sequence[Any],
    signs: Sequence[Sequence[Any]] | None,
    count: int,
) -> list[Any]:
    """Return the states after one step for given random numbers.

    Args:
        process: The process.
        scheme: The scheme.
        t: Time at the start of the step.
        x: One array per state.
        h: The step.
        kicks: One array per Wiener process, the increments or their three-point
            substitutes.
        signs: For ``"weak2"`` the arrays of random signs ``s_(jk)``, ``k < j``.
        count: Number of paths.

    Equation:
        [EQ-SDE-VEC-002], [EQ-SDE-VEC-003].

    References:
        [EQ-SDE-VEC-002], [EQ-SDE-VEC-003]. The terms of the expansion are added.

    """
    n, m = process.dimension, process.noises
    terms = process.terms(scheme)
    f = evaluate_arrays(terms, [t, *x], count)
    fresh = [
        v + h * f[i] + sum(f[n + m * i + j] * kicks[j] for j in range(m))
        for i, v in enumerate(x)
    ]
    if scheme == "euler":
        return fresh
    if scheme == "heun":
        g = evaluate_arrays(terms, [t + h, *fresh], count)
        return [
            v
            + 0.5 * h * (f[i] + g[i])
            + sum(
                0.5 * (f[n + m * i + j] + g[n + m * i + j]) * kicks[j] for j in range(m)
            )
            for i, v in enumerate(x)
        ]
    base = n + m * n
    for j in range(m):
        for k in range(m):
            weight = kicks[j] * kicks[k]
            if j == k:
                weight = weight - h
            elif signs is not None:
                weight = weight + (h * signs[j][k] if k < j else -h * signs[k][j])
            for i in range(n):
                fresh[i] = fresh[i] + 0.5 * weight * f[base + (j * m + k) * n + i]
    if scheme == "weak2":
        base += m * m * n
        for i in range(n):
            fresh[i] = fresh[i] + 0.5 * h * h * f[base + i]
            for j in range(m):
                fresh[i] = fresh[i] + 0.5 * h * kicks[j] * f[base + n + j * n + i]
    return fresh


@_equation("EQ-SDE-VEC-002")
@_equation("EQ-SDE-VEC-003")
@_source("REF-KLOEDEN-PLATEN-1992", where=None, relation="background")
@_source("REF-MILSTEIN-TRETYAKOV-2004", where=None, relation="background")
def simulate_paths(
    process: DiffusionProcess,
    initial: Any,
    duration: float,
    *,
    steps: int,
    paths: int = 1000,
    scheme: str = "milstein",
    every: int = 1,
    start: float = 0.0,
    seed: int | RandomStream | None = None,
) -> PathEnsemble:
    """Simulate many paths of a process with a constant step.

    Args:
        process: The process.
        initial: The first state, or an array with one row per path.
        duration: Length of the time span.
        steps: Number of steps.
        paths: Number of paths, unless ``initial`` has one row per path.
        scheme: ``"euler"``; ``"milstein"`` or ``"heun"`` for order one of single
            paths; ``"weak2"`` for order two of mean values.
        every: Record every so many steps.
        start: Initial time.
        seed: Seed or stream.

    Returns:
        The recorded paths.

    Raises:
        ImportError: If NumPy is not installed.
        ValueError: If an argument is out of range, or if ``"milstein"`` or
            ``"heun"`` is asked for a noise whose parts do not commute; both would
            have the order one half only.

    Equation:
        [EQ-SDE-VEC-002], [EQ-SDE-VEC-003].

    References:
        [EQ-SDE-VEC-002], [EQ-SDE-VEC-003], [REF-KLOEDEN-PLATEN-1992],
        [REF-MILSTEIN-TRETYAKOV-2004].

    """
    np = _numpy()
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {sorted(SCHEMES)}")
    span = positive_real(duration, "duration")
    count = integer_at_least(steps, "steps")
    gap = integer_at_least(every, "every")
    first = np.asarray(initial, dtype=float)
    if first.ndim == 1:
        first = np.tile(first, (integer_at_least(paths, "paths", minimum=2), 1))
    if first.ndim != 2 or first.shape[1] != process.dimension:
        raise ValueError(f"initial needs {process.dimension} states")
    size = first.shape[0]
    n, m = process.dimension, process.noises
    h = span / count
    draw = np.random.default_rng(resolve_stream(seed).child("sde").integer_seed())
    x = [first[:, i].copy() for i in range(n)]
    if scheme in ("milstein", "heun") and m > 1:
        _check_commuting(process, start, x, size, span)
    times, records = [start], [first.copy()]
    root = math.sqrt(h)
    for k in range(count):
        signs = None
        if scheme == "weak2":
            # +-sqrt(3 h) with the probability 1/6 each, else zero.
            faces = draw.integers(0, 6, size=(m, size))
            kicks = math.sqrt(3.0) * root * ((faces == 0) * 1.0 - (faces == 1) * 1.0)
            signs = 2.0 * draw.integers(0, 2, size=(m, m, size)) - 1.0
        else:
            kicks = root * draw.standard_normal((m, size))
        x = advance(process, scheme, start + k * h, x, h, kicks, signs, size)
        if (k + 1) % gap == 0:
            times.append(start + (k + 1) * h)
            records.append(np.stack(x, axis=1))
    return PathEnsemble(times=tuple(times), states=np.stack(records), scheme=scheme)


@_equation("EQ-SDE-VEC-002")
def _check_commuting(
    process: DiffusionProcess, t: float, x: Sequence[Any], size: int, span: float
) -> None:
    """Refuse a noise whose parts do not commute.

    Raises:
        ValueError: If ``L^j b^k`` differs from ``L^k b^j`` at one of the states.

    References:
        [EQ-SDE-VEC-002]. The condition is tested at states around the first ones, at
        distances of the size of the states or of the spread of the process.

    """
    np = _numpy()
    n, m = process.dimension, process.noises
    few = min(size, 16)
    terms = process.terms("milstein")
    here = evaluate_arrays(terms, [t, *(v[:few] for v in x)], few)
    near = []
    for i, v in enumerate(x):
        kicks = [np.max(abs(here[n + m * i + j])) for j in range(m)]
        away = float(np.max(abs(v[:few]))) or math.sqrt(span) * float(max(kicks))
        near.append(
            v[:few] + 0.37 * (away or 1.0) * np.cos(1.0 + 2.1 * i + np.arange(few))
        )
    f = evaluate_arrays(terms, [t, *near], few)
    base = n + m * n
    largest = [
        max(np.max(abs(f[base + j * n + i])) for j in range(m * m)) for i in range(n)
    ]
    for j in range(m):
        for k in range(j):
            for i in range(n):
                a = f[base + (j * m + k) * n + i]
                b = f[base + (k * m + j) * n + i]
                if np.any(abs(a - b) > 1e-9 * largest[i]):
                    raise ValueError(
                        "the parts of the noise do not commute, so that this scheme "
                        "would have the order one half; use 'euler' or 'weak2'"
                    )
