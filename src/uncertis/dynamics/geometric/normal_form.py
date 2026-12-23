"""Birkhoff normal form of a Hamiltonian system at an elliptic equilibrium.

Near an equilibrium whose linearization only oscillates, a change of coordinates
turns the Hamiltonian into a function of the actions ``I_k = (x_k^2 + y_k^2)/2``
alone, up to terms of any wanted degree ([EQ-GEO-NF-001]). That function gives the
frequencies as functions of the amplitude, without any integration of the motion.
The actions, written in the original coordinates, are approximate integrals: they
stay almost constant for a very long time.

Main entry points:
    ``birkhoff_normal_form``: frequencies, coefficients and approximate integrals.

Assumptions:
    A purely imaginary, simple spectrum, and no resonance ``k . w = 0`` with
    integers up to the degree of the expansion.

Common pitfalls:
    - The series is asymptotic. For a given amplitude there is a best degree,
      after which the terms grow.
    - A frequency can be negative. It means that the energy decreases with that
      action; the equilibrium is then no extremum of the energy and its stability
      does not follow from the linearization.

References:
    [EQ-GEO-NF-001], [REF-HAIRER-LUBICH-WANNER-2006].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.geometric.hamiltonian import HamiltonianSystem
from uncertis.numerics.differential_algebra import MonomialBasis, TruncatedSeries
from uncertis.numerics.linalg.nonsymmetric import eigen_nonsymmetric
from uncertis.numerics.verified import evaluate_enclosure

__all__ = ["BirkhoffNormalForm", "birkhoff_normal_form"]

Index = tuple[int, ...]
Polynomial = dict[Index, complex]


@_equation("EQ-GEO-NF-001")
def _multiply(
    a: Mapping[Index, complex], b: Mapping[Index, complex], degree: int
) -> Polynomial:
    """Return the product of two polynomials up to a degree.

    References:
        [EQ-GEO-NF-001]. Terms of a higher degree are dropped.

    """
    total: Polynomial = {}
    sizes = [(k, sum(k), v) for k, v in b.items()]
    for i, x in a.items():
        room = degree - sum(i)
        for j, size, y in sizes:
            if size <= room:
                key = tuple(p + q for p, q in zip(i, j, strict=True))
                total[key] = total.get(key, 0.0) + x * y
    return total


@_equation("EQ-GEO-NF-001")
def _bracket(
    a: Mapping[Index, complex], b: Mapping[Index, complex], degree: int
) -> Polynomial:
    """Return the Poisson bracket of two polynomials up to a degree.

    References:
        [EQ-GEO-NF-001]. ``sum a_q b_p - a_p b_q`` is formed term by term.

    """
    total: Polynomial = {}
    right = [(k, sum(k), v) for k, v in b.items()]
    for i, x in a.items():
        d = len(i) // 2
        room = degree + 2 - sum(i)
        for j, size, y in right:
            if size > room:
                continue
            for k in range(d):
                weight = i[k] * j[d + k] - i[d + k] * j[k]
                if weight:
                    key = [p + q for p, q in zip(i, j, strict=True)]
                    key[k] -= 1
                    key[d + k] -= 1
                    index = tuple(key)
                    total[index] = total.get(index, 0.0) + weight * x * y
    return total


@_equation("EQ-GEO-NF-001")
def _transform(
    f: Mapping[Index, complex], g: Mapping[Index, complex], degree: int, sign: float
) -> Polynomial:
    """Return ``exp(sign {., g}) f`` up to a degree.

    References:
        [EQ-GEO-NF-001]. The series ends because every bracket raises the degree.

    """
    total: Polynomial = dict(f)
    term: Mapping[Index, complex] = f
    for k in range(1, degree + 1):
        term = {i: sign * v / k for i, v in _bracket(term, g, degree).items()}
        if not term:
            break
        for i, v in term.items():
            total[i] = total.get(i, 0.0) + v
    return total


@_equation("EQ-GEO-NF-001")
def _substitute(
    polynomial: Mapping[Index, complex],
    columns: Sequence[Sequence[complex]],
    degree: int,
) -> Polynomial:
    """Return a polynomial after the linear substitution ``z = C w``.

    References:
        [EQ-GEO-NF-001]. Products of linear forms are shared between terms.

    """
    n = len(columns)
    units = [tuple(int(i == j) for j in range(n)) for i in range(n)]
    forms: list[Polynomial] = [
        {units[j]: columns[j][i] for j in range(n) if columns[j][i] != 0.0}
        for i in range(n)
    ]
    known: dict[Index, Polynomial] = {(0,) * n: {(0,) * n: 1.0}}

    @_equation("EQ-GEO-NF-001")
    def power(index: Index) -> Polynomial:
        """Return the product of the linear forms with given exponents.

        References:
            [EQ-GEO-NF-001]. One factor is split off.

        """
        if index not in known:
            k = next(i for i, v in enumerate(index) if v)
            less = (*index[:k], index[k] - 1, *index[k + 1 :])
            known[index] = _multiply(power(less), forms[k], degree)
        return known[index]

    total: Polynomial = {}
    for index, value in polynomial.items():
        for key, v in power(index).items():
            total[key] = total.get(key, 0.0) + value * v
    return total


@dataclass(frozen=True, slots=True)
class BirkhoffNormalForm:
    """The Hamiltonian as a polynomial in the actions.

    Attributes:
        center: The equilibrium ``(q, p)``.
        frequencies: Frequencies of the linearization, negative if the energy
            decreases with the action.
        coefficients: Coefficients of the powers of the actions, by their
            exponents; the constant is the energy of the equilibrium.
        degree: Degree of the expansion in ``q`` and ``p``.

    References:
        [EQ-GEO-NF-001], [REF-HAIRER-LUBICH-WANNER-2006].

    """

    center: tuple[float, ...]
    frequencies: tuple[float, ...]
    coefficients: dict[Index, float]
    degree: int
    _dual: tuple[tuple[complex, ...], ...] = field(repr=False)
    _integrals: tuple[Polynomial, ...] = field(repr=False)

    @_equation("EQ-GEO-NF-001")
    def energy(self, actions: Sequence[float]) -> float:
        """Return the energy for given actions.

        References:
            [EQ-GEO-NF-001]. The polynomial is evaluated.

        """
        return math.fsum(
            c * math.prod(a**k for a, k in zip(actions, index, strict=True))
            for index, c in self.coefficients.items()
        )

    @_equation("EQ-GEO-NF-001")
    def frequency(self, actions: Sequence[float]) -> tuple[float, ...]:
        """Return the frequencies ``dK/dI`` for given actions.

        References:
            [EQ-GEO-NF-001]. The polynomial is differentiated.

        """
        found = []
        for i in range(len(self.frequencies)):
            terms = []
            for index, c in self.coefficients.items():
                if index[i]:
                    less = [k - (j == i) for j, k in enumerate(index)]
                    factor = math.prod(
                        a**k for a, k in zip(actions, less, strict=True)
                    )
                    terms.append(c * index[i] * factor)
            found.append(math.fsum(terms))
        return tuple(found)

    @_equation("EQ-GEO-NF-001")
    def actions(self, state: Sequence[float]) -> tuple[float, ...]:
        """Return the actions of a state ``(q, p)`` near the equilibrium.

        Along a solution they change only by terms of degree ``degree + 1``.

        References:
            [EQ-GEO-NF-001]. The integrals are evaluated in the original
            coordinates.

        """
        away = [float(a) - b for a, b in zip(state, self.center, strict=True)]
        point = [
            sum(c * v for c, v in zip(row, away, strict=True)) for row in self._dual
        ]
        powers = []
        for value in point:
            line = [1.0 + 0.0j]
            for _ in range(self.degree):
                line.append(line[-1] * value)
            powers.append(line)
        found = []
        for polynomial in self._integrals:
            terms = []
            for index, c in polynomial.items():
                product = c
                for k, line in zip(index, powers, strict=True):
                    product *= line[k]
                terms.append(product.real)
            found.append(math.fsum(terms))
        return tuple(found)


@_equation("EQ-GEO-NF-001")
@_source("REF-HAIRER-LUBICH-WANNER-2006", where=None, relation="background")
def birkhoff_normal_form(
    system: HamiltonianSystem,
    center: Sequence[float],
    *,
    degree: int = 4,
    resonance_tolerance: float = 1e-6,
) -> BirkhoffNormalForm:
    """Return the Birkhoff normal form at an elliptic equilibrium.

    Args:
        system: The Hamiltonian system.
        center: The equilibrium ``(q, p)``.
        degree: Degree of the expansion in the coordinates, at least two. The
            result has the degree ``degree // 2`` in the actions.
        resonance_tolerance: A divisor ``k . w`` below this fraction of the
            largest frequency counts as a resonance.

    Returns:
        The normal form.

    Raises:
        ArithmeticError: If the equilibrium is not elliptic with a simple
            spectrum or a resonance occurs; the message names it.
        ValueError: If the point is not an equilibrium or an argument is out of
            range.

    Equation:
        [EQ-GEO-NF-001].

    References:
        [EQ-GEO-NF-001], [REF-HAIRER-LUBICH-WANNER-2006].

    """
    highest = integer_at_least(degree, "degree", minimum=2)
    allowed = positive_real(resonance_tolerance, "resonance_tolerance")
    d = system.degrees
    n = 2 * d
    z = [float(v) for v in center]
    if len(z) != n:
        raise ValueError(f"center must have {n} components")
    # The derivatives must vanish somewhere within the digits of the given numbers.
    near = [(v - 1e-9 * abs(v), v + 1e-9 * abs(v)) for v in z]
    slopes = evaluate_enclosure(system.gradient.evaluate, near)
    if not all(0.0 in slope for slope in slopes):
        raise ValueError("center is not an equilibrium of the system")
    basis = MonomialBasis(n, highest)
    variables = [TruncatedSeries.variable(basis, i, z[i]) for i in range(n)]
    series = system.program.evaluate(variables)[0]
    if not isinstance(series, TruncatedSeries):
        raise ArithmeticError("the Hamiltonian is constant")
    expansion: Polynomial = {
        k: complex(float(v)) for k, v in series.coefficients().items()
    }
    units = [tuple(int(i == j) for j in range(n)) for i in range(n)]
    hessian = [
        [
            expansion.get(
                tuple(a + b for a, b in zip(units[i], units[j], strict=True)), 0.0
            ).real
            * (2.0 if i == j else 1.0)
            for j in range(n)
        ]
        for i in range(n)
    ]
    if not any(v for row in hessian for v in row):
        raise ArithmeticError("the Hamiltonian has no quadratic part")
    matrix = [*hessian[d:], *([-v for v in row] for row in hessian[:d])]
    frequencies, columns = _elliptic_basis(matrix, d)
    # The expansion starts at degree two; the slope is zero up to rounding.
    start = {k: v for k, v in expansion.items() if sum(k) >= 2}
    current = _substitute(start, columns, highest)
    generators: list[Polynomial] = []
    largest = max(map(abs, frequencies))
    quadratic: Polynomial = {
        tuple(int(j in (k, d + k)) for j in range(n)): 1j * w
        for k, w in enumerate(frequencies)
    }
    current = {k: v for k, v in current.items() if sum(k) > 2} | quadratic
    # Within this radius the quadratic part is the largest one. It gives a scale on
    # which a coefficient of any degree can be called zero.
    radius = min(
        (
            (largest / abs(v)) ** (1.0 / (sum(k) - 2))
            for k, v in current.items()
            if sum(k) > 2 and v != 0.0
        ),
        default=1.0,
    )
    for order in range(3, highest + 1):
        generator: Polynomial = {}
        for index, value in current.items():
            if sum(index) != order or index[:d] == index[d:]:
                continue
            away = [b - a for a, b in zip(index[:d], index[d:], strict=True)]
            divisor = math.fsum(k * w for k, w in zip(away, frequencies, strict=True))
            if abs(divisor) <= allowed * largest:
                if abs(value) * radius ** (order - 2) <= 1e-14 * largest:
                    continue
                raise ArithmeticError(
                    f"the frequencies are in resonance: {tuple(away)} . w = "
                    f"{divisor:.3g}"
                )
            generator[index] = -value / (1j * divisor)
        current = _transform(current, generator, highest, 1.0)
        generators.append(generator)
    coefficients: dict[Index, float] = {(0,) * d: expansion.get((0,) * n, 0j).real}
    for index, value in sorted(current.items(), key=lambda kv: (sum(kv[0]), kv[0])):
        if index[:d] == index[d:]:
            # q p = -i I, so (q p)^k = (-i)^k I^k.
            coefficients[index[:d]] = (value * (-1j) ** sum(index[:d])).real
    integrals = []
    for k in range(d):
        action: Polynomial = {tuple(int(j in (k, d + k)) for j in range(n)): 1j}
        for generator in reversed(generators):
            action = _transform(action, generator, highest, -1.0)
        integrals.append({i: v for i, v in action.items() if v != 0.0})
    return BirkhoffNormalForm(
        center=tuple(z),
        frequencies=tuple(frequencies),
        coefficients=coefficients,
        degree=highest,
        _dual=_dual_basis(columns, d),
        _integrals=tuple(integrals),
    )


@_equation("EQ-GEO-NF-001")
def _elliptic_basis(
    matrix: Sequence[Sequence[float]], d: int
) -> tuple[list[float], list[list[complex]]]:
    """Return the frequencies and the complex canonical basis of the linear part.

    Raises:
        ArithmeticError: If an eigenvalue is not imaginary, zero or double.

    References:
        [EQ-GEO-NF-001]. Eigenvectors are normalized by the symplectic form.

    """
    values, vectors = eigen_nonsymmetric(matrix)
    scale = max(map(abs, values))
    pairs = []
    for value, vector in zip(values, vectors, strict=True):
        if abs(value.real) > 1e-8 * scale or abs(value) <= 1e-8 * scale:
            raise ArithmeticError("the equilibrium is not elliptic")
        if value.imag > 0.0:
            pairs.append((value.imag, vector))
    pairs.sort(key=lambda pair: -pair[0])
    rates = [w for w, _ in pairs]
    if len(pairs) != d or any(
        a - b <= 1e-8 * scale for a, b in zip(rates, rates[1:], strict=False)
    ):
        raise ArithmeticError("the linearization has a repeated frequency")
    frequencies, first, second = [], [], []
    for w, vector in pairs:
        real, imaginary = [v.real for v in vector], [v.imag for v in vector]
        area = math.fsum(
            real[i] * imaginary[d + i] - real[d + i] * imaginary[i] for i in range(d)
        )
        sign = math.copysign(1.0, area)
        size = math.sqrt(abs(area))
        u = [
            complex(a, sign * b) / size for a, b in zip(real, imaginary, strict=True)
        ]
        frequencies.append(sign * w)
        half = math.sqrt(0.5)
        first.append([half * v for v in u])
        second.append([1j * half * v.conjugate() for v in u])
    return frequencies, [*first, *second]


@_equation("EQ-GEO-NF-001")
def _dual_basis(
    columns: Sequence[Sequence[complex]], d: int
) -> tuple[tuple[complex, ...], ...]:
    """Return the inverse of a canonical matrix given by its columns.

    References:
        [EQ-GEO-NF-001]. ``C^(-1) = -J C'J`` for a canonical matrix.

    """
    rows = []
    for k in range(2 * d):
        # The conjugate variable of column k gives the coordinate k.
        partner = columns[(k + d) % (2 * d)]
        sign = 1.0 if k < d else -1.0
        rows.append(
            tuple(
                sign * (partner[d + i] if i < d else -partner[i - d])
                for i in range(2 * d)
            )
        )
    return tuple(rows)
