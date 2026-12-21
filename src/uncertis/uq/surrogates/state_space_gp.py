"""Gaussian process regression on a line in linear time, in state-space form.

A stationary Gaussian process on the real line whose spectral density is a
rational function is the first component of a linear stochastic
differential equation ``dx = F x dt + dw``. Its covariance function is
``k(tau) = h' exp(F |tau|) P h`` with ``P`` the stationary covariance of the
state ([EQ-SUR-SSGP-001]). For the Matern family with smoothness
``nu = p + 1/2`` the state has ``p + 1`` components (the process and its
first ``p`` derivatives), the drift is the companion matrix of
``(s + lambda)^(p + 1)`` with ``lambda = sqrt(2 nu) / ell``, and both the
transition matrix and ``P`` have closed forms ([EQ-SUR-SSGP-002],
[EQ-SUR-SSGP-003]). Sums of kernels stack the states; products take their
Kronecker product ([EQ-SUR-SSGP-004]).

With the observations sorted in time, the likelihood and the posterior
follow from a Kalman filter and a Rauch-Tung-Striebel smoother
([EQ-SUR-SSGP-005], [EQ-SUR-SSGP-006]) in ``O(n r^3)`` operations for ``n``
observations and a state of dimension ``r``, instead of the ``O(n^3)`` of a
dense factorization. The same covariance matrix is a semiseparable matrix
with generators ``u_i = h``, ``v_j = P h`` and the transitions between
consecutive times ([EQ-SUR-SSGP-007]); its ``L D L'`` factorization gives the
likelihood by a second route that shares no recursion with the filter.

The two routes and the dense route compute the same Gaussian quantities.
They are exact reformulations, not approximations: the differences between
them are rounding.

Main entry points:
    ``matern_kernel``, ``sum_kernel``, ``product_kernel``: kernels in
        state-space form (:class:`StateSpaceKernel`).
    ``state_space_gp_log_likelihood``: the log marginal likelihood by the
        filter.
    ``state_space_gp_log_likelihood_gradient``: its gradient with respect
        to the logarithms of the kernel parameters and of the noise
        variance.
    ``state_space_gp_posterior``: posterior mean and variance of the latent
        process at the observation times and at query times.
    ``semiseparable_gp_covariance``, ``semiseparable_gp_log_likelihood``:
        the semiseparable route.

Assumptions:
    The input is one-dimensional (time or any ordered coordinate). The prior
    mean is zero: centre the data first. The noise is independent with one
    variance. Only kernels with an exact finite-dimensional state-space
    form are offered; the squared-exponential and the periodic kernel are
    not among them.

Common pitfalls:
    - The parameters of a kernel are positive numbers in the order of
      ``parameter_names``; the gradient function takes their logarithms.
    - A product of two Matern kernels has two variance parameters whose
      product alone is identified.
    - With a zero noise variance two observations at the same time make the
      covariance matrix singular; that is refused, not regularized. An
      innovation variance that is not above the rounding error of its own
      evaluation is refused for the same reason: in floating point the
      zero of a singular case comes out as a residue of either sign.
    - For a very small gap between times, ``P - A P A'`` is a difference of
      nearly equal matrices. The filter uses the equivalent form
      ``P + A (C - P) A'`` for the predicted covariance and does not form
      that difference.
    - The posterior variance is that of the latent process, without the
      observation noise.

Experimental (unreleased; ADR-0562).

References:
    [EQ-SUR-SSGP-001] to [EQ-SUR-SSGP-007], [REF-HARTIKAINEN-SARKKA-2010],
    [REF-SARKKA-2013], [REF-RASMUSSEN-WILLIAMS-2006],
    [REF-FOREMAN-MACKEY-2017].

"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real
from typing import Any, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics import admath, value_and_gradient
from uncertis.numerics.linalg import cholesky, cholesky_solve
from uncertis.numerics.linalg.semiseparable import SymmetricSemiseparable

__all__ = [
    "StateSpaceGPPosterior",
    "StateSpaceKernel",
    "StateSpaceModel",
    "matern_kernel",
    "product_kernel",
    "semiseparable_gp_covariance",
    "semiseparable_gp_log_likelihood",
    "state_space_gp_log_likelihood",
    "state_space_gp_log_likelihood_gradient",
    "state_space_gp_posterior",
    "sum_kernel",
]

_MAX_MATERN_ORDER = 6
_LOG_TWO_PI = math.log(2.0 * math.pi)
_EPSILON = sys.float_info.epsilon

# Generic numbers: floats, or the dual numbers of forward-mode differentiation.
_Num = Any
_Mat = list[list[Any]]
# A builder returns (measurement, stationary covariance, drift, transition).
_Parts = tuple[list[Any], _Mat, _Mat, Callable[[float], _Mat]]
_Builder = Callable[[Sequence[Any]], _Parts]


@dataclass(frozen=True)
class StateSpaceModel:
    """The matrices of a kernel in state-space form, for given parameters.

    Attributes:
        drift: ``F`` of ``dx = F x dt + dw``.
        stationary_covariance: ``P``, the covariance of the stationary
            state.
        measurement: ``h``; the process is ``h' x``.

    Equation:
        [EQ-SUR-SSGP-001].

    References:
        [REF-HARTIKAINEN-SARKKA-2010], [REF-SARKKA-2013].

    """

    drift: tuple[tuple[float, ...], ...]
    stationary_covariance: tuple[tuple[float, ...], ...]
    measurement: tuple[float, ...]


@dataclass(frozen=True)
class StateSpaceKernel:
    """A stationary kernel on the line with an exact state-space form.

    Build instances with :func:`matern_kernel`, :func:`sum_kernel` and
    :func:`product_kernel`.

    Attributes:
        name: Description of the kernel.
        parameter_names: Names of the positive parameters, in order.
        state_dimension: Dimension ``r`` of the state.

    Equation:
        [EQ-SUR-SSGP-001].

    References:
        [REF-HARTIKAINEN-SARKKA-2010].

    """

    name: str
    parameter_names: tuple[str, ...]
    state_dimension: int
    _builder: _Builder

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _parameters(self, parameters: Sequence[float]) -> list[float]:
        """Validate the parameter vector.

        Raises:
            TypeError: If it is not a sequence of real numbers.
            ValueError: If the length is wrong or an entry is not positive
                and finite.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation
            is evaluated.

        """
        if isinstance(parameters, str | bytes) or not isinstance(parameters, Sequence):
            raise TypeError("parameters must be a sequence of real numbers")
        if len(parameters) != len(self.parameter_names):
            raise ValueError(
                f"the kernel {self.name} takes {len(self.parameter_names)} "
                f"parameters {self.parameter_names}, got {len(parameters)}"
            )
        values: list[float] = []
        for name, value in zip(self.parameter_names, parameters, strict=True):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"parameter {name} must be a real number")
            number = float(value)
            if not (number > 0.0 and math.isfinite(number)):
                raise ValueError(
                    f"parameter {name} must be positive and finite, got {number}"
                )
            values.append(number)
        return values

    @_equation("EQ-SUR-SSGP-001")
    @_source("REF-HARTIKAINEN-SARKKA-2010", where=None, relation="background")
    def state_space(self, parameters: Sequence[float]) -> StateSpaceModel:
        """Return ``F``, ``P`` and ``h`` for the given parameters.

        Args:
            parameters: Positive parameters in the order of
                ``parameter_names``.

        Returns:
            The matrices of the model.

        Raises:
            TypeError: If ``parameters`` is not a sequence of real numbers.
            ValueError: If the length is wrong or an entry is not positive
                and finite.

        Equation:
            [EQ-SUR-SSGP-001].

        References:
            [REF-HARTIKAINEN-SARKKA-2010].

        """
        measurement, stationary, drift, _ = self._builder(self._parameters(parameters))
        return StateSpaceModel(
            drift=tuple(tuple(float(v) for v in row) for row in drift),
            stationary_covariance=tuple(
                tuple(float(v) for v in row) for row in stationary
            ),
            measurement=tuple(float(v) for v in measurement),
        )

    @_equation("EQ-SUR-SSGP-002")
    @_source("REF-HARTIKAINEN-SARKKA-2010", where=None, relation="background")
    def transition(
        self, parameters: Sequence[float], step: float
    ) -> tuple[tuple[float, ...], ...]:
        """Return the transition matrix ``exp(F step)`` in closed form.

        Args:
            parameters: Positive parameters in the order of
                ``parameter_names``.
            step: Nonnegative time difference.

        Returns:
            The matrix as rows.

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If a parameter is not positive and finite or
                ``step`` is negative or not finite.

        Equation:
            [EQ-SUR-SSGP-002].

        References:
            [REF-HARTIKAINEN-SARKKA-2010].

        """
        gap = _nonnegative(step, "step")
        _, _, _, transition = self._builder(self._parameters(parameters))
        return tuple(tuple(float(v) for v in row) for row in transition(gap))

    @_equation("EQ-SUR-SSGP-001")
    @_source("REF-HARTIKAINEN-SARKKA-2010", where=None, relation="background")
    @_source("REF-RASMUSSEN-WILLIAMS-2006", where=None, relation="background")
    def covariance(self, parameters: Sequence[float], lag: float) -> float:
        """Return the kernel value ``k(lag) = h' exp(F |lag|) P h``.

        Args:
            parameters: Positive parameters in the order of
                ``parameter_names``.
            lag: Time difference of either sign.

        Returns:
            The covariance of the process at two times ``lag`` apart.

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If a parameter is not positive and finite or ``lag``
                is not finite.

        Equation:
            [EQ-SUR-SSGP-001].

        References:
            [REF-HARTIKAINEN-SARKKA-2010], [REF-RASMUSSEN-WILLIAMS-2006].

        """
        if isinstance(lag, bool) or not isinstance(lag, Real):
            raise TypeError("lag must be a real number")
        gap = abs(float(lag))
        if not math.isfinite(gap):
            raise ValueError(f"lag must be finite, got {lag!r}")
        measurement, stationary, _, transition = self._builder(
            self._parameters(parameters)
        )
        image = _matvec(stationary, measurement)
        moved = _matvec(transition(gap), image)
        return float(_inner(measurement, moved))


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _nonnegative(value: object, name: str) -> float:
    """Return a finite nonnegative float.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is negative or not finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not (number >= 0.0 and math.isfinite(number)):
        raise ValueError(f"{name} must be nonnegative and finite, got {number}")
    return number


# -- small generic linear algebra (floats or dual numbers) -------------------


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.5, Algorithm 1.1.1",
    review="locator_checked",
    relation="background",
)
def _inner(left: Sequence[Any], right: Sequence[Any]) -> _Num:
    """Return the inner product of two vectors of generic numbers.

    References:
        [REF-GOLUB-VANLOAN-2013]. No equation of the registry is evaluated.

    """
    total: _Num = 0.0
    for a, b in zip(left, right, strict=True):
        total = total + a * b
    return total


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.6",
    review="locator_checked",
    relation="background",
)
def _matvec(matrix: _Mat, vector: Sequence[Any]) -> list[Any]:
    """Return ``matrix @ vector`` for generic numbers.

    References:
        [REF-GOLUB-VANLOAN-2013]. No equation of the registry is evaluated.

    """
    return [_inner(row, vector) for row in matrix]


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.12, Algorithm 1.1.6",
    review="locator_checked",
    relation="background",
)
def _matmul(left: _Mat, right: _Mat) -> _Mat:
    """Return ``left @ right`` for generic numbers.

    References:
        [REF-GOLUB-VANLOAN-2013]. No equation of the registry is evaluated.

    """
    columns = [[row[j] for row in right] for j in range(len(right[0]))]
    return [[_inner(row, column) for column in columns] for row in left]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _transpose(matrix: _Mat) -> _Mat:
    """Return the transpose.

    References:
        [REF-GOLUB-VANLOAN-2013]. No equation of the registry is evaluated.

    """
    return [list(column) for column in zip(*matrix, strict=True)]


@_equation("EQ-SUR-SSGP-004")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.3.6 (definition of the Kronecker product)",
    review="locator_checked",
    relation="background",
)
def _kron(left: _Mat, right: _Mat) -> _Mat:
    """Return the Kronecker product of two matrices.

    References:
        [EQ-SUR-SSGP-004], [REF-GOLUB-VANLOAN-2013].

    """
    return [
        [a * b for a in row_left for b in row_right]
        for row_left in left
        for row_right in right
    ]


# -- kernels -----------------------------------------------------------------


@_equation("EQ-SUR-SSGP-002")
@_equation("EQ-SUR-SSGP-003")
@_source("REF-HARTIKAINEN-SARKKA-2010", where=None, relation="background")
def _matern_builder(order: int) -> _Builder:
    """Return the builder of the Matern kernel with ``nu = order + 1/2``.

    References:
        [EQ-SUR-SSGP-002], [EQ-SUR-SSGP-003], [REF-HARTIKAINEN-SARKKA-2010].

    """
    size = order + 1
    nu = Fraction(2 * order + 1, 2)
    root = math.sqrt(2.0 * float(nu))
    # Spectral moments: m_(2s) = variance * lambda^(2s) * (1/2)_s / (nu - s)_s.
    ratios: list[float] = []
    for s in range(size):
        rising_half = Fraction(1)
        rising_nu = Fraction(1)
        for t in range(s):
            rising_half *= Fraction(1, 2) + t
            rising_nu *= nu - s + t
        ratios.append(float(rising_half / rising_nu))

    def build(parameters: Sequence[Any]) -> _Parts:
        """Assemble ``h``, ``P``, ``F`` and the transition for the parameters.

        References:
            [EQ-SUR-SSGP-002], [EQ-SUR-SSGP-003].

        """
        variance, length = parameters
        rate = root / length
        powers = [1.0]
        for _ in range(2 * size):
            powers.append(powers[-1] * rate)
        drift: _Mat = [[0.0] * size for _ in range(size)]
        for i in range(order):
            drift[i][i + 1] = 1.0
        for k in range(size):
            drift[order][k] = -math.comb(size, k) * powers[size - k]
        nilpotent: _Mat = [row[:] for row in drift]
        for i in range(size):
            nilpotent[i][i] = nilpotent[i][i] + rate
        stationary: _Mat = [[0.0] * size for _ in range(size)]
        for i in range(size):
            for j in range(size):
                if (i + j) % 2:
                    continue
                sign = -1.0 if ((i - j) // 2) % 2 else 1.0
                stationary[i][j] = (
                    sign * variance * powers[i + j] * ratios[(i + j) // 2]
                )
        measurement: list[Any] = [1.0] + [0.0] * order
        nilpotent_powers: list[_Mat] = [
            [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
        ]
        for _ in range(order):
            nilpotent_powers.append(_matmul(nilpotent_powers[-1], nilpotent))

        def transition(gap: float) -> _Mat:
            """Return ``exp(F gap) = exp(-rate gap) sum_k gap^k / k! N^k``.

            References:
                [EQ-SUR-SSGP-002].

            """
            decay = admath.exp(-rate * gap)
            result: _Mat = [[0.0] * size for _ in range(size)]
            weight = 1.0
            for k, power in enumerate(nilpotent_powers):
                if k:
                    weight = weight * gap / k
                if weight == 0.0:
                    break
                for i in range(size):
                    for j in range(size):
                        result[i][j] = result[i][j] + weight * power[i][j]
            return [[decay * value for value in row] for row in result]

        return measurement, stationary, drift, transition

    return build


@_equation("EQ-SUR-SSGP-002")
@_equation("EQ-SUR-SSGP-003")
@_source(
    "REF-HARTIKAINEN-SARKKA-2010",
    where="Section 4.1, Eq. (8) and the stable transfer function; Section 3, Eq. (5)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the half-integer Mat\u00e9rn realization through repeated stable "
        "poles and the stationary covariance equation."
    ),
)
@_source(
    "REF-RASMUSSEN-WILLIAMS-2006",
    where="Section 4.2.1, Eqs. (4.14)-(4.17)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Mat\u00e9rn covariance target for the half-integer state-space "
        "representations."
    ),
)
def matern_kernel(nu: float | Fraction) -> StateSpaceKernel:
    """Return the Matern kernel of half-integer smoothness in state-space form.

    ``k(tau) = variance * 2^(1 - nu) / Gamma(nu) * (sqrt(2 nu) |tau| / ell)^nu
    K_nu(sqrt(2 nu) |tau| / ell)``, which for ``nu = p + 1/2`` is an
    exponential times a polynomial of degree ``p``. The state holds the
    process and its first ``p`` derivatives.

    Args:
        nu: Smoothness ``1/2, 3/2, ..., 13/2``.

    Returns:
        The kernel, with the parameters ``("variance", "length_scale")``.

    Raises:
        TypeError: If ``nu`` is not a real number.
        ValueError: If ``nu`` is not one of the admissible half-integers.

    Equation:
        [EQ-SUR-SSGP-002], [EQ-SUR-SSGP-003].

    References:
        [REF-HARTIKAINEN-SARKKA-2010], [REF-RASMUSSEN-WILLIAMS-2006].

    """
    if isinstance(nu, bool) or not isinstance(nu, Real):
        raise TypeError("nu must be a real number")
    if not math.isfinite(nu):
        raise ValueError(
            "nu must be a half-integer between 1/2 and "
            f"{2 * _MAX_MATERN_ORDER + 1}/2, got {nu!r}"
        )
    doubled = Fraction(nu) * 2
    if (
        doubled.denominator != 1
        or doubled.numerator % 2 != 1
        or not 1 <= doubled.numerator <= 2 * _MAX_MATERN_ORDER + 1
    ):
        raise ValueError(
            "nu must be a half-integer between 1/2 and "
            f"{2 * _MAX_MATERN_ORDER + 1}/2, got {nu!r}"
        )
    order = (doubled.numerator - 1) // 2
    return StateSpaceKernel(
        name=f"matern({doubled.numerator}/2)",
        parameter_names=("variance", "length_scale"),
        state_dimension=order + 1,
        _builder=_matern_builder(order),
    )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_kernels(kernels: Sequence[object], operation: str) -> None:
    """Raise unless at least two state-space kernels are given.

    Raises:
        TypeError: If an argument is not a :class:`StateSpaceKernel`.
        ValueError: If fewer than two kernels are given.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if len(kernels) < 2:
        raise ValueError(f"a {operation} needs at least two kernels")
    for index, kernel in enumerate(kernels):
        if not isinstance(kernel, StateSpaceKernel):
            raise TypeError(
                f"argument {index} must be a StateSpaceKernel, got "
                f"{type(kernel).__name__}"
            )


@_equation("EQ-SUR-SSGP-004")
def _names(kernels: Sequence[StateSpaceKernel]) -> tuple[str, ...]:
    """Return the parameter names of the factors, prefixed by their position.

    References:
        Project naming convention for the parameters of the sums and products
        of [EQ-SUR-SSGP-004]. No equation is evaluated.

    """
    return tuple(
        f"{index}.{name}"
        for index, kernel in enumerate(kernels)
        for name in kernel.parameter_names
    )


@_equation("EQ-SUR-SSGP-004")
def _split(
    kernels: Sequence[StateSpaceKernel], parameters: Sequence[Any]
) -> list[_Parts]:
    """Build every factor from its slice of the parameter vector.

    References:
        [EQ-SUR-SSGP-004].

    """
    parts: list[_Parts] = []
    start = 0
    for kernel in kernels:
        stop = start + len(kernel.parameter_names)
        parts.append(kernel._builder(parameters[start:stop]))
        start = stop
    return parts


@_equation("EQ-SUR-SSGP-004")
def _block_diagonal(blocks: Sequence[_Mat]) -> _Mat:
    """Return the block-diagonal matrix of square blocks.

    References:
        [EQ-SUR-SSGP-004].

    """
    size = sum(len(block) for block in blocks)
    result: _Mat = [[0.0] * size for _ in range(size)]
    offset = 0
    for block in blocks:
        for i, row in enumerate(block):
            for j, value in enumerate(row):
                result[offset + i][offset + j] = value
        offset += len(block)
    return result


@_equation("EQ-SUR-SSGP-004")
@_source(
    "REF-RASMUSSEN-WILLIAMS-2006",
    where="Section 4.2.4, pp. 95-96",
    review="locator_checked",
    relation="background",
    note=(
        "Gives closure under sums of covariance kernels. The stacked "
        "independent state realization requires separate support."
    ),
)
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "No kernel addition via a block-diagonal stationary state-space "
        "construction was located in the cited edition."
    ),
)
@_scientific_method(
    "uncertis.sum_kernel", operation="uq.surrogate.state_space_kernel_composition"
)
def sum_kernel(*kernels: StateSpaceKernel) -> StateSpaceKernel:
    """Return the sum of kernels: independent states side by side.

    Args:
        *kernels: Two or more state-space kernels.

    Returns:
        The kernel ``k_1 + k_2 + ...``; its parameters are those of the
        terms in order, named ``"<position>.<name>"``.

    Raises:
        TypeError: If an argument is not a :class:`StateSpaceKernel`.
        ValueError: If fewer than two kernels are given.

    Equation:
        [EQ-SUR-SSGP-004].

    References:
        [REF-SARKKA-2013], [REF-RASMUSSEN-WILLIAMS-2006].

    """
    _check_kernels(kernels, "sum")
    terms = tuple(kernels)

    def build(parameters: Sequence[Any]) -> _Parts:
        """Stack the models of the terms.

        References:
            [EQ-SUR-SSGP-004].

        """
        parts = _split(terms, parameters)
        measurement = [value for part in parts for value in part[0]]
        stationary = _block_diagonal([part[1] for part in parts])
        drift = _block_diagonal([part[2] for part in parts])

        def transition(gap: float) -> _Mat:
            """Return the block-diagonal transition.

            References:
                [EQ-SUR-SSGP-004].

            """
            return _block_diagonal([part[3](gap) for part in parts])

        return measurement, stationary, drift, transition

    return StateSpaceKernel(
        name="(" + " + ".join(kernel.name for kernel in terms) + ")",
        parameter_names=_names(terms),
        state_dimension=sum(kernel.state_dimension for kernel in terms),
        _builder=build,
    )


@_equation("EQ-SUR-SSGP-004")
@_source(
    "REF-RASMUSSEN-WILLIAMS-2006",
    where="Section 4.2.4, pp. 95-96",
    review="locator_checked",
    relation="background",
    note=(
        "Gives closure under pointwise kernel products. The Kronecker "
        "state-space realization requires separate support."
    ),
)
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Gaussian filtering in the cited book does not derive the Kronecker-sum "
        "dynamics realizing the product of stationary kernels."
    ),
)
@_scientific_method(
    "uncertis.product_kernel", operation="uq.surrogate.state_space_kernel_composition"
)
def product_kernel(*kernels: StateSpaceKernel) -> StateSpaceKernel:
    """Return the product of kernels: the Kronecker product of the states.

    The state of the product of two kernels with states ``x_1`` and ``x_2``
    of independent processes is ``x_1 (x) x_2``; its drift is the Kronecker
    sum, its transition and stationary covariance the Kronecker products.
    The product of two Gaussian processes is not Gaussian; what is
    represented is the Gaussian process with the product kernel.

    Args:
        *kernels: Two or more state-space kernels.

    Returns:
        The kernel ``k_1 k_2 ...`` with a state of dimension
        ``r_1 r_2 ...``; its parameters are those of the factors in order.

    Raises:
        TypeError: If an argument is not a :class:`StateSpaceKernel`.
        ValueError: If fewer than two kernels are given.

    Equation:
        [EQ-SUR-SSGP-004].

    References:
        [REF-SARKKA-2013], [REF-RASMUSSEN-WILLIAMS-2006].

    """
    _check_kernels(kernels, "product")
    factors = tuple(kernels)

    def build(parameters: Sequence[Any]) -> _Parts:
        """Combine the models of the factors by Kronecker products.

        References:
            [EQ-SUR-SSGP-004].

        """
        parts = _split(factors, parameters)
        measurement, stationary, drift, _ = parts[0]
        for part in parts[1:]:
            left_identity: _Mat = [
                [1.0 if i == j else 0.0 for j in range(len(drift))]
                for i in range(len(drift))
            ]
            right_identity: _Mat = [
                [1.0 if i == j else 0.0 for j in range(len(part[2]))]
                for i in range(len(part[2]))
            ]
            first = _kron(drift, right_identity)
            second = _kron(left_identity, part[2])
            drift = [
                [a + b for a, b in zip(row, extra, strict=True)]
                for row, extra in zip(first, second, strict=True)
            ]
            measurement = [a * b for a in measurement for b in part[0]]
            stationary = _kron(stationary, part[1])

        def transition(gap: float) -> _Mat:
            """Return the Kronecker product of the transitions.

            References:
                [EQ-SUR-SSGP-004].

            """
            result = parts[0][3](gap)
            for part in parts[1:]:
                result = _kron(result, part[3](gap))
            return result

        return measurement, stationary, drift, transition

    size = 1
    for kernel in factors:
        size *= kernel.state_dimension
    return StateSpaceKernel(
        name="(" + " * ".join(kernel.name for kernel in factors) + ")",
        parameter_names=_names(factors),
        state_dimension=size,
        _builder=build,
    )


# -- data --------------------------------------------------------------------


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _timeline(
    times: Sequence[float], values: Sequence[float | None] | None
) -> tuple[list[float], list[float | None], list[int]]:
    """Validate the data and return them sorted by time.

    Returns:
        The sorted times, the values in that order and, for each sorted
        position, the index of the entry in the input.

    Raises:
        TypeError: If an argument is not a sequence of real numbers.
        ValueError: If the lengths differ, a time is not finite, or a value
            is neither finite nor ``None``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(times, str | bytes) or not isinstance(times, Sequence):
        raise TypeError("times must be a sequence of real numbers")
    stamps: list[float] = []
    for index, value in enumerate(times):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"times[{index}] must be a real number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"times[{index}] must be finite, got {number}")
        stamps.append(number)
    if values is None:
        data: list[float | None] = [None] * len(stamps)
    else:
        if isinstance(values, str | bytes) or not isinstance(values, Sequence):
            raise TypeError("values must be a sequence of real numbers or None")
        if len(values) != len(stamps):
            raise ValueError(
                f"values has {len(values)} entries for {len(stamps)} times"
            )
        data = []
        for index, entry in enumerate(values):
            if entry is None:
                data.append(None)
                continue
            if isinstance(entry, bool) or not isinstance(entry, Real):
                raise TypeError(f"values[{index}] must be a real number or None")
            number = float(entry)
            if not math.isfinite(number):
                raise ValueError(f"values[{index}] must be finite, got {number}")
            data.append(number)
    order = sorted(range(len(stamps)), key=lambda index: stamps[index])
    return [stamps[i] for i in order], [data[i] for i in order], order


@_equation("EQ-SUR-SSGP-005")
def _refuse_noiseless_repetition(
    times: Sequence[float], values: Sequence[float | None], noise: float
) -> None:
    """Refuse two observations at one time when there is no noise.

    The covariance matrix then has two equal rows. The times are sorted;
    entries without a value are not observations.

    Raises:
        ValueError: Naming the repeated time.

    References:
        [EQ-SUR-SSGP-005]. No equation is evaluated.

    """
    if noise != 0.0:
        return
    previous: float | None = None
    for time, value in zip(times, values, strict=True):
        if value is None:
            continue
        if previous is not None and time == previous:
            raise ValueError(
                f"two observations at time {time} with a zero noise variance: "
                "the covariance matrix has two equal rows and is singular. "
                "Give a positive noise variance or merge the observations"
            )
        previous = time


# -- filter ------------------------------------------------------------------


@dataclass
class _FilterRun:
    """Quantities of one forward pass of the filter.

    References:
        [EQ-SUR-SSGP-005].

    """

    log_likelihood: _Num
    observed: int
    filtered_means: list[list[Any]]
    filtered_covariances: list[_Mat]
    predicted_means: list[list[Any]]
    predicted_covariances: list[_Mat]
    transitions: list[_Mat | None]


@_equation("EQ-SUR-SSGP-005")
@_source(
    "REF-KALMAN-1960",
    where="Theorem 3, Eqs. (29)–(32)",
    review="locator_checked",
    relation="background",
)
@_source(
    "REF-SARKKA-2013",
    where="Section 4.3, Eq. (4.20)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (users.aalto.fi).",
)
def _run_filter(
    parts: _Parts,
    times: Sequence[float],
    values: Sequence[float | None],
    noise_variance: _Num,
    *,
    store: bool,
    check: bool,
) -> _FilterRun:
    """Run the Kalman filter of a stationary state-space model.

    The state starts from its stationary law. Between two times the mean is
    multiplied by the transition ``A`` and the covariance becomes
    ``P + A (C - P) A'``; an observation updates both in Joseph form.

    With ``check`` set, an innovation variance ``s = h' C h + r`` that is not
    above ``(n^2 + 2) eps (sum_ij |h_i P_ij h_j| + r)`` is refused: the
    predicted covariance ``C`` is a difference of matrices of the size of
    ``P``, so a value at that level is rounding residue.

    Raises:
        ValueError: If ``check`` is set and an innovation variance is not
            above that level.

    References:
        [EQ-SUR-SSGP-005], [REF-KALMAN-1960],
        [REF-SARKKA-2013, Section 4.3, Eq. (4.20)].

    """
    measurement, stationary, _, transition = parts
    size = len(measurement)
    mean: list[Any] = [0.0] * size
    covariance: _Mat = [row[:] for row in stationary]
    total: _Num = 0.0
    observed = 0
    run = _FilterRun(0.0, 0, [], [], [], [], [])
    level = 0.0
    if check:
        level = (
            (size * size + 2)
            * _EPSILON
            * (
                math.fsum(
                    abs(measurement[i] * stationary[i][j] * measurement[j])
                    for i in range(size)
                    for j in range(size)
                )
                + noise_variance
            )
        )
    previous: float | None = None
    for index, (time, value) in enumerate(zip(times, values, strict=True)):
        step_matrix: _Mat | None = None
        if previous is not None and time > previous:
            step_matrix = transition(time - previous)
            mean = _matvec(step_matrix, mean)
            deviation = [
                [c - p for c, p in zip(row, base, strict=True)]
                for row, base in zip(covariance, stationary, strict=True)
            ]
            moved = _matmul(_matmul(step_matrix, deviation), _transpose(step_matrix))
            covariance = [
                [p + m for p, m in zip(base, row, strict=True)]
                for base, row in zip(stationary, moved, strict=True)
            ]
        previous = time
        if store:
            run.transitions.append(step_matrix)
            run.predicted_means.append(mean[:])
            run.predicted_covariances.append([row[:] for row in covariance])
        if value is not None:
            image = _matvec(covariance, measurement)
            innovation_variance = _inner(measurement, image) + noise_variance
            if check and not innovation_variance > level:
                raise ValueError(
                    f"the innovation variance at sorted position {index} "
                    f"(time {time}) is {innovation_variance!r}, not above the "
                    f"rounding level {level!r}; with a zero noise variance, "
                    "repeated times or an exhausted prior variance leave "
                    "nothing to condition on"
                )
            residual = value - _inner(measurement, mean)
            gain = [entry / innovation_variance for entry in image]
            mean = [m + g * residual for m, g in zip(mean, gain, strict=True)]
            # Joseph form: (I - K h') C (I - K h')' + K r K'.
            reduce = [
                [
                    (1.0 if i == j else 0.0) - gain[i] * measurement[j]
                    for j in range(size)
                ]
                for i in range(size)
            ]
            covariance = _matmul(_matmul(reduce, covariance), _transpose(reduce))
            covariance = [
                [
                    covariance[i][j] + gain[i] * noise_variance * gain[j]
                    for j in range(size)
                ]
                for i in range(size)
            ]
            total = total - 0.5 * (
                _LOG_TWO_PI
                + admath.log(innovation_variance)
                + residual * residual / innovation_variance
            )
            observed += 1
        if store:
            run.filtered_means.append(mean[:])
            run.filtered_covariances.append([row[:] for row in covariance])
    run.log_likelihood = total
    run.observed = observed
    return run


@_equation("EQ-SUR-SSGP-005")
@_source(
    "REF-HARTIKAINEN-SARKKA-2010",
    where="Section 5, marginal-likelihood product after the smoothing equations",
    review="equation_read",
    relation="background",
    note=(
        "Computes the likelihood as a product of the Kalman one-step predictive "
        "terms, with a stationary initial state."
    ),
)
@_source(
    "REF-SARKKA-2013",
    where="Section 12.3, Theorem 12.3, Eqs. (12.38)-(12.41)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the exact Gaussian innovation likelihood conditional on the "
        "supplied state-space model."
    ),
)
@_scientific_method(
    "uncertis.state_space_gp_log_likelihood",
    operation="stats.inference.gaussian_process_log_likelihood",
)
def state_space_gp_log_likelihood(
    kernel: StateSpaceKernel,
    times: Sequence[float],
    values: Sequence[float | None],
    parameters: Sequence[float],
    noise_variance: float,
) -> float:
    """Return the log marginal likelihood of the data by the Kalman filter.

    ``log p(y) = -1/2 sum_k (log(2 pi s_k) + e_k^2 / s_k)`` with the
    innovations ``e_k`` and their variances ``s_k``; the sum runs over the
    observed entries.

    Args:
        kernel: The kernel.
        times: Observation times, in any order; equal times are admitted.
        values: Observations; ``None`` marks a missing one.
        parameters: Positive kernel parameters in the order of
            ``kernel.parameter_names``.
        noise_variance: Variance of the independent observation noise,
            nonnegative.

    Returns:
        The log likelihood of the observed values under the zero-mean
        process plus noise.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a parameter is not admissible, the data are not
            finite, or an innovation variance is not positive.

    Equation:
        [EQ-SUR-SSGP-005].

    References:
        [REF-HARTIKAINEN-SARKKA-2010], [REF-SARKKA-2013].

    """
    if not isinstance(kernel, StateSpaceKernel):
        raise TypeError("kernel must be a StateSpaceKernel")
    noise = _nonnegative(noise_variance, "noise_variance")
    stamps, data, _ = _timeline(times, values)
    _refuse_noiseless_repetition(stamps, data, noise)
    parts = kernel._builder(kernel._parameters(parameters))
    run = _run_filter(parts, stamps, data, noise, store=False, check=True)
    return float(run.log_likelihood)


@_equation("EQ-SUR-SSGP-005")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4 and p. 36",
    review="locator_checked",
    relation="background",
    note=(
        "Gives propagation of vector tangents through a scalar likelihood "
        "computation. The state-space filtering model is separately sourced."
    ),
)
@_source(
    "REF-HARTIKAINEN-SARKKA-2010",
    where="Section 5, final paragraph",
    review="locator_checked",
    relation="background",
    note=(
        "Identifies the recursive likelihood gradient and explicitly omits its "
        "equations. The implemented dual-number differentiation has separate "
        "attribution."
    ),
)
@_scientific_method(
    "uncertis.state_space_gp_log_likelihood_gradient",
    operation="stats.inference.gaussian_process_log_likelihood",
)
def state_space_gp_log_likelihood_gradient(
    kernel: StateSpaceKernel,
    times: Sequence[float],
    values: Sequence[float | None],
    log_parameters: Sequence[float],
    log_noise_variance: float,
) -> tuple[float, tuple[float, ...]]:
    """Return the log likelihood and its gradient in the log parameters.

    The filter is run on forward-mode dual numbers, so the gradient is the
    derivative of the computed likelihood, exact up to rounding; no
    difference quotient is taken. The cost is that of one filter pass times
    one plus the number of parameters.

    Args:
        kernel: The kernel.
        times: Observation times.
        values: Observations; ``None`` marks a missing one.
        log_parameters: Logarithms of the kernel parameters.
        log_noise_variance: Logarithm of the noise variance.

    Returns:
        The log likelihood and the gradient with respect to
        ``(log_parameters..., log_noise_variance)``.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the data are not finite, an exponential overflows,
            or an innovation variance is not positive.

    Equation:
        [EQ-SUR-SSGP-005].

    References:
        [REF-HARTIKAINEN-SARKKA-2010], [REF-GRIEWANK-WALTHER-2008].

    """
    if not isinstance(kernel, StateSpaceKernel):
        raise TypeError("kernel must be a StateSpaceKernel")
    if isinstance(log_parameters, str | bytes) or not isinstance(
        log_parameters, Sequence
    ):
        raise TypeError("log_parameters must be a sequence of real numbers")
    count = len(kernel.parameter_names)
    if len(log_parameters) != count:
        raise ValueError(
            f"the kernel {kernel.name} takes {count} parameters, got "
            f"{len(log_parameters)}"
        )
    point: list[float] = []
    for index, value in enumerate([*log_parameters, log_noise_variance]):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"log parameter {index} must be a real number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"log parameter {index} must be finite, got {number}")
        point.append(number)
    try:
        natural = [math.exp(v) for v in point]
    except OverflowError as error:
        raise ValueError("a log parameter is too large to exponentiate") from error
    # The plain pass validates the data and the innovation variances.
    state_space_gp_log_likelihood(
        kernel, times, values, natural[:count], natural[count]
    )
    stamps, data, _ = _timeline(times, values)

    def objective(theta: tuple[Any, ...]) -> Any:
        """Evaluate the likelihood on dual numbers.

        References:
            [EQ-SUR-SSGP-005].

        """
        positive = [admath.exp(v) for v in theta]
        parts = kernel._builder(positive[:count])
        run = _run_filter(
            parts, stamps, data, positive[count], store=False, check=False
        )
        return run.log_likelihood

    value, gradient = value_and_gradient(objective, point)
    return float(value), tuple(float(g) for g in gradient)


@dataclass(frozen=True)
class StateSpaceGPPosterior:
    """Posterior of the latent process from the filter and the smoother.

    Attributes:
        times: The observation times, in the order they were given.
        mean: Posterior mean of the latent process at ``times``.
        variance: Posterior variance of the latent process at ``times``
            (without the observation noise). Values are reported as
            computed; rounding can leave a tiny negative number where the
            true variance is zero.
        query_times: The query times, in the order they were given.
        query_mean: Posterior mean at ``query_times``.
        query_variance: Posterior variance at ``query_times``.
        log_likelihood: Log marginal likelihood of the observed values.
        observed: Number of observed (not missing) values.
        state_dimension: Dimension of the state.

    Equation:
        [EQ-SUR-SSGP-006].

    References:
        [REF-RAUCH-TUNG-STRIEBEL-1965], [REF-HARTIKAINEN-SARKKA-2010].

    """

    times: tuple[float, ...]
    mean: tuple[float, ...]
    variance: tuple[float, ...]
    query_times: tuple[float, ...]
    query_mean: tuple[float, ...]
    query_variance: tuple[float, ...]
    log_likelihood: float
    observed: int
    state_dimension: int


@_equation("EQ-SUR-SSGP-005")
@_equation("EQ-SUR-SSGP-006")
@_source("REF-RAUCH-TUNG-STRIEBEL-1965", where=None, relation="background")
@_source(
    "REF-SARKKA-2013",
    where="Section 4.3, Theorem 4.2; Section 8.2, Theorem 8.2",
    review="locator_checked",
    relation="background",
    note=(
        "Gives latent state filtering and fixed-interval smoothing. The "
        "conversion from a GP covariance kernel to state-space form is "
        "separate."
    ),
)
@_scientific_method(
    "uncertis.state_space_gp_posterior", operation="uq.surrogates.gp_posterior"
)
def state_space_gp_posterior(
    kernel: StateSpaceKernel,
    times: Sequence[float],
    values: Sequence[float | None],
    parameters: Sequence[float],
    noise_variance: float,
    *,
    query_times: Sequence[float] | None = None,
) -> StateSpaceGPPosterior:
    """Return the posterior of the latent process by filtering and smoothing.

    The query times are merged into the timeline as unobserved instants, so
    one forward and one backward pass give the posterior at the data and at
    the queries, inside and outside the range of the data.

    Args:
        kernel: The kernel.
        times: Observation times, in any order.
        values: Observations; ``None`` marks a missing one.
        parameters: Positive kernel parameters.
        noise_variance: Variance of the observation noise, nonnegative.
        query_times: Further times at which the posterior is wanted.

    Returns:
        The posterior moments and the log likelihood.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a parameter is not admissible, the data are not
            finite, an innovation variance is not positive, or a predicted
            covariance is not positive definite in the smoother (which a
            zero noise variance can cause).

    Equation:
        [EQ-SUR-SSGP-005], [EQ-SUR-SSGP-006].

    References:
        [REF-RAUCH-TUNG-STRIEBEL-1965], [REF-SARKKA-2013].

    """
    if not isinstance(kernel, StateSpaceKernel):
        raise TypeError("kernel must be a StateSpaceKernel")
    noise = _nonnegative(noise_variance, "noise_variance")
    stamps, data, order = _timeline(times, values)
    _refuse_noiseless_repetition(stamps, data, noise)
    queries: Sequence[float] = () if query_times is None else query_times
    query_stamps, _, query_order = _timeline(queries, None)
    count = len(stamps)
    merged = sorted(
        [(time, 0, index) for index, time in enumerate(stamps)]
        + [(time, 1, index) for index, time in enumerate(query_stamps)]
    )
    all_times = [item[0] for item in merged]
    all_values: list[float | None] = [
        data[item[2]] if item[1] == 0 else None for item in merged
    ]
    parts = kernel._builder(kernel._parameters(parameters))
    measurement = cast(list[float], parts[0])
    run = _run_filter(parts, all_times, all_values, noise, store=True, check=True)
    total = len(all_times)
    size = len(measurement)
    smoothed_means: list[list[float]] = [[] for _ in range(total)]
    smoothed_covariances: list[list[list[float]]] = [[] for _ in range(total)]
    if total:
        smoothed_means[-1] = cast(list[float], run.filtered_means[-1])
        smoothed_covariances[-1] = cast(list[list[float]], run.filtered_covariances[-1])
    for index in range(total - 2, -1, -1):
        filtered_mean = cast(list[float], run.filtered_means[index])
        filtered = cast(list[list[float]], run.filtered_covariances[index])
        step_matrix = run.transitions[index + 1]
        if step_matrix is None:
            # Equal times: the two instants carry one state. The later one
            # has seen every observation of both; pass its posterior back.
            smoothed_means[index] = smoothed_means[index + 1]
            smoothed_covariances[index] = smoothed_covariances[index + 1]
            continue
        predicted_mean = cast(list[float], run.predicted_means[index + 1])
        predicted = cast(list[list[float]], run.predicted_covariances[index + 1])
        try:
            factor = cholesky(tuple(tuple(row) for row in predicted))
        except ValueError as error:
            raise ValueError(
                f"the predicted covariance at time {all_times[index + 1]} is not "
                "positive definite, so the smoother gain does not exist; a "
                "zero noise variance with a state of dimension above one can "
                "cause this"
            ) from error
        # gain' = predicted^-1 (A filtered), column by column.
        cross = _matmul(step_matrix, filtered)
        columns = [
            cholesky_solve(factor, tuple(cross[i][j] for i in range(size)))
            for j in range(size)
        ]
        gain = [[columns[i][k] for k in range(size)] for i in range(size)]
        shift = [
            s - p
            for s, p in zip(smoothed_means[index + 1], predicted_mean, strict=True)
        ]
        smoothed_means[index] = [
            m + math.fsum(g * d for g, d in zip(row, shift, strict=True))
            for m, row in zip(filtered_mean, gain, strict=True)
        ]
        difference = [
            [s - p for s, p in zip(row, base, strict=True)]
            for row, base in zip(
                smoothed_covariances[index + 1], predicted, strict=True
            )
        ]
        correction = _matmul(_matmul(gain, difference), _transpose(gain))
        smoothed_covariances[index] = [
            [f + c for f, c in zip(row, extra, strict=True)]
            for row, extra in zip(filtered, correction, strict=True)
        ]
    mean = [0.0] * count
    variance = [0.0] * count
    query_mean = [0.0] * len(query_stamps)
    query_variance = [0.0] * len(query_stamps)
    for position, (_, kind, index) in enumerate(merged):
        value = float(_inner(measurement, smoothed_means[position]))
        spread = float(
            _inner(measurement, _matvec(smoothed_covariances[position], measurement))
        )
        if kind == 0:
            mean[order[index]] = value
            variance[order[index]] = spread
        else:
            query_mean[query_order[index]] = value
            query_variance[query_order[index]] = spread
    original_times = [0.0] * count
    for sorted_position, source in enumerate(order):
        original_times[source] = stamps[sorted_position]
    original_queries = [0.0] * len(query_stamps)
    for sorted_position, source in enumerate(query_order):
        original_queries[source] = query_stamps[sorted_position]
    return StateSpaceGPPosterior(
        times=tuple(original_times),
        mean=tuple(mean),
        variance=tuple(variance),
        query_times=tuple(original_queries),
        query_mean=tuple(query_mean),
        query_variance=tuple(query_variance),
        log_likelihood=float(run.log_likelihood),
        observed=run.observed,
        state_dimension=size,
    )


# -- semiseparable route -----------------------------------------------------


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _observed(
    times: Sequence[float], values: Sequence[float | None]
) -> tuple[list[float], list[float]]:
    """Return the sorted times and values of the observed entries.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    stamps, data, _ = _timeline(times, values)
    kept = [(t, v) for t, v in zip(stamps, data, strict=True) if v is not None]
    return [t for t, _ in kept], [v for _, v in kept]


@_equation("EQ-SUR-SSGP-007")
@_source(
    "REF-FOREMAN-MACKEY-2017",
    where="arXiv:1703.09710, Section 5.2, Eq. (42)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source(
    "REF-HARTIKAINEN-SARKKA-2010",
    where="Section 3, Eqs. (4)-(5); Section 5",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the time-lag covariance through matrix exponentials and Gaussian "
        "observation noise. It does not derive the semiseparable storage or "
        "factorization."
    ),
)
@_scientific_method(
    "uncertis.semiseparable_gp_covariance",
    operation="uq.surrogates.state_space_gp_covariance",
)
def semiseparable_gp_covariance(
    kernel: StateSpaceKernel,
    times: Sequence[float],
    parameters: Sequence[float],
    noise_variance: float,
) -> SymmetricSemiseparable:
    """Return the covariance of the observations as a semiseparable matrix.

    For sorted times ``t_0 <= t_1 <= ...`` the matrix
    ``K_ij = k(t_i - t_j) + noise_variance * [i = j]`` has the generators
    ``u_i = h``, ``v_j = P h`` and the transitions ``exp(F (t_(k+1) -
    t_k))``, and the diagonal ``h' P h + noise_variance``.

    Args:
        kernel: The kernel.
        times: Observation times; the matrix is indexed by the sorted
            times.
        parameters: Positive kernel parameters.
        noise_variance: Variance of the observation noise, nonnegative.

    Returns:
        The matrix, of order ``len(times)`` and generator rank
        ``kernel.state_dimension``.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a parameter is not admissible, a time is not finite
            or no time is given.

    Equation:
        [EQ-SUR-SSGP-007].

    References:
        [REF-FOREMAN-MACKEY-2017, arXiv:1703.09710, Section 5.2, Eq. (42)],
        [REF-HARTIKAINEN-SARKKA-2010].

    """
    if not isinstance(kernel, StateSpaceKernel):
        raise TypeError("kernel must be a StateSpaceKernel")
    noise = _nonnegative(noise_variance, "noise_variance")
    stamps, _, _ = _timeline(times, None)
    if not stamps:
        raise ValueError("times must not be empty")
    measurement, stationary, _, transition = kernel._builder(
        kernel._parameters(parameters)
    )
    right = [float(v) for v in _matvec(stationary, measurement)]
    left = [float(v) for v in measurement]
    variance = float(_inner(measurement, right))
    transitions = [
        transition(later - earlier)
        for earlier, later in zip(stamps, stamps[1:], strict=False)
    ]
    return SymmetricSemiseparable(
        [variance + noise] * len(stamps),
        [left] * len(stamps),
        [right] * len(stamps),
        transitions,
    )


@_equation("EQ-SUR-SSGP-007")
@_source(
    "REF-FOREMAN-MACKEY-2017",
    where="arXiv:1703.09710, Section 2, Eq. (3)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source(
    "REF-RASMUSSEN-WILLIAMS-2006",
    where="Section 2.2, Eq. (2.30)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the dense Gaussian marginal-likelihood expression computed here "
        "by semiseparable factorization. The factorization is separately "
        "sourced."
    ),
)
@_scientific_method(
    "uncertis.semiseparable_gp_log_likelihood",
    operation="stats.inference.gaussian_process_log_likelihood",
)
def semiseparable_gp_log_likelihood(
    kernel: StateSpaceKernel,
    times: Sequence[float],
    values: Sequence[float | None],
    parameters: Sequence[float],
    noise_variance: float,
) -> float:
    """Return the log marginal likelihood by a semiseparable factorization.

    With ``K = L D L'`` and ``z = L^-1 y``,
    ``log p(y) = -1/2 (sum_i z_i^2 / D_i + sum_i log D_i + n log(2 pi))``.
    Missing values are left out of the matrix.

    Args:
        kernel: The kernel.
        times: Observation times, in any order.
        values: Observations; ``None`` marks a missing one.
        parameters: Positive kernel parameters.
        noise_variance: Variance of the observation noise, nonnegative.

    Returns:
        The log likelihood of the observed values.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a parameter is not admissible, the data are not
            finite, or the covariance matrix is not positive definite (the
            failing pivot is named; nothing is added to the diagonal).

    Equation:
        [EQ-SUR-SSGP-007].

    References:
        [REF-FOREMAN-MACKEY-2017, arXiv:1703.09710, Section 2, Eq. (3)],
        [REF-RASMUSSEN-WILLIAMS-2006].

    """
    stamps, data = _observed(times, values)
    if not stamps:
        if not isinstance(kernel, StateSpaceKernel):
            raise TypeError("kernel must be a StateSpaceKernel")
        kernel._parameters(parameters)
        _nonnegative(noise_variance, "noise_variance")
        return 0.0
    matrix = semiseparable_gp_covariance(kernel, stamps, parameters, noise_variance)
    _refuse_noiseless_repetition(
        stamps, data, _nonnegative(noise_variance, "noise_variance")
    )
    factor = matrix.factor()
    whitened = factor.solve_lower(data)
    quadratic = math.fsum(
        cast(float, z) * cast(float, z) / cast(float, d)
        for z, d in zip(whitened, factor.pivots, strict=True)
    )
    return -0.5 * (quadratic + factor.log_determinant() + len(stamps) * _LOG_TWO_PI)
