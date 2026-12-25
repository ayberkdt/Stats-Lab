"""Time-domain covariance of the output of an IIR cascade with uncertain sections.

A filter above second order is run as a cascade of second-order sections
(:class:`uncertis.measurement.dynamics.armax.SecondOrderSection`). When the section
coefficients ``theta = (b_0, b_1, b_2, a_1, a_2)`` of every section are
uncertain, the output record ``y_0 .. y_(N-1)`` of a given input from rest is
a smooth function of ``theta`` and the first-order law of propagation of
uncertainty gives its covariance in the time domain.

The sensitivity of the output is a recursion over the sections (derived
here, [EQ-MEAS-SIG-080]). With ``y^(s) = F_s(theta_s) y^(s-1)`` the output of
section ``s`` and ``y^(0) = x``:

- the derivative of ``y^(s)`` with respect to the coefficients of section
  ``s`` itself is the tangent recursion of the section run on its input
  ``y^(s-1)``;
- the derivative with respect to the coefficients of an earlier section ``k``
  is the section filter applied to the derivative of the previous output,
  ``d y^(s) / d theta_k = F_s (d y^(s-1) / d theta_k)``, because the section
  is linear in its input and starts from rest.

The Jacobian ``J = d y / d theta`` of the whole cascade (``N`` by ``5 S``)
then gives the covariance of the output ``J U J'`` for a coefficient
covariance ``U``, the cross-covariance between the output and the
coefficients ``Cov(y, theta) = J U`` and the joint covariance of the pair
[EQ-MEAS-SIG-081]. A covariance of the input signal, independent of the
coefficients, adds ``H S_x H'`` with ``H`` the product of the section
matrices; it is evaluated by filtering the columns and then the rows of
``S_x``, never forming ``H``.

The statements are first order in the coefficient error: the output is not
linear in the coefficients, a coefficient covariance with a large standard
uncertainty relative to the distance to an unstable denominator is outside
the reach of the formula, and nothing is stabilized.

Complexity and memory: ``O(5 S^2 N)`` time for the Jacobian, ``O(N^2)``
memory for the covariance, ``O(S N^2)`` time for an input covariance;
``max_samples`` (default 2000) refuses larger records. The code is pure Python.

References:
    [EQ-MEAS-SIG-080], [EQ-MEAS-SIG-081], [REF-LINK-ELSTER-2009],
    [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.measurement.dynamics.armax import SecondOrderSection, _check_sections
from uncertis.measurement.dynamics.dynamic_calibration import _covariance, _iir_run
from uncertis.numerics.linalg import Matrix, Vector, as_vector, sandwich

__all__ = [
    "CascadeCovariance",
    "cascade_covariance",
    "cascade_sensitivity",
]

_COEFFICIENTS_PER_SECTION = 5


@dataclass(frozen=True)
class CascadeCovariance:
    """Output of an IIR cascade with the covariance from its coefficients.

    Attributes:
        output: Output samples ``y`` of the cascade from rest.
        jacobian: ``N`` by ``5 S`` matrix ``d y / d theta``, columns in the
            order ``(b_0, b_1, b_2, a_1, a_2)`` of section 0, then section 1.
        coefficient_covariance: The part ``J U J'`` from the coefficients.
        input_covariance: The part ``H S_x H'`` from the signal (zero without
            a signal covariance).
        covariance: Total output covariance, the sum of the two parts.
        parameter_covariance: The coefficient covariance ``U`` that was used.
        cross_covariance: ``N`` by ``5 S`` matrix ``Cov(y, theta) = J U``.
        stable: Whether every section has both poles inside the unit circle.

    References:
        [EQ-MEAS-SIG-081].

    """

    output: Vector
    jacobian: Matrix
    coefficient_covariance: Matrix
    input_covariance: Matrix
    covariance: Matrix
    parameter_covariance: Matrix
    cross_covariance: Matrix
    stable: bool

    @property
    @_equation("EQ-MEAS-SIG-081")
    def standard_uncertainties(self) -> Vector:
        """Return the square roots of the diagonal of the total covariance.

        Returns:
            One standard uncertainty per output sample.

        References:
            [EQ-MEAS-SIG-081].

        """
        return tuple(
            math.sqrt(max(row[i], 0.0)) for i, row in enumerate(self.covariance)
        )

    @_equation("EQ-MEAS-SIG-081")
    def joint_covariance(self) -> Matrix:
        """Return the covariance of the stacked vector ``(y, theta)``.

        Returns:
            The ``(N + 5 S)`` square block matrix ``[[C_y, J U], [U J', U]]``
            with ``C_y`` the total output covariance.

        References:
            [EQ-MEAS-SIG-081].

        """
        n = len(self.output)
        p = len(self.parameter_covariance)
        top = tuple(
            tuple(self.covariance[i]) + tuple(self.cross_covariance[i])
            for i in range(n)
        )
        bottom = tuple(
            tuple(self.cross_covariance[i][j] for i in range(n))
            + tuple(self.parameter_covariance[j])
            for j in range(p)
        )
        return top + bottom


@_equation("EQ-MEAS-SIG-080")
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
def _run_section(b: Sequence[float], a: Sequence[float], x: Sequence[float]) -> Vector:
    """Run one second-order section on a record from rest.

    The recursion is ``y_t = b_0 x_t + s1``, ``s1 <- b_1 x_t - a_1 y_t + s2``,
    ``s2 <- b_2 x_t - a_2 y_t`` (transposed direct form II).

    Args:
        b: Numerator ``(b_0, b_1, b_2)``.
        a: Denominator tail ``(a_1, a_2)``.
        x: Input samples.

    Returns:
        The output samples.

    References:
        [EQ-MEAS-SIG-080], [REF-LINK-ELSTER-2009].

    """
    s1 = s2 = 0.0
    out: list[float] = []
    for xt in x:
        yt = b[0] * xt + s1
        s1 = b[1] * xt - a[0] * yt + s2
        s2 = b[2] * xt - a[1] * yt
        out.append(yt)
    return tuple(out)


@_equation("EQ-MEAS-SIG-080")
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.cascade_sensitivity", operation="measurement.dynamics.filter_sensitivity"
)
def cascade_sensitivity(
    sections: Sequence[SecondOrderSection], x: Sequence[float]
) -> tuple[Vector, Matrix]:
    """Return the cascade output and its Jacobian in every section coefficient.

    Section ``s`` is run on the output of section ``s - 1`` with the tangent
    recursion for its own coefficients, and the derivatives with respect to
    all earlier coefficients are passed through its (linear) filter
    [EQ-MEAS-SIG-080].

    Args:
        sections: The sections, applied in order from rest.
        x: Input samples (known exactly).

    Returns:
        ``(y, J)`` with ``J[t][p] = d y_t / d theta_p`` and ``theta`` ordered
        ``(b_0, b_1, b_2, a_1, a_2)`` of section 0, then section 1, and so on.

    Raises:
        ValueError: If there is no section, a coefficient or sample is not
            finite, or the record is empty.

    Equation:
        [EQ-MEAS-SIG-080].

    References:
        [REF-LINK-ELSTER-2009].

    """
    secs = _check_sections(sections)
    signal = as_vector(x, name="x")
    n = len(signal)
    if n < 1:
        raise ValueError("x must be non-empty")
    columns: list[Vector] = []
    current: Vector = signal
    for s in secs:
        passed = [_run_section(s.b, s.a, col) for col in columns]
        out, own = _iir_run(s.b, s.a, current, (0.0, 0.0))
        own_columns = [tuple(own[t][p] for t in range(n)) for p in range(5)]
        columns = passed + own_columns
        current = out
    jac = tuple(tuple(col[t] for col in columns) for t in range(n))
    return current, jac


@_equation("EQ-MEAS-SIG-081")
def _filter_columns(
    b: Sequence[float], a: Sequence[float], matrix: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Apply a section to every column of a matrix, ``F M``.

    Args:
        b: Numerator of the section.
        a: Denominator tail of the section.
        matrix: ``N`` by ``N`` matrix.

    Returns:
        ``F M`` as lists of rows.

    References:
        [EQ-MEAS-SIG-081].

    """
    size = len(matrix)
    cols = [
        _run_section(b, a, [matrix[i][j] for i in range(size)]) for j in range(size)
    ]
    return [[cols[j][i] for j in range(size)] for i in range(size)]


@_equation("EQ-MEAS-SIG-081")
def _input_covariance(
    sections: Sequence[SecondOrderSection], signal_covariance: Matrix
) -> Matrix:
    """Return ``H S_x H'`` for the cascade matrix ``H`` without forming it.

    Args:
        sections: The sections.
        signal_covariance: ``N`` by ``N`` covariance ``S_x``.

    Returns:
        The covariance of the output caused by the signal.

    References:
        [EQ-MEAS-SIG-081].

    """
    current = [list(row) for row in signal_covariance]
    for s in sections:
        left = _filter_columns(s.b, s.a, current)
        # (M F')_(i, .) is the section applied to row i of M.
        current = [list(_run_section(s.b, s.a, row)) for row in left]
    return tuple(tuple(row) for row in current)


@_equation("EQ-MEAS-SIG-080")
@_equation("EQ-MEAS-SIG-081")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the quadratic covariance form underlying each linear-filter "
        "output; the time-domain cascade is local."
    ),
)
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.cascade_covariance",
    operation="measurement.dynamics.iir_cascade_uncertainty",
)
def cascade_covariance(
    sections: Sequence[SecondOrderSection],
    x: Sequence[float],
    coefficient_covariance: Sequence[Sequence[float]] | None = None,
    *,
    signal_covariance: Sequence[Sequence[float]] | None = None,
    max_samples: int = 2000,
) -> CascadeCovariance:
    """Return the output of an IIR cascade and its time-domain covariance.

    With the coefficient covariance ``U`` (the order of
    :func:`cascade_sensitivity`) the output covariance is ``J U J'`` to first
    order and the cross-covariance with the coefficients is ``J U``; a signal
    covariance ``S_x``, independent of the coefficients, adds ``H S_x H'`` to
    the output covariance and nothing to the cross-covariance. Without
    ``U`` the coefficient part and the cross-covariance are exactly zero.

    Args:
        sections: The sections, applied in order from rest.
        x: Input samples.
        coefficient_covariance: Optional ``5 S`` by ``5 S`` covariance of the
            coefficients.
        signal_covariance: Optional ``N`` by ``N`` covariance of the input.
        max_samples: Largest accepted ``N`` (memory guard).

    Returns:
        A :class:`CascadeCovariance`.

    Raises:
        ValueError: If the sections or record are invalid, a covariance has
            the wrong shape, is not symmetric or has a negative variance, or
            ``N`` exceeds ``max_samples``.

    Equation:
        [EQ-MEAS-SIG-081].

    References:
        [EQ-MEAS-SIG-080], [REF-JCGM-100-2008], [REF-LINK-ELSTER-2009].

    """
    integer_at_least(max_samples, "max_samples", 0)
    secs = _check_sections(sections)
    n = len(as_vector(x, name="x"))
    if n > max_samples:
        raise ValueError(
            f"{n} samples exceed max_samples = {max_samples}: the covariance "
            "is dense and needs O(N^2) memory"
        )
    dim = _COEFFICIENTS_PER_SECTION * len(secs)
    if coefficient_covariance is None:
        theta_cov: Matrix = tuple((0.0,) * dim for _ in range(dim))
    else:
        theta_cov = _covariance(coefficient_covariance, dim, "coefficient_covariance")
    output, jac = cascade_sensitivity(secs, x)
    cross = tuple(
        tuple(
            math.fsum(jac[t][k] * theta_cov[k][p] for k in range(dim))
            for p in range(dim)
        )
        for t in range(n)
    )
    from_theta = sandwich(jac, theta_cov)
    if signal_covariance is None:
        from_signal: Matrix = tuple((0.0,) * n for _ in range(n))
    else:
        from_signal = _input_covariance(
            secs, _covariance(signal_covariance, n, "signal_covariance")
        )
    total = tuple(
        tuple(from_theta[i][j] + from_signal[i][j] for j in range(n)) for i in range(n)
    )
    return CascadeCovariance(
        output=output,
        jacobian=jac,
        coefficient_covariance=from_theta,
        input_covariance=from_signal,
        covariance=total,
        parameter_covariance=theta_cov,
        cross_covariance=cross,
        stable=all(s.stable for s in secs),
    )
