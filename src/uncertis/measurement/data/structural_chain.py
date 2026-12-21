"""A third mode, Rayleigh damping and a discrepancy term for the modal chain.

``measurement.laboratories.TwoDofChain`` is the closed-form fixed-free chain
of two masses behind laboratory 4. This module adds three things and changes
nothing in that class or in the laboratory outputs. Every formula is derived
here and checked in the tests by an independent route; the closed form of the
uniform chain is classical and was not read for this work.

``ThreeDofChain``
    the fixed-free chain ``wall -k1- m1 -k2- m2 -k3- m3``: natural
    frequencies and mass-normalised shapes from the generalised symmetric
    eigenproblem, the gradient of every eigenvalue with respect to the three
    stiffnesses and the three masses, the first-order covariance of the
    frequencies for a covariance of the parameters, and the two rigid
    limits: ``k3 -> infinity`` at a fixed ``m3`` gives the two-mass chain
    with the second mass ``m2 + m3`` (error of order ``1 / k3``), and
    ``m3 -> 0`` at a fixed ``k3`` gives the two-mass chain of masses
    ``m1, m2`` (error of order ``m3``) [EQ-MEAS-LAB-120],
    [EQ-MEAS-LAB-121], [EQ-MEAS-LAB-122].
``rayleigh_damping_ratios`` and ``rayleigh_coefficients``
    proportional damping ``C = alpha M + beta K``, whose modal ratios are
    ``zeta_j = alpha / (2 omega_j) + beta omega_j / 2``, and the two
    coefficients that give two prescribed ratios [EQ-MEAS-LAB-123].
``calibrate_chain_modal``
    the calibration of the three stiffness scalings (and, if asked, of the
    two Rayleigh coefficients) from measured frequencies and damping ratios
    with an additive zero-mean Gaussian discrepancy of stated scale on every
    datum: the discrepancy is marginalised, the model is linearised, and the
    posterior of the parameters and of the discrepancies is Gaussian
    [EQ-MEAS-LAB-124], [EQ-MEAS-LAB-125].

Assumptions:
    Lumped masses on springs fixed at one end; known masses; independent
    reading errors of known standard deviation; a discrepancy that is
    independent of the reading error and of the parameters; first-order
    (linearised) uncertainty; simple eigenvalues.

Common pitfalls:
    - The posterior is a linearisation: with large relative errors in the
      frequencies the covariance understates the nonlinear spread.
    - Ignoring a discrepancy that is present makes the posterior too narrow;
      a stated scale of zero is the no-discrepancy fit and is exact only if
      the model is.
    - Rayleigh coefficients fitted to three damping ratios with two free
      numbers leave one degree of freedom; a poor fit of the ratios is a
      model error, not noise.

References:
    [REF-JCGM-100-2008], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.inverse.identification.modal import generalized_eigen
from uncertis.measurement.data.laboratories import TwoDofChain
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    inverse_spd,
    matmul,
    matvec,
    transpose,
)

_PARAMETERS = ("k1", "k2", "k3", "m1", "m2", "m3")
_MAX_ITERATIONS = 100
_MIN_DAMPING = 1e-14
_MAX_DAMPING = 1e12
_STEP_TOLERANCE = 1e-12

# ------------------------------------------------------ three-mass chain


@dataclass(frozen=True)
class ThreeDofModes:
    """Modes of a three-mass chain.

    Attributes:
        eigenvalues: ``omega^2`` in ascending order.
        omega: Natural frequencies (rad/s) in ascending order.
        shapes: Mass-normalised shapes (``phi^T M phi = 1``), one tuple per
            mode, largest component positive.

    References:
        [EQ-MEAS-LAB-120].

    """

    eigenvalues: tuple[float, float, float]
    omega: tuple[float, float, float]
    shapes: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]


@dataclass(frozen=True)
class ThreeDofChain:
    """Fixed-free chain ``wall -k1- m1 -k2- m2 -k3- m3``.

    Args:
        m1: First mass (kg), positive.
        m2: Second mass (kg), positive.
        m3: Third mass (kg), positive.
        k1: Stiffness of the wall spring (N/m), positive.
        k2: Stiffness between the first and second mass, positive.
        k3: Stiffness between the second and third mass, positive.

    Raises:
        ValueError: If a parameter is not positive and finite.

    References:
        [EQ-MEAS-LAB-120].

    """

    m1: float = 1.0
    m2: float = 1.0
    m3: float = 1.0
    k1: float = 1.0
    k2: float = 1.0
    k3: float = 1.0

    @_equation("EQ-MEAS-LAB-120")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a parameter is invalid.

        References:
            [EQ-MEAS-LAB-120]. No mathematical equation is evaluated.

        """
        for name in _PARAMETERS:
            if require_finite_real(getattr(self, name), name=name) <= 0.0:
                raise ValueError(f"{name} must be positive")

    @_equation("EQ-MEAS-LAB-120")
    def mass_matrix(self) -> Matrix:
        """Return the diagonal mass matrix.

        Returns:
            ``diag(m1, m2, m3)``.

        References:
            [EQ-MEAS-LAB-120].

        """
        masses = (self.m1, self.m2, self.m3)
        return tuple(
            tuple(masses[i] if i == j else 0.0 for j in range(3)) for i in range(3)
        )

    @_equation("EQ-MEAS-LAB-120")
    def stiffness_matrix(self) -> Matrix:
        """Return the stiffness matrix of the chain.

        Returns:
            ``[[k1 + k2, -k2, 0], [-k2, k2 + k3, -k3], [0, -k3, k3]]``.

        References:
            [EQ-MEAS-LAB-120].

        """
        k1, k2, k3 = self.k1, self.k2, self.k3
        return (
            (k1 + k2, -k2, 0.0),
            (-k2, k2 + k3, -k3),
            (0.0, -k3, k3),
        )

    @_equation("EQ-INV-MODAL-001")
    @_equation("EQ-MEAS-LAB-120")
    def modes(self) -> ThreeDofModes:
        """Return eigenvalues, frequencies and mass-normalised shapes.

        The generalised symmetric problem ``K phi = lambda M phi`` is solved
        by the Cholesky reduction and the Jacobi iteration of
        ``inverse.modal_updating.generalized_eigen``; the sign of a shape is
        fixed so that its largest component is positive.

        Returns:
            The modes.

        References:
            [EQ-MEAS-LAB-120], [EQ-INV-MODAL-001].

        """
        values, vectors = generalized_eigen(self.stiffness_matrix(), self.mass_matrix())
        columns = transpose(vectors)
        lams = (values[0], values[1], values[2])
        shapes = (
            (columns[0][0], columns[0][1], columns[0][2]),
            (columns[1][0], columns[1][1], columns[1][2]),
            (columns[2][0], columns[2][1], columns[2][2]),
        )
        omega = (math.sqrt(lams[0]), math.sqrt(lams[1]), math.sqrt(lams[2]))
        return ThreeDofModes(lams, omega, shapes)

    @_equation("EQ-INV-MODAL-002")
    @_equation("EQ-MEAS-LAB-121")
    def eigenvalue_gradient(self) -> tuple[Vector, Vector, Vector]:
        """Return ``d lambda_j`` over ``(k1, k2, k3, m1, m2, m3)``.

        For a mass-normalised shape ``d lambda = phi^T (dK - lambda dM) phi``,
        so ``d lambda / d k_i = (phi_i - phi_(i-1))^2`` with ``phi_0 = 0`` and
        ``d lambda / d m_i = -lambda phi_i^2``.

        Returns:
            One six-tuple per mode, in the order ``k1, k2, k3, m1, m2, m3``.

        References:
            [EQ-MEAS-LAB-121], [EQ-INV-MODAL-002].

        """
        modes = self.modes()
        rows: list[Vector] = []
        for lam, phi in zip(modes.eigenvalues, modes.shapes, strict=True):
            stiff = (phi[0] ** 2, (phi[1] - phi[0]) ** 2, (phi[2] - phi[1]) ** 2)
            mass = (-lam * phi[0] ** 2, -lam * phi[1] ** 2, -lam * phi[2] ** 2)
            rows.append((*stiff, *mass))
        return rows[0], rows[1], rows[2]

    @_equation("EQ-MEAS-LAB-121")
    def omega_jacobian(self) -> tuple[Vector, Vector, Vector]:
        """Return ``d omega_j`` over ``(k1, k2, k3, m1, m2, m3)``.

        Returns:
            ``d lambda_j / (2 omega_j)`` for each mode.

        References:
            [EQ-MEAS-LAB-121].

        """
        modes = self.modes()
        grad = self.eigenvalue_gradient()
        rows = tuple(
            tuple(g / (2.0 * w) for g in row)
            for row, w in zip(grad, modes.omega, strict=True)
        )
        return rows[0], rows[1], rows[2]

    @_equation("EQ-MEAS-LAB-121")
    @_source(
        "REF-JCGM-100-2008",
        where="Annex H.2.3, Eq. (H.9)",
        review="equation_read",
        relation="background",
    )
    def omega_covariance(self, parameter_covariance: Matrix) -> Matrix:
        """Return the first-order covariance of the three frequencies.

        Args:
            parameter_covariance: Symmetric ``6 x 6`` covariance of
                ``(k1, k2, k3, m1, m2, m3)`` in absolute units.

        Returns:
            ``J C J^T`` with ``J`` the Jacobian of ``omega``.

        Raises:
            ValueError: If the covariance is not a symmetric ``6 x 6`` matrix
                with a nonnegative diagonal.

        References:
            [EQ-MEAS-LAB-121], [REF-JCGM-100-2008].

        """
        cov = _as_square(parameter_covariance, 6, "parameter_covariance")
        if any(cov[i][i] < 0.0 for i in range(6)):
            raise ValueError("parameter_covariance needs a nonnegative diagonal")
        jac = self.omega_jacobian()
        return matmul(matmul(jac, cov), transpose(jac))

    @_equation("EQ-MEAS-LAB-121")
    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.1.2, Eq. (10)",
        review="equation_read",
        relation="background",
    )
    def omega_uncertainty(
        self,
        rel_u_k: float | Sequence[float],
        rel_u_m: float | Sequence[float] = 0.0,
    ) -> tuple[float, float, float]:
        """Return first-order ``u(omega)`` for independent relative errors.

        Args:
            rel_u_k: Relative standard uncertainty of the stiffnesses, one
                number or three.
            rel_u_m: Relative standard uncertainty of the masses, one number
                or three.

        Returns:
            ``u(omega)`` of the three modes (rad/s).

        References:
            [EQ-MEAS-LAB-121], [REF-JCGM-100-2008].

        """
        rk = _three(rel_u_k, "rel_u_k")
        rm = _three(rel_u_m, "rel_u_m")
        values = (self.k1, self.k2, self.k3, self.m1, self.m2, self.m3)
        sds = tuple(r * v for r, v in zip((*rk, *rm), values, strict=True))
        cov = tuple(
            tuple(sds[i] ** 2 if i == j else 0.0 for j in range(6)) for i in range(6)
        )
        diag = self.omega_covariance(cov)
        return (math.sqrt(diag[0][0]), math.sqrt(diag[1][1]), math.sqrt(diag[2][2]))

    @_equation("EQ-MEAS-LAB-002")
    @_equation("EQ-MEAS-LAB-122")
    @_scientific_method(
        "uncertis.three_dof_chain.two_mass_limit",
        operation="measurement.structure.rigid_limit_chain",
    )
    def two_mass_limit(self) -> TwoDofChain:
        """Return the two-mass chain that ``k3 -> infinity`` approaches.

        With the third spring rigid the third mass moves with the second, so
        the first two modes tend to those of ``wall -k1- m1 -k2- (m2 + m3)``,
        with an error of order ``1 / k3``; the third frequency tends to
        infinity as ``sqrt(k3 / m3)``. If instead ``m3 -> 0`` at a fixed
        ``k3`` the third mass carries no force and the first two modes tend
        to those of ``TwoDofChain(m1, m2, k1, k2)`` with an error of order
        ``m3``; this method returns the first of the two limits.

        Returns:
            ``TwoDofChain(m1, m2 + m3, k1, k2)``.

        References:
            [EQ-MEAS-LAB-122], [EQ-MEAS-LAB-002].

        """
        return TwoDofChain(self.m1, self.m2 + self.m3, self.k1, self.k2)

    @_equation("EQ-MEAS-LAB-123")
    def rayleigh_damping_ratios(
        self, alpha: float, beta: float
    ) -> tuple[float, float, float]:
        """Return the modal damping ratios of ``C = alpha M + beta K``.

        Args:
            alpha: Mass-proportional coefficient (1/s), nonnegative.
            beta: Stiffness-proportional coefficient (s), nonnegative.

        Returns:
            ``zeta_j`` of the three modes.

        References:
            [EQ-MEAS-LAB-123].

        """
        omega = self.modes().omega
        return rayleigh_damping_ratios(omega, alpha, beta)


@_equation("EQ-MEAS-LAB-121")
def _three(value: float | Sequence[float], name: str) -> tuple[float, float, float]:
    """Return one number repeated or a sequence of three finite numbers.

    Raises:
        ValueError: If the sequence length is not three or a value is
            negative.

    References:
        [EQ-MEAS-LAB-121]. No mathematical equation is evaluated.

    """
    if isinstance(value, Sequence):
        if len(value) != 3:
            raise ValueError(f"{name} needs one number or three")
        out = tuple(require_finite_real(v, name=name) for v in value)
    else:
        number = require_finite_real(value, name=name)
        out = (number, number, number)
    if any(v < 0.0 for v in out):
        raise ValueError(f"{name} must be nonnegative")
    return out[0], out[1], out[2]


@_equation("EQ-MEAS-LAB-121")
def _as_square(matrix: Matrix, size: int, name: str) -> Matrix:
    """Return ``matrix`` as a symmetric ``size x size`` tuple of tuples.

    Raises:
        ValueError: If the shape is wrong, a value is not finite or the
            matrix is not symmetric.

    References:
        [EQ-MEAS-LAB-121]. No mathematical equation is evaluated.

    """
    rows = tuple(tuple(float(v) for v in row) for row in matrix)
    if len(rows) != size or any(len(r) != size for r in rows):
        raise ValueError(f"{name} must be {size} x {size}")
    scale = max((abs(v) for r in rows for v in r), default=0.0) or 1.0
    for i in range(size):
        for j in range(size):
            if not math.isfinite(rows[i][j]):
                raise ValueError(f"{name} must be finite")
            if abs(rows[i][j] - rows[j][i]) > 1e-10 * scale:
                raise ValueError(f"{name} must be symmetric")
    return rows


# ------------------------------------------------------ Rayleigh damping


@_equation("EQ-MEAS-LAB-123")
@_scientific_method(
    "uncertis.structural_chain.rayleigh_damping_ratios",
    operation="measurement.structural.rayleigh_modal_damping",
)
def rayleigh_damping_ratios(
    omega: Sequence[float], alpha: float, beta: float
) -> tuple[float, float, float]:
    """Return the modal ratios of proportional damping ``C = alpha M + beta K``.

    With mass-normalised shapes ``phi^T C phi = alpha + beta omega^2``, which
    is diagonal, so every mode is damped on its own with
    ``zeta = alpha / (2 omega) + beta omega / 2``.

    Args:
        omega: Three natural frequencies (rad/s), positive.
        alpha: Mass-proportional coefficient (1/s), nonnegative.
        beta: Stiffness-proportional coefficient (s), nonnegative.

    Returns:
        The three damping ratios.

    Raises:
        ValueError: If a frequency is not positive, a coefficient is
            negative or the number of frequencies is not three.

    References:
        [EQ-MEAS-LAB-123].

    """
    w = _omega3(omega)
    a = require_finite_real(alpha, name="alpha")
    b = require_finite_real(beta, name="beta")
    if a < 0.0 or b < 0.0:
        raise ValueError("alpha and beta must be nonnegative")
    return (
        a / (2.0 * w[0]) + b * w[0] / 2.0,
        a / (2.0 * w[1]) + b * w[1] / 2.0,
        a / (2.0 * w[2]) + b * w[2] / 2.0,
    )


@_equation("EQ-MEAS-LAB-123")
@_scientific_method(
    "uncertis.rayleigh_coefficients",
    operation="measurement.structural.rayleigh_damping_fit",
)
def rayleigh_coefficients(
    omega_a: float, zeta_a: float, omega_b: float, zeta_b: float
) -> tuple[float, float]:
    """Return ``(alpha, beta)`` that give two prescribed damping ratios.

    Solving ``zeta = alpha / (2 omega) + beta omega / 2`` at two frequencies
    gives ``alpha = 2 omega_a omega_b (zeta_a omega_b - zeta_b omega_a) /
    (omega_b^2 - omega_a^2)`` and ``beta = 2 (zeta_b omega_b - zeta_a
    omega_a) / (omega_b^2 - omega_a^2)``.

    Args:
        omega_a: First frequency (rad/s), positive.
        zeta_a: Damping ratio at ``omega_a``, nonnegative.
        omega_b: Second frequency (rad/s), positive and different.
        zeta_b: Damping ratio at ``omega_b``, nonnegative.

    Returns:
        ``(alpha, beta)``. A coefficient can be negative for ratios that
        differ strongly from the Rayleigh shape; the caller decides whether
        that is acceptable.

    Raises:
        ValueError: If the frequencies are not positive and distinct.

    References:
        [EQ-MEAS-LAB-123].

    """
    wa = require_finite_real(omega_a, name="omega_a")
    wb = require_finite_real(omega_b, name="omega_b")
    za = require_finite_real(zeta_a, name="zeta_a")
    zb = require_finite_real(zeta_b, name="zeta_b")
    if wa <= 0.0 or wb <= 0.0 or wa == wb:
        raise ValueError("frequencies must be positive and distinct")
    gap = wb * wb - wa * wa
    alpha = 2.0 * wa * wb * (za * wb - zb * wa) / gap
    beta = 2.0 * (zb * wb - za * wa) / gap
    return alpha, beta


@_equation("EQ-MEAS-LAB-123")
def _omega3(omega: Sequence[float]) -> tuple[float, float, float]:
    """Return three positive frequencies.

    Raises:
        ValueError: If there are not three positive frequencies.

    References:
        [EQ-MEAS-LAB-123]. No mathematical equation is evaluated.

    """
    values = tuple(require_finite_real(v, name="omega") for v in omega)
    if len(values) != 3 or any(v <= 0.0 for v in values):
        raise ValueError("omega needs three positive frequencies")
    return values[0], values[1], values[2]


# ---------------------------------------- calibration with a discrepancy


@dataclass(frozen=True)
class ChainModalCalibration:
    """Posterior of a modal calibration with an additive discrepancy.

    Attributes:
        names: Parameter names: ``theta1, theta2, theta3`` (stiffness
            scalings of ``k1, k2, k3``) and, if fitted, ``alpha, beta``.
        parameters: Posterior mode (the mean of the linearised Gaussian).
        covariance: Posterior covariance of the parameters.
        sd: Posterior standard deviations.
        fitted: Model values at the mode: three frequencies (rad/s) then three
            damping ratios.
        residuals: Data minus ``fitted``.
        discrepancy_mean: Posterior mean of the six discrepancies.
        discrepancy_sd: Posterior standard deviation of the six
            discrepancies.
        objective: Value of the negative log posterior (up to a constant)
            at the mode, ``(r^T S^-1 r + prior term) / 2``.
        chi_square: ``r^T S^-1 r`` with ``S`` the reading plus discrepancy
            variance.
        iterations: Gauss-Newton iterations used.
        converged: Whether the step fell below the tolerance.

    References:
        [EQ-MEAS-LAB-124], [EQ-MEAS-LAB-125].

    """

    names: tuple[str, ...]
    parameters: Vector
    covariance: Matrix
    sd: Vector
    fitted: Vector
    residuals: Vector
    discrepancy_mean: Vector
    discrepancy_sd: Vector
    objective: float
    chi_square: float
    iterations: int
    converged: bool


@_equation("EQ-MEAS-LAB-121")
@_equation("EQ-MEAS-LAB-123")
@_equation("EQ-MEAS-LAB-124")
def _model(
    masses: tuple[float, float, float],
    nominal: tuple[float, float, float],
    params: Vector,
    fit_rayleigh: bool,
    rayleigh: tuple[float, float],
) -> tuple[Vector, Matrix]:
    """Return the model data vector and its analytic Jacobian.

    The data are the three frequencies (rad/s) then the three damping ratios;
    the parameters are the three stiffness scalings and, if ``fit_rayleigh``,
    ``alpha`` and ``beta``.

    Raises:
        ValueError: If a scaling is not positive.

    References:
        [EQ-MEAS-LAB-124], [EQ-MEAS-LAB-123], [EQ-MEAS-LAB-121].

    """
    theta = params[:3]
    if any(t <= 0.0 for t in theta):
        raise ValueError("stiffness scalings must be positive")
    alpha, beta = (params[3], params[4]) if fit_rayleigh else rayleigh
    chain = ThreeDofChain(
        masses[0],
        masses[1],
        masses[2],
        nominal[0] * theta[0],
        nominal[1] * theta[1],
        nominal[2] * theta[2],
    )
    modes = chain.modes()
    grad = chain.eigenvalue_gradient()
    omega = modes.omega
    zeta = tuple(alpha / (2.0 * w) + beta * w / 2.0 for w in omega)
    count = len(params)
    jac = [[0.0] * count for _ in range(6)]
    for j in range(3):
        slope = beta / 2.0 - alpha / (2.0 * omega[j] ** 2)
        for i in range(3):
            d_omega = nominal[i] * grad[j][i] / (2.0 * omega[j])
            jac[j][i] = d_omega
            jac[3 + j][i] = slope * d_omega
        if fit_rayleigh:
            jac[3 + j][3] = 1.0 / (2.0 * omega[j])
            jac[3 + j][4] = omega[j] / 2.0
    data = (*omega, *zeta)
    return data, tuple(tuple(row) for row in jac)


@_equation("EQ-MEAS-LAB-124")
def _positive_vector(
    value: float | Sequence[float], size: int, name: str, *, strict: bool
) -> Vector:
    """Return ``size`` finite values, positive if ``strict`` else nonnegative.

    Raises:
        ValueError: If the length or a value is wrong.

    References:
        [EQ-MEAS-LAB-124]. No mathematical equation is evaluated.

    """
    if isinstance(value, Sequence):
        out = tuple(require_finite_real(v, name=name) for v in value)
        if len(out) != size:
            raise ValueError(f"{name} needs {size} values or one")
    else:
        out = (require_finite_real(value, name=name),) * size
    for v in out:
        if v < 0.0 or (strict and v == 0.0):
            word = "positive" if strict else "nonnegative"
            raise ValueError(f"{name} must be {word}")
    return out


@_equation("EQ-MEAS-LAB-124")
@_equation("EQ-MEAS-LAB-125")
@_source(
    "REF-JCGM-100-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "No matching modal calibration of the three-mass chain was located in "
        "the guide."
    ),
)
@_scientific_method(
    "uncertis.calibrate_chain_modal",
    operation="measurement.structure.modal_calibration",
)
def calibrate_chain_modal(
    masses: Sequence[float],
    nominal_stiffness: Sequence[float],
    omega_measured: Sequence[float],
    zeta_measured: Sequence[float],
    *,
    omega_sd: float | Sequence[float],
    zeta_sd: float | Sequence[float],
    rayleigh: tuple[float, float] = (0.0, 0.0),
    fit_rayleigh: bool = False,
    omega_discrepancy_sd: float | Sequence[float] = 0.0,
    zeta_discrepancy_sd: float | Sequence[float] = 0.0,
    prior_sd: float | Sequence[float] | None = None,
) -> ChainModalCalibration:
    """Calibrate the stiffnesses of a three-mass chain with a discrepancy.

    The data are ``y = (omega_1..3, zeta_1..3)`` and the model is
    ``y = h(p) + delta + e`` with ``p`` the stiffness scalings ``theta_i``
    (``k_i = k_i^nom theta_i``) and, if ``fit_rayleigh``, ``alpha`` and
    ``beta`` too, ``e ~ N(0, R)`` the reading error and ``delta ~ N(0, D)``
    a discrepancy with one stated scale per datum. Marginalising ``delta``
    gives readings with variance ``S = R + D``; the posterior is the
    Gauss-Newton solution of ``min (y - h)^T S^-1 (y - h) + (p - p0)^T
    P0^-1 (p - p0)`` and its covariance is the inverse of ``P0^-1 + J^T S^-1
    J``. With all scales zero this is the fit without a discrepancy, and the
    result tends to it continuously as the scales go to zero.

    Args:
        masses: The three masses (kg), known.
        nominal_stiffness: The three nominal stiffnesses (N/m).
        omega_measured: Three measured frequencies (rad/s), ascending.
        zeta_measured: Three measured damping ratios.
        omega_sd: Standard deviation of the reading error of each frequency
            (rad/s), one number or three, positive.
        zeta_sd: Standard deviation of the reading error of each damping
            ratio, one number or three, positive.
        rayleigh: ``(alpha, beta)``: fixed values, or the starting values if
            ``fit_rayleigh``.
        fit_rayleigh: Estimate ``alpha`` and ``beta`` as well (a flat prior).
        omega_discrepancy_sd: Scale of the discrepancy of each frequency
            (rad/s), one number or three, nonnegative.
        zeta_discrepancy_sd: Scale of the discrepancy of each damping ratio,
            one number or three, nonnegative.
        prior_sd: Standard deviation of a Gaussian prior ``theta_i ~ N(1,
            prior_sd^2)``, one number or three; ``None`` is a flat prior.

    Returns:
        The posterior.

    Raises:
        ValueError: If an input is out of range, the information matrix is
            singular (the parameters are not identified), or the iteration
            leaves the domain of positive stiffnesses.

    References:
        [EQ-MEAS-LAB-124], [EQ-MEAS-LAB-125], [REF-JCGM-100-2008].

    """
    mass = _positive_vector(masses, 3, "masses", strict=True)
    nominal = _positive_vector(nominal_stiffness, 3, "nominal_stiffness", strict=True)
    omega_y = _positive_vector(omega_measured, 3, "omega_measured", strict=True)
    zeta_y = _positive_vector(zeta_measured, 3, "zeta_measured", strict=False)
    sd_r = (
        *_positive_vector(omega_sd, 3, "omega_sd", strict=True),
        *_positive_vector(zeta_sd, 3, "zeta_sd", strict=True),
    )
    sd_d = (
        *_positive_vector(
            omega_discrepancy_sd, 3, "omega_discrepancy_sd", strict=False
        ),
        *_positive_vector(zeta_discrepancy_sd, 3, "zeta_discrepancy_sd", strict=False),
    )
    if len(rayleigh) != 2 or min(rayleigh) < 0.0:
        raise ValueError("rayleigh needs two nonnegative coefficients")
    ray = (
        require_finite_real(rayleigh[0], name="alpha"),
        require_finite_real(rayleigh[1], name="beta"),
    )
    count = 5 if fit_rayleigh else 3
    prior_inv = [0.0] * count
    if prior_sd is not None:
        for i, s in enumerate(_positive_vector(prior_sd, 3, "prior_sd", strict=True)):
            prior_inv[i] = 1.0 / (s * s)
    y = (*omega_y, *zeta_y)
    var_r = tuple(s * s for s in sd_r)
    var_d = tuple(s * s for s in sd_d)
    weight = tuple(1.0 / (r + d) for r, d in zip(var_r, var_d, strict=True))
    start = [1.0, 1.0, 1.0] + ([ray[0], ray[1]] if fit_rayleigh else [])
    centre = [1.0, 1.0, 1.0] + [0.0, 0.0][: count - 3]
    mass3 = (mass[0], mass[1], mass[2])
    nom3 = (nominal[0], nominal[1], nominal[2])

    def objective(p: Vector) -> float:
        """Return half of the weighted residual plus prior quadratic form.

        References:
            [EQ-MEAS-LAB-124].

        """
        data, _ = _model(mass3, nom3, p, fit_rayleigh, ray)
        total = sum(w * (a - b) ** 2 for w, a, b in zip(weight, y, data, strict=True))
        total += sum(
            q * (a - b) ** 2 for q, a, b in zip(prior_inv, p, centre, strict=True)
        )
        return 0.5 * total

    def information(jac: Matrix) -> Matrix:
        """Return ``P0^-1 + J^T S^-1 J``.

        References:
            [EQ-MEAS-LAB-124].

        """
        rows = []
        for a in range(count):
            row = []
            for b in range(count):
                v = sum(jac[r][a] * weight[r] * jac[r][b] for r in range(6))
                row.append(v + (prior_inv[a] if a == b else 0.0))
            rows.append(tuple(row))
        return tuple(rows)

    point: Vector = tuple(start)
    value = objective(point)
    converged = False
    iterations = 0
    damping = 1e-3
    for iterations in range(1, _MAX_ITERATIONS + 1):  # noqa: B007
        data, jac = _model(mass3, nom3, point, fit_rayleigh, ray)
        resid = tuple(a - b for a, b in zip(y, data, strict=True))
        grad = tuple(
            sum(jac[r][a] * weight[r] * resid[r] for r in range(6))
            - prior_inv[a] * (point[a] - centre[a])
            for a in range(count)
        )
        info = information(jac)
        accepted = False
        while damping < _MAX_DAMPING:
            shifted = tuple(
                tuple(
                    info[a][b] + (damping * (info[a][a] or 1.0) if a == b else 0.0)
                    for b in range(count)
                )
                for a in range(count)
            )
            try:
                step = matvec(inverse_spd(shifted), grad)
                trial = tuple(p + s for p, s in zip(point, step, strict=True))
                trial_value = objective(trial)
            except ValueError:
                trial_value = math.inf
            if trial_value <= value + 1e-14 * abs(value):
                accepted = True
                break
            damping *= 4.0
        if not accepted:
            converged = False
            break
        moved = max(
            abs(t - p) / max(abs(p), 1e-12) for t, p in zip(trial, point, strict=True)
        )
        point, value = trial, trial_value
        damping = max(damping / 4.0, _MIN_DAMPING)
        if moved < _STEP_TOLERANCE:
            converged = True
            break
    data, jac = _model(mass3, nom3, point, fit_rayleigh, ray)
    resid = tuple(a - b for a, b in zip(y, data, strict=True))
    try:
        cov = inverse_spd(information(jac))
    except ValueError as exc:
        raise ValueError("the parameters are not identified by the data") from exc
    chi = sum(w * r * r for w, r in zip(weight, resid, strict=True))
    d_mean, d_sd = _discrepancy_posterior(var_d, weight, resid, jac, cov)
    names = ("theta1", "theta2", "theta3") + (("alpha", "beta") if fit_rayleigh else ())
    return ChainModalCalibration(
        names=names,
        parameters=point,
        covariance=cov,
        sd=tuple(math.sqrt(cov[i][i]) for i in range(count)),
        fitted=data,
        residuals=resid,
        discrepancy_mean=d_mean,
        discrepancy_sd=d_sd,
        objective=value,
        chi_square=chi,
        iterations=iterations,
        converged=converged,
    )


@_equation("EQ-MEAS-LAB-125")
def _discrepancy_posterior(
    var_d: Vector, weight: Vector, resid: Vector, jac: Matrix, cov: Matrix
) -> tuple[Vector, Vector]:
    """Return the posterior mean and standard deviation of the discrepancies.

    With ``G = D S^-1`` (diagonal) the mean is ``G r`` and the covariance is
    ``D - G D + G J P J^T G`` for the posterior covariance ``P`` of the
    parameters.

    References:
        [EQ-MEAS-LAB-125].

    """
    gain = tuple(d * w for d, w in zip(var_d, weight, strict=True))
    mean = tuple(g * r for g, r in zip(gain, resid, strict=True))
    jpj = matmul(matmul(jac, cov), transpose(jac))
    sds = []
    for i in range(6):
        var = var_d[i] - gain[i] * var_d[i] + gain[i] * jpj[i][i] * gain[i]
        sds.append(math.sqrt(max(var, 0.0)))
    return mean, tuple(sds)
