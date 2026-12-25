"""Derivative-based global sensitivity measures (DGSM) of a model QoI.

For a quantity ``f(X)`` with independent inputs, Sobol' and Kucherenko
(2009) define ``nu_i = E[(df/dx_i)^2]`` ([EQ-SENS-DGSM-001]). The Poincare
inequality of the input law ``mu_i``,
``Var(h(X_i)) <= C(mu_i) E[h'(X_i)^2]``, applied to the conditional
variance gives the upper bound on the total Sobol index

``S_Ti <= C(mu_i) nu_i / D``,  ``D = Var f(X)``     ([EQ-SENS-DGSM-002])

with the optimal Poincare constants ``C = (b - a)^2 / pi^2`` for
``Uniform(a, b)`` (so ``nu_i / (pi^2 D)`` on ``[0, 1]``, Sobol' and
Kucherenko 2009) and ``C = sigma^2`` for ``Normal(mu, sigma)`` (Lamboni,
Iooss, Popelin and Gamboa 2013). Other input laws get no bound here
(``None``) rather than a constant that might be wrong. The bound is tight for
``cos(pi x)`` on ``[0, 1]`` and for linear functions of normal inputs; a
small ``C nu_i / D`` certifies that an input is unimportant, while a large
value does not prove importance.

Gradients come from forward-mode automatic differentiation through the
forward model (one model call per sample point returns value and gradient)
when the model accepts :class:`~uncertis.numerics.Dual` inputs, and from
central differences (``2 d + 1`` calls per point) otherwise; the result
records which.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import non_negative_real
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics import AutodiffUnsupportedError, Dual
from uncertis.numerics.autodiff.forward import _differentiation, _seeds
from uncertis.numerics.optimize import central_gradient
from uncertis.stats.distributions import Normal, Uniform
from uncertis.uq.modeling import ProbabilisticModel
from uncertis.uq.propagation import DESIGNS, make_design


@dataclass(frozen=True, slots=True)
class DGSMResult:
    """Derivative-based sensitivity measures of one QoI.

    Args:
        quantity: QoI name.
        input_names: Input names in model order.
        nu: ``E[(df/dx_i)^2]`` estimates (physical units of ``f / x_i``,
            squared).
        mean_absolute_derivative: ``E|df/dx_i|`` estimates.
        output_variance: Sample variance ``D`` of ``f`` on the same points.
        poincare_constants: ``C(mu_i)`` of each input law (``None`` when the
            law has no constant implemented).
        total_index_upper_bounds: ``C(mu_i) nu_i / D`` (``None`` without a
            constant or for dependent inputs).
        nu_standard_errors: Monte Carlo standard errors of ``nu`` (only for
            ``design="mc"``, whose points are i.i.d.; ``None`` otherwise).
        sample_size: Number of sample points.
        evaluations: Model evaluations (one per point with autodiff,
            ``2 d + 1`` per point with finite differences).
        design: Unit-hypercube design used for the points.
        gradient_method: ``"autodiff"`` or ``"finite-difference"``.
        gradient_fallback_reason: Why autodiff was not used (``None`` if it
            was, or if finite differences were requested).

    References:
        [REF-SOBOL-KUCHERENKO-2009], [REF-LAMBONI-ETAL-2013].

    """

    quantity: str
    input_names: tuple[str, ...]
    nu: tuple[float, ...]
    mean_absolute_derivative: tuple[float, ...]
    output_variance: float
    poincare_constants: tuple[float | None, ...]
    total_index_upper_bounds: tuple[float | None, ...]
    nu_standard_errors: tuple[float, ...] | None
    sample_size: int
    evaluations: int
    design: str
    gradient_method: str
    gradient_fallback_reason: str | None = None

    @_equation("EQ-SENS-DGSM-001")
    @_equation("EQ-SENS-DGSM-002")
    def as_mapping(self) -> Mapping[str, tuple[float, float | None]]:
        """Return ``input -> (nu_i, upper bound on S_Ti)``.

        References:
            [EQ-SENS-DGSM-001], [EQ-SENS-DGSM-002].

        """
        return {
            name: (value, bound)
            for name, value, bound in zip(
                self.input_names, self.nu, self.total_index_upper_bounds, strict=True
            )
        }

    @_equation("EQ-SENS-DGSM-002")
    @_source("REF-SOBOL-KUCHERENKO-2009", where=None, relation="background")
    def negligible(self, threshold: float = 0.01) -> tuple[str, ...]:
        """Return inputs whose total-index upper bound is below ``threshold``.

        Inputs without a bound are never reported as negligible.

        Args:
            threshold: Screening threshold on ``S_Ti``.

        Returns:
            Names of inputs certified (up to Monte Carlo error) as negligible.

        Raises:
            ValueError: If a number is missing or infinite.

        Equation:
            [EQ-SENS-DGSM-002].

        References:
            [REF-SOBOL-KUCHERENKO-2009].

        """
        non_negative_real(threshold, "threshold")
        return tuple(
            name
            for name, bound in zip(
                self.input_names, self.total_index_upper_bounds, strict=True
            )
            if bound is not None and bound < threshold
        )


@_equation("EQ-SENS-DGSM-002")
@_source("REF-LAMBONI-ETAL-2013", where=None, relation="background")
@_source("REF-SOBOL-KUCHERENKO-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.poincare_constant", operation="uq.sensitivity.total_index_bound_constant"
)
def poincare_constant(law: object) -> float | None:
    """Return the optimal Poincare constant of a supported input law.

    Args:
        law: Marginal distribution.

    Returns:
        ``(b - a)^2 / pi^2`` for :class:`~uncertis.stats.distributions.Uniform`,
        ``sigma^2`` for :class:`~uncertis.stats.distributions.Normal`, ``None``
        otherwise.

    Equation:
        [EQ-SENS-DGSM-002].

    References:
        [REF-SOBOL-KUCHERENKO-2009], [REF-LAMBONI-ETAL-2013].

    """
    if type(law) is Uniform:
        return (law.upper - law.lower) ** 2 / math.pi**2
    if type(law) is Normal:
        return law.sigma**2
    return None


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand. Earlier locator: Chapter 3.",
)
def _dual_value_and_gradient(
    model: ProbabilisticModel, quantity: str, x: Sequence[float]
) -> tuple[float, tuple[float, ...]]:
    """Return ``f(x)`` and ``grad_x f`` from one dual-number model call.

    Raises:
        AutodiffUnsupportedError: If the model output is not a usable dual.
        TypeError: If the model rejects dual inputs.

    References:
        [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

    """
    size = len(x)
    seeds = _seeds(tuple(x))
    order = seeds[0].order
    values: dict[str, object] = dict(zip(model.inputs.names, seeds, strict=True))
    values.update(model.fixed)
    with _differentiation(order):
        outputs = model.model(values)  # type: ignore[arg-type]
    if not isinstance(outputs, Mapping) or quantity not in outputs:
        raise ValueError(f"model output is missing QoI {quantity!r}")
    output = outputs[quantity]
    if isinstance(output, Dual):
        if output.order != order or len(output.tangent) != size:
            raise AutodiffUnsupportedError("model returned a Dual of unexpected shape")
        value = float(output.value)
        gradient = tuple(float(t) for t in output.tangent)
    elif isinstance(output, int | float) and not isinstance(output, bool):
        value, gradient = float(output), (0.0,) * size
    else:
        raise TypeError("model output must be a number or a Dual")
    model.counter.add()
    if not math.isfinite(value) or not all(math.isfinite(g) for g in gradient):
        raise ValueError("model value or gradient is not finite")
    return value, gradient


@_equation("EQ-AD-DUAL-001")
@_equation("EQ-OPT-FD-001")
@_equation("EQ-SENS-DGSM-001")
@_equation("EQ-SENS-DGSM-002")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4",
    review="locator_checked",
    relation="background",
    note=(
        "Supports model derivative evaluation. Population averaging and the "
        "global sensitivity quantity have separate attribution."
    ),
)
@_source(
    "REF-LAMBONI-ETAL-2013",
    where="arXiv:1202.0943, Section 2.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source("REF-SOBOL-KUCHERENKO-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.dgsm", operation="uq.sensitivity.derivative_based_measures"
)
def dgsm(
    model: ProbabilisticModel,
    quantity: str,
    size: int,
    *,
    design: str = "sobol",
    seed: int | RandomStream | None = None,
    gradient: str = "auto",
    relative_step: float = 1e-6,
) -> DGSMResult:
    """Estimate derivative-based global sensitivity measures of a QoI.

    ``size`` points ``x_k = F^-1(p_k)`` of a unit-hypercube design are
    mapped to the input law; at each point the value and the gradient with
    respect to the *physical* inputs are computed, and
    ``nu_i = mean_k (df/dx_i)(x_k)^2``, ``E|df/dx_i|`` and the sample
    variance ``D`` of ``f`` are formed. For independent inputs with a
    Poincare constant the bound ``S_Ti <= C nu_i / D`` is reported.

    Args:
        model: Probabilistic model (bounds need independent inputs).
        quantity: QoI name.
        size: Number of sample points (at least two).
        design: ``"sobol"``, ``"halton"``, ``"lhs"``, or ``"mc"``.
        seed: Root seed or stream (child ``"dgsm-design"``).
        gradient: ``"auto"`` (autodiff with finite-difference fallback),
            ``"autodiff"``, or ``"finite-difference"``.
        relative_step: Central-difference step relative to ``max(1, |x_i|)``;
            the perturbed points may leave the support of a bounded input, so
            the forward model must be defined there.

    Returns:
        DGSM estimates, upper bounds, and cost accounting.

    Raises:
        ValueError: For invalid settings, a discrete input (no derivative
            exists), or a QoI with zero sample variance.
        KeyError: For an unknown QoI.
        AutodiffUnsupportedError: With ``gradient="autodiff"`` for a model
            that does not accept dual inputs.

    Equation:
        [EQ-SENS-DGSM-001], [EQ-SENS-DGSM-002], [EQ-AD-DUAL-001],
        [EQ-OPT-FD-001].

    References:
        [REF-SOBOL-KUCHERENKO-2009],
        [REF-LAMBONI-ETAL-2013, arXiv:1202.0943, Section 2.2],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    model.quantity(quantity)
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError("size must be an integer of at least two")
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}")
    if gradient not in ("auto", "autodiff", "finite-difference"):
        raise ValueError("gradient must be 'auto', 'autodiff', or 'finite-difference'")
    if not (math.isfinite(relative_step) and relative_step > 0.0):
        raise ValueError("relative_step must be positive")
    if model.inputs.has_discrete:
        # df/dx_i does not exist for an integer-valued input: autodiff and
        # finite differences would differentiate an arbitrary real extension
        # of the model (or a step function, giving nu_i = 0) and report it.
        raise ValueError(
            "DGSM needs continuous inputs; discrete inputs "
            f"{list(model.inputs.discrete_names)} have no derivative. Use "
            "sobol_analysis or given_data_first_order instead."
        )
    dimension = model.dimension
    unit = make_design(
        design, size, dimension, seed=resolve_stream(seed).child("dgsm-design")
    )
    points = model.inputs.sample_design(unit)
    scalar: Callable[[Sequence[float]], float] = model.scalar_function(quantity)
    method = "finite-difference" if gradient == "finite-difference" else "autodiff"
    fallback: str | None = None
    before = model.evaluations
    values: list[float] = []
    squares: list[list[float]] = [[] for _ in range(dimension)]
    absolutes: list[list[float]] = [[] for _ in range(dimension)]
    for point in points:
        if method == "autodiff":
            try:
                value, grad = _dual_value_and_gradient(model, quantity, point)
            except TypeError as error:
                if gradient == "autodiff":
                    if isinstance(error, AutodiffUnsupportedError):
                        raise
                    raise AutodiffUnsupportedError(
                        f"model does not support Dual numbers: {error}"
                    ) from error
                method = "finite-difference"
                fallback = f"{type(error).__name__}: {error}"
        if method == "finite-difference":
            value = scalar(point)
            raw, _ = central_gradient(scalar, point, relative_step=relative_step)
            grad = tuple(raw)
        values.append(value)
        for i, g in enumerate(grad):
            squares[i].append(g * g)
            absolutes[i].append(abs(g))
    count = len(values)
    center = math.fsum(values) / count
    variance = math.fsum((v - center) ** 2 for v in values) / (count - 1)
    if not variance > 0.0:
        raise ValueError("DGSM bounds require a positive output variance")
    nu = tuple(math.fsum(column) / count for column in squares)
    mean_abs = tuple(math.fsum(column) / count for column in absolutes)
    constants = tuple(
        poincare_constant(item.distribution) for item in model.inputs.inputs
    )
    independent = model.inputs.is_independent
    bounds = tuple(
        None if constant is None or not independent else constant * value / variance
        for constant, value in zip(constants, nu, strict=True)
    )
    errors: tuple[float, ...] | None = None
    if design == "mc":
        errors = tuple(
            math.sqrt(math.fsum((s - mean) ** 2 for s in column) / (count - 1) / count)
            for column, mean in zip(squares, nu, strict=True)
        )
    return DGSMResult(
        quantity,
        model.inputs.names,
        nu,
        mean_abs,
        variance,
        constants,
        bounds,
        errors,
        count,
        model.evaluations - before,
        design,
        method,
        fallback,
    )
