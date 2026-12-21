"""A product provider with declared derivative capabilities and a dot test.

A derivative route of a model offers some of five operations: the **value**,
the **gradient** (a scalar model), a Jacobian-vector product **JVP**, a
vector-Jacobian product **VJP** and a Hessian-vector product **HVP** (a scalar
model). :class:`ProductProvider` wraps the callbacks that exist, *declares*
what it can do, and refuses the rest with a named reason:

``capabilities``
    The set of operations whose callback was supplied (and that make sense for
    the shape: a gradient and an HVP need a scalar model).
``second_derivative``
    ``"exact"``, ``"approximated"`` or ``"unavailable"``: how the HVP was
    obtained. It must be declared when an HVP callback is given and is
    ``"unavailable"`` otherwise.
``require`` / ``check``
    A missing capability raises :class:`CapabilityError` (or is listed by
    ``check``) with a reason code: ``"not_declared"``,
    ``"needs_scalar_function"`` or ``"second_derivative_unavailable"``.

There is no silent fallback. A provider never computes a missing product by
finite differences on its own; finite differences exist only through
:func:`finite_difference_provider`, whose ``products`` argument must name each
product explicitly, and the resulting provider labels its sources
``"finite_difference"`` and its second derivative ``"approximated"``.
:func:`autodiff_provider` wraps the library's forward and reverse drivers
(:func:`~uncertis.numerics.jacobian_vector_product`,
:func:`~uncertis.numerics.value_and_vjp`,
:func:`~uncertis.numerics.value_and_hvp`).

:func:`dot_test` checks a JVP/VJP pair: ``<w, J v> = <J' w, v>`` for a point,
a direction ``v`` and a cotangent ``w``, scaled by ``||J v|| ||w|| + ||v||
||J' w||`` [EQ-LINALG-OP-001]. The vectors are normalised to unit length
first (the test is bilinear), a zero vector is refused, and a non-finite
quantity is reported as ``"nonfinite"``, never as a pass. A VJP built with a
wrong transpose fails the test for the pairs the test is run on; it can pass by
accident for one pair, and it cannot detect a pair that is consistently wrong.
:func:`symmetry_test` does the same for an HVP: ``<u, H v> = <H u, v>``.

Every product call returns a :class:`ProductEvaluation` with a common status
(:mod:`uncertis.core.solver_status`): ``"converged"`` for a finite
product, ``"nonfinite"`` for a NaN or infinite one, ``"invalid_structure"``
for a wrong output length, ``"nondifferentiable"`` when an AD driver reports a
kink. A NaN callback therefore never yields success. An optional
:class:`~uncertis.numerics.EvaluationContext` caches the products at exact
points.

Assumptions:
    The dot test verifies the *pair*, not the pair against the model: a JVP and
    a VJP that both come from the same wrong Jacobian pass it. Compare a
    product with a Taylor scan of the value as well. One random pair can
    coincide by accident with probability zero in exact arithmetic; use more
    than one pair for a decision.

Common pitfalls:
    - ``second_derivative="exact"`` is a declaration of the caller, not a
      check; an autodiff provider's HVP is exact for the program that was run.
    - Every provider has its own cache kind (its name plus a unique serial), so
      providers that share a context never see each other's entries; two
      providers on one context therefore do not share a value either.
    - ``finite_difference_provider`` costs ``2 n`` evaluations per VJP or
      gradient and ``2`` per JVP; its accuracy is limited by the step.

Experimental (unreleased; ADR-0432).

References:
    [REF-GRIEWANK-WALTHER-2008, Chapters 3 and 5], [REF-PYTHON-DATAMODEL].
    Document 01 of the mathematical-infrastructure specification (product
    provider and capability check).

"""

from __future__ import annotations

import itertools
import math
import numbers
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.solver_status import (
    BREAKDOWN,
    CONVERGED,
    INVALID_STRUCTURE,
    NONDIFFERENTIABLE,
    NONFINITE,
    is_success,
)
from uncertis.numerics.autodiff._kink_policy import NonDifferentiableError
from uncertis.numerics.autodiff.cache import EvaluationContext
from uncertis.numerics.autodiff.products import (
    jacobian_vector_product,
    value_and_hvp,
    value_and_vjp,
)

__all__ = [
    "CAPABILITIES",
    "CapabilityCheck",
    "CapabilityError",
    "ProductEvaluation",
    "ProductPairCheck",
    "ProductProvider",
    "SECOND_APPROXIMATED",
    "SECOND_EXACT",
    "SECOND_UNAVAILABLE",
    "autodiff_provider",
    "dot_test",
    "finite_difference_provider",
    "symmetry_test",
]

VALUE = "value"
GRADIENT = "gradient"
JVP = "jvp"
VJP = "vjp"
HVP = "hvp"
CAPABILITIES: tuple[str, ...] = (VALUE, GRADIENT, JVP, VJP, HVP)
"""The five operations a provider can declare."""

SECOND_EXACT = "exact"
SECOND_APPROXIMATED = "approximated"
SECOND_UNAVAILABLE = "unavailable"
_SECOND_LABELS = (SECOND_EXACT, SECOND_APPROXIMATED, SECOND_UNAVAILABLE)

SOURCE_ANALYTIC = "analytic"
SOURCE_AUTODIFF = "autodiff"
SOURCE_FINITE_DIFFERENCE = "finite_difference"
SOURCE_DECLARED = "declared_by_caller"
_SOURCES = (
    SOURCE_ANALYTIC,
    SOURCE_AUTODIFF,
    SOURCE_FINITE_DIFFERENCE,
    SOURCE_DECLARED,
)
_SERIAL = itertools.count(1)

REASON_NOT_DECLARED = "not_declared"
REASON_NEEDS_SCALAR = "needs_scalar_function"
REASON_SECOND_UNAVAILABLE = "second_derivative_unavailable"


class CapabilityError(ValueError):
    """A provider was asked for a capability it does not declare.

    Attributes:
        capability: The refused capability.
        reason: ``"not_declared"``, ``"needs_scalar_function"`` or
            ``"second_derivative_unavailable"``.

    References:
        [REF-PYTHON-EXCEPTIONS]. No mathematical equation is evaluated.

    """

    @_source(
        "REF-PYTHON-EXCEPTIONS",
        where='Section "Base classes": Exception',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (docs.python.org).",
    )
    def __init__(self, capability: str, reason: str, message: str) -> None:
        """Store the capability, the reason code and the message.

        References:
            [REF-PYTHON-EXCEPTIONS, Section "Base classes": Exception]. No mathematical
            equation is evaluated.

        """
        super().__init__(f"{capability}: {reason}: {message}")
        self.capability = capability
        self.reason = reason


@dataclass(frozen=True, slots=True)
class CapabilityCheck:
    """The outcome of :meth:`ProductProvider.check`.

    Attributes:
        ok: ``True`` when every requested capability is declared.
        missing: ``(capability, reason)`` pairs for the refused ones.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    ok: bool
    missing: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ProductEvaluation:
    """The result of one product call.

    Attributes:
        capability: The operation that was called.
        status: Common status; only ``"converged"`` carries ``values``.
        values: The value or product as a tuple of floats, else ``None``.
        reason: Short text for a status other than ``"converged"``.
        source: How the capability is computed (``"analytic"``,
            ``"autodiff"`` or ``"finite_difference"``).
        from_cache: ``True`` if a context answered without calling.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    capability: str
    status: str
    values: tuple[float, ...] | None
    reason: str
    source: str
    from_cache: bool

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def ok(self) -> bool:
        """Whether the call succeeded (status ``"converged"``).

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return is_success(self.status)


@dataclass(frozen=True, slots=True)
class ProductPairCheck:
    """The outcome of :func:`dot_test` or :func:`symmetry_test`.

    Attributes:
        kind: ``"adjoint"`` (``<w, J v>`` against ``<J' w, v>``) or
            ``"symmetry"`` (``<u, H v>`` against ``<H u, v>``).
        status: ``"converged"`` if the pair agrees within ``tolerance``,
            ``"breakdown"`` if not, or the status of a product that failed.
        left: First inner product (``None`` if a product failed).
        right: Second inner product.
        relative_error: ``|left - right| / scale``.
        scale: ``||J v|| ||w|| + ||v|| ||J' w||`` (or its analogue).
        tolerance: The threshold used.

    References:
        [EQ-LINALG-OP-001]. No mathematical equation is evaluated here.

    """

    kind: str
    status: str
    left: float | None
    right: float | None
    relative_error: float | None
    scale: float | None
    tolerance: float

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def passed(self) -> bool:
        """Whether the pair agrees (status ``"converged"``).

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return is_success(self.status)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _floats(values: object, length: int, name: str) -> tuple[float, ...]:
    """Validate a finite real sequence of a given length (an input).

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    out = []
    for index, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise TypeError(f"{name}[{index}] must be a real number")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite")
        out.append(number)
    if len(out) != length:
        raise ValueError(f"{name} must have length {length}, got {len(out)}")
    return tuple(out)


class _BadShape(Exception):
    """Internal signal: a callback returned the wrong number of entries.

    References:
        [REF-PYTHON-EXCEPTIONS]. No mathematical equation is evaluated.

    """


@_source(
    "REF-PYTHON-DATAMODEL",
    where="Section 3.2.4.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (docs.python.org).",
)
def _real_entries(items: Iterable[object], who: str) -> tuple[float, ...]:
    """Convert the entries of a callback result to floats.

    An entry must be a real number: an ``int``, a ``float``, any type
    registered as :class:`numbers.Real` (numpy floats and integers,
    :class:`fractions.Fraction`) or a :class:`decimal.Decimal`. A truth value,
    a string or any other object is a programming error in the callback and is
    refused instead of being coerced by ``float()``.

    Args:
        items: The entries returned by the callback.
        who: Name of the callback for the message.

    Returns:
        The entries as floats.

    Raises:
        _BadShape: If an entry is not a real number.

    References:
        [REF-PYTHON-DATAMODEL, Section 3.2.4.2]. No mathematical equation is evaluated.

    """
    out = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, numbers.Real | Decimal):
            raise _BadShape(f"{who} returned a non-numeric entry")
        out.append(float(item))
    return tuple(out)


class ProductProvider:
    """Wrap derivative callbacks and declare which products exist.

    Callback signatures (``x`` is a tuple of ``dimension`` floats; an entry
    that is not a real number, such as a string or a truth value, is reported
    as ``"invalid_structure"``):

    * ``value(x)`` returns a float (``outputs == 1``) or a sequence of
      ``outputs`` floats;
    * ``gradient(x)`` returns ``dimension`` floats (scalar model only);
    * ``jvp(x, v)`` returns ``outputs`` floats;
    * ``vjp(x, w)`` returns ``dimension`` floats (``w`` has ``outputs``
      entries);
    * ``hvp(x, v)`` returns ``dimension`` floats (scalar model only).

    Args:
        dimension: Length ``n`` of the input.
        outputs: Number ``m`` of outputs (``1`` for a scalar model).
        value: Optional value callback.
        gradient: Optional gradient callback.
        jvp: Optional JVP callback.
        vjp: Optional VJP callback.
        hvp: Optional HVP callback.
        sources: Optional ``{capability: source}`` with sources from
            ``"analytic"``, ``"autodiff"``, ``"finite_difference"``; a callback
            without an entry is labelled ``"declared_by_caller"`` (the library
            does not guess whether it is analytic). An entry for a capability
            without a callback is refused.
        second_derivative: ``"exact"`` or ``"approximated"`` (required when
            ``hvp`` is given); ``"unavailable"`` (the only allowed label when
            it is not).
        context: Optional :class:`~uncertis.numerics.EvaluationContext` that
            caches every call at its exact point.
        name: Prefix of the cache kinds. Each provider also gets a unique
            serial number, so names need not be distinct.

    Raises:
        ValueError: For an inconsistent declaration (a gradient or HVP on a
            vector model, a missing or contradictory second-derivative label,
            a finite-difference HVP declared ``"exact"``, an unknown source or
            capability, or a source for a capability without a callback).

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapters 3 and 5]. No mathematical
        equation is evaluated here.

    """

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(
        self,
        dimension: int,
        outputs: int = 1,
        *,
        value: Callable[[tuple[float, ...]], object] | None = None,
        gradient: Callable[[tuple[float, ...]], Sequence[float]] | None = None,
        jvp: Callable[[tuple[float, ...], tuple[float, ...]], Sequence[float]]
        | None = None,
        vjp: Callable[[tuple[float, ...], tuple[float, ...]], Sequence[float]]
        | None = None,
        hvp: Callable[[tuple[float, ...], tuple[float, ...]], Sequence[float]]
        | None = None,
        sources: Mapping[str, str] | None = None,
        second_derivative: str | None = None,
        context: EvaluationContext | None = None,
        name: str = "provider",
    ) -> None:
        """Validate the declaration and store the callbacks.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        for label, number in (("dimension", dimension), ("outputs", outputs)):
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                raise ValueError(f"{label} must be a positive integer")
        self._n = dimension
        self._m = outputs
        callbacks = {
            VALUE: value,
            GRADIENT: gradient,
            JVP: jvp,
            VJP: vjp,
            HVP: hvp,
        }
        self._callbacks = {k: v for k, v in callbacks.items() if v is not None}
        for capability in (GRADIENT, HVP):
            if capability in self._callbacks and outputs != 1:
                raise ValueError(
                    f"a {capability} callback needs a scalar model (outputs == 1)"
                )
        given = dict(sources or {})
        unknown = sorted(set(given) - set(CAPABILITIES))
        if unknown:
            raise ValueError(f"unknown capabilities in sources: {unknown}")
        for capability, source in given.items():
            if source not in _SOURCES:
                raise ValueError(f"unknown source {source!r} for {capability}")
            if capability not in self._callbacks:
                raise ValueError(f"a source is given for {capability} but no callback")
        self._sources = {k: given.get(k, SOURCE_DECLARED) for k in self._callbacks}
        if (
            self._sources.get(HVP) == SOURCE_FINITE_DIFFERENCE
            and second_derivative == SECOND_EXACT
        ):
            raise ValueError(
                "an hvp from finite differences cannot be declared "
                "second_derivative='exact'"
            )
        if HVP in self._callbacks:
            if second_derivative not in (SECOND_EXACT, SECOND_APPROXIMATED):
                raise ValueError(
                    "an hvp callback needs second_derivative='exact' or "
                    "'approximated' (declare how the second derivative is obtained)"
                )
        else:
            if second_derivative not in (None, SECOND_UNAVAILABLE):
                raise ValueError(
                    "second_derivative must be 'unavailable' when no hvp callback "
                    "is given"
                )
            second_derivative = SECOND_UNAVAILABLE
        self._second = second_derivative
        if context is not None and not isinstance(context, EvaluationContext):
            raise TypeError("context must be an EvaluationContext")
        self._context = context
        self._name = f"{name}#{next(_SERIAL)}"
        self._calls = {k: 0 for k in CAPABILITIES}

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def dimension(self) -> int:
        """Length of the input.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._n

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def outputs(self) -> int:
        """Number of outputs (``1`` for a scalar model).

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._m

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def capabilities(self) -> frozenset[str]:
        """The declared capabilities.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return frozenset(self._callbacks)

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def second_derivative(self) -> str:
        """``"exact"``, ``"approximated"`` or ``"unavailable"``.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._second

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def sources(self) -> dict[str, str]:
        """The source label of each declared capability.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return dict(self._sources)

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def call_counts(self) -> dict[str, int]:
        """Actual callback invocations per capability (cache hits not counted).

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return dict(self._calls)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _refusal(self, capability: str) -> tuple[str, str] | None:
        """Return ``(reason, message)`` if the capability is refused, else None.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        if capability not in CAPABILITIES:
            return REASON_NOT_DECLARED, f"unknown capability {capability!r}"
        if capability in self._callbacks:
            return None
        if capability in (GRADIENT, HVP) and self._m != 1:
            return (
                REASON_NEEDS_SCALAR,
                f"{capability} is defined for a scalar model; outputs = {self._m}",
            )
        if capability == HVP:
            return (
                REASON_SECOND_UNAVAILABLE,
                "no Hessian-vector callback; the second derivative is unavailable",
            )
        return REASON_NOT_DECLARED, f"the provider declares no {capability} callback"

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def check(self, *required: str) -> CapabilityCheck:
        """List which of the required capabilities are refused, without raising.

        Args:
            *required: Capability names.

        Returns:
            A :class:`CapabilityCheck`.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        missing = []
        for capability in required:
            refusal = self._refusal(capability)
            if refusal is not None:
                missing.append((capability, refusal[0]))
        return CapabilityCheck(not missing, tuple(missing))

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def require(self, *required: str) -> None:
        """Raise unless every required capability is declared.

        Args:
            *required: Capability names.

        Raises:
            CapabilityError: For the first refused capability, with its reason.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        for capability in required:
            refusal = self._refusal(capability)
            if refusal is not None:
                raise CapabilityError(capability, refusal[0], refusal[1])

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _run(
        self,
        capability: str,
        x: Sequence[float],
        direction: Sequence[float] | None,
        out_length: int,
    ) -> ProductEvaluation:
        """Call one callback, validate its output and map failures to statuses.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self.require(capability)
        point = _floats(x, self._n, "x")
        vector: tuple[float, ...] | None = None
        if direction is not None:
            length = self._m if capability == VJP else self._n
            vector = _floats(direction, length, "direction")
        callback = self._callbacks[capability]
        source = self._sources[capability]

        def compute() -> tuple[float, ...]:
            """Invoke the callback once and check the output length.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            self._calls[capability] += 1
            raw = callback(point) if vector is None else callback(point, vector)  # type: ignore[call-arg]
            if isinstance(raw, int | float) and not isinstance(raw, bool):
                raw = (raw,)
            if isinstance(raw, str | bytes) or not isinstance(raw, Sequence):
                raise _BadShape("the callback must return a number or a sequence")
            if len(raw) != out_length:
                raise _BadShape(
                    f"the callback returned {len(raw)} entries, expected {out_length}"
                )
            return _real_entries(raw, "the callback")

        try:
            if self._context is None:
                values = compute()
                from_cache = False
                finite = all(math.isfinite(v) for v in values)
            else:
                record = self._context.evaluate(
                    f"{self._name}:{capability}", point, compute, direction=vector
                )
                values_or_none = record.value
                from_cache = record.from_cache
                finite = record.status == CONVERGED
                values = values_or_none if values_or_none is not None else ()
        except _BadShape as error:
            return ProductEvaluation(
                capability, INVALID_STRUCTURE, None, str(error), source, False
            )
        except NonDifferentiableError as error:
            return ProductEvaluation(
                capability, NONDIFFERENTIABLE, None, str(error), source, False
            )
        if not finite:
            return ProductEvaluation(
                capability,
                NONFINITE,
                None,
                "the callback returned a non-finite entry",
                source,
                from_cache,
            )
        return ProductEvaluation(capability, CONVERGED, values, "", source, from_cache)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def value(self, x: Sequence[float]) -> ProductEvaluation:
        """Evaluate the model value at ``x``.

        Args:
            x: Finite point of length ``dimension``.

        Returns:
            A :class:`ProductEvaluation` with ``outputs`` entries.

        Raises:
            CapabilityError: If no value callback was supplied.
            ValueError: If ``x`` is not a finite vector of the right length.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._run(VALUE, x, None, self._m)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def gradient(self, x: Sequence[float]) -> ProductEvaluation:
        """Evaluate the gradient of a scalar model at ``x``.

        Args:
            x: Finite point of length ``dimension``.

        Returns:
            A :class:`ProductEvaluation` with ``dimension`` entries.

        Raises:
            CapabilityError: If the gradient is not declared.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._run(GRADIENT, x, None, self._n)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def jvp(self, x: Sequence[float], v: Sequence[float]) -> ProductEvaluation:
        """Evaluate ``J(x) v`` (``outputs`` entries).

        Args:
            x: Finite point of length ``dimension``.
            v: Finite direction of length ``dimension``.

        Returns:
            A :class:`ProductEvaluation`.

        Raises:
            CapabilityError: If the JVP is not declared.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._run(JVP, x, v, self._m)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def vjp(self, x: Sequence[float], w: Sequence[float]) -> ProductEvaluation:
        """Evaluate ``J(x)' w`` (``dimension`` entries).

        Args:
            x: Finite point of length ``dimension``.
            w: Finite cotangent of length ``outputs``.

        Returns:
            A :class:`ProductEvaluation`.

        Raises:
            CapabilityError: If the VJP is not declared.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._run(VJP, x, w, self._n)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def hvp(self, x: Sequence[float], v: Sequence[float]) -> ProductEvaluation:
        """Evaluate ``H(x) v`` of a scalar model (``dimension`` entries).

        Args:
            x: Finite point of length ``dimension``.
            v: Finite direction of length ``dimension``.

        Returns:
            A :class:`ProductEvaluation`.

        Raises:
            CapabilityError: If the HVP is not declared (reason
                ``"second_derivative_unavailable"`` or
                ``"needs_scalar_function"``).

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._run(HVP, x, v, self._n)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _random_vector(rng: random.Random, length: int) -> tuple[float, ...]:
    """Draw a vector with entries in ``[-1, 1)`` from a seeded generator.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(length))


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _inner(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the inner product with compensated summation.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    return math.fsum(p * q for p, q in zip(a, b, strict=True))


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _check_tolerance(tolerance: float) -> float:
    """Validate a positive finite tolerance.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, int | float)
        or not math.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be a positive finite number")
    return float(tolerance)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _unit(vector: Sequence[float], name: str) -> tuple[float, ...]:
    """Scale a vector to unit 2-norm without overflow or underflow.

    Raises:
        ValueError: If the vector is zero.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    peak = max((abs(item) for item in vector), default=0.0)
    if peak == 0.0:
        raise ValueError(f"{name} must not be the zero vector")
    scaled = [item / peak for item in vector]
    norm = math.hypot(*scaled)
    return tuple(item / norm for item in scaled)


@_equation("EQ-LINALG-OP-001")
def _pair_check(
    kind: str,
    left_vector: Sequence[float],
    left_product: Sequence[float],
    right_product: Sequence[float],
    right_vector: Sequence[float],
    tol: float,
) -> ProductPairCheck:
    """Compare ``<p, a>`` with ``<b, q>`` for unit vectors ``p`` and ``q``.

    The scale is ``||a|| ||p|| + ||q|| ||b||``. A non-finite inner product or
    scale gives ``"nonfinite"``; a zero scale passes only when both products
    are exactly zero.

    References:
        [EQ-LINALG-OP-001]. No mathematical equation is evaluated here.

    """
    left = _inner(left_vector, left_product)
    right = _inner(right_product, right_vector)
    scale = math.hypot(*left_product) * math.hypot(*left_vector) + math.hypot(
        *right_vector
    ) * math.hypot(*right_product)
    if not (math.isfinite(left) and math.isfinite(right) and math.isfinite(scale)):
        return ProductPairCheck(kind, NONFINITE, None, None, None, None, tol)
    if scale == 0.0:
        zero = all(item == 0.0 for item in (*left_product, *right_product))
        return ProductPairCheck(
            kind, CONVERGED if zero else BREAKDOWN, left, right, 0.0, scale, tol
        )
    error = abs(left - right) / scale
    status = CONVERGED if error <= tol else BREAKDOWN
    return ProductPairCheck(kind, status, left, right, error, scale, tol)


@_equation("EQ-LINALG-OP-001")
@_scientific_method(
    "uncertis.dot_test", operation="numerics.autodiff.product_consistency_check"
)
def dot_test(
    provider: ProductProvider,
    x: Sequence[float],
    direction: Sequence[float] | None = None,
    cotangent: Sequence[float] | None = None,
    *,
    seed: int = 0,
    tolerance: float = 1e-10,
) -> ProductPairCheck:
    """Check that the JVP and the VJP of a provider are adjoint at ``x``.

    Computes ``a = J v`` and ``b = J' w`` and compares ``<w, a>`` with
    ``<b, v>``. The relative error is divided by ``||a|| ||w|| + ||v|| ||b||``,
    the size of the rounding error of the two inner products
    [EQ-LINALG-OP-001]. A missing direction or cotangent is drawn from a
    seeded generator (entries uniform on ``[-1, 1)``). The vectors are
    normalised to unit 2-norm before the products are taken (the test is
    bilinear), so ``left`` and ``right`` of the result are the inner products
    for the unit vectors; a zero vector is refused.

    Args:
        provider: A provider that declares ``"jvp"`` and ``"vjp"``.
        x: Finite point of length ``dimension``.
        direction: Direction ``v`` (length ``dimension``) or ``None``.
        cotangent: Cotangent ``w`` (length ``outputs``) or ``None``.
        seed: Seed of the generator for the missing vectors.
        tolerance: Pass threshold of the relative error.

    Returns:
        A :class:`ProductPairCheck` with ``kind="adjoint"``. When a product
        fails its status (``"nonfinite"``, ...) is returned and the check is
        not passed.

    Raises:
        CapabilityError: If the JVP or the VJP is not declared.
        ValueError: For a bad vector length or tolerance, or a zero vector.

    References:
        [EQ-LINALG-OP-001].

    """
    tol = _check_tolerance(tolerance)
    provider.require(JVP, VJP)
    rng = random.Random(seed)
    v = _unit(
        _random_vector(rng, provider.dimension)
        if direction is None
        else _floats(direction, provider.dimension, "direction"),
        "direction",
    )
    w = _unit(
        _random_vector(rng, provider.outputs)
        if cotangent is None
        else _floats(cotangent, provider.outputs, "cotangent"),
        "cotangent",
    )
    forward = provider.jvp(x, v)
    backward = provider.vjp(x, w)
    for product in (forward, backward):
        if not product.ok or product.values is None:
            return ProductPairCheck(
                "adjoint", product.status, None, None, None, None, tol
            )
    assert forward.values is not None and backward.values is not None
    return _pair_check("adjoint", w, forward.values, backward.values, v, tol)


@_equation("EQ-LINALG-OP-001")
@_scientific_method(
    "uncertis.symmetry_test", operation="numerics.autodiff.product_consistency_check"
)
def symmetry_test(
    provider: ProductProvider,
    x: Sequence[float],
    u: Sequence[float] | None = None,
    v: Sequence[float] | None = None,
    *,
    seed: int = 0,
    tolerance: float = 1e-10,
) -> ProductPairCheck:
    """Check that the HVP of a provider is symmetric at ``x``.

    Compares ``<u, H v>`` with ``<H u, v>``, scaled by ``||H v|| ||u|| +
    ||v|| ||H u||`` (the same rule as :func:`dot_test` with ``J = J' = H``,
    including the normalisation of ``u`` and ``v`` and the refusal of a zero
    vector).

    Args:
        provider: A provider that declares ``"hvp"``.
        x: Finite point of length ``dimension``.
        u: First vector or ``None`` (drawn from the seed).
        v: Second vector or ``None``.
        seed: Seed for the missing vectors.
        tolerance: Pass threshold of the relative error.

    Returns:
        A :class:`ProductPairCheck` with ``kind="symmetry"``.

    Raises:
        CapabilityError: If the HVP is not declared.

    References:
        [EQ-LINALG-OP-001].

    """
    tol = _check_tolerance(tolerance)
    provider.require(HVP)
    rng = random.Random(seed)
    uu = _unit(
        _random_vector(rng, provider.dimension)
        if u is None
        else _floats(u, provider.dimension, "u"),
        "u",
    )
    vv = _unit(
        _random_vector(rng, provider.dimension)
        if v is None
        else _floats(v, provider.dimension, "v"),
        "v",
    )
    hv = provider.hvp(x, vv)
    hu = provider.hvp(x, uu)
    for product in (hv, hu):
        if not product.ok or product.values is None:
            return ProductPairCheck(
                "symmetry", product.status, None, None, None, None, tol
            )
    assert hv.values is not None and hu.values is not None
    return _pair_check("symmetry", uu, hv.values, hu.values, vv, tol)


_DEFAULT_STEP = 6.0554544523933395e-06  # eps ** (1/3), the central-difference step
_FD_PRODUCTS = (GRADIENT, JVP, VJP, HVP)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _as_floats(result: object, length: int) -> list[float]:
    """Normalize a value callback result to ``length`` floats.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(result, int | float) and not isinstance(result, bool):
        out = [float(result)]
    elif isinstance(result, Sequence) and not isinstance(result, str | bytes):
        out = list(_real_entries(result, "the value callback"))
    else:
        raise _BadShape("the value callback must return a number or a sequence")
    if len(out) != length:
        raise _BadShape(
            f"the value callback returned {len(out)} entries, expected {length}"
        )
    return out


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
@_scientific_method(
    "uncertis.finite_difference_provider",
    operation="numerics.autodiff.derivative_provider",
)
def finite_difference_provider(
    value: Callable[[tuple[float, ...]], object],
    dimension: int,
    outputs: int = 1,
    *,
    products: Sequence[str],
    gradient: Callable[[tuple[float, ...]], Sequence[float]] | None = None,
    step: float = _DEFAULT_STEP,
    context: EvaluationContext | None = None,
    name: str = "fd_provider",
) -> ProductProvider:
    """Build a provider whose named products are central finite differences.

    Finite differences are an explicit choice: ``products`` has no default and
    lists exactly the products to approximate (from ``"gradient"``,
    ``"jvp"``, ``"vjp"``, ``"hvp"``). The value callback is always declared
    (source ``"analytic"``); each listed product is declared with the source
    ``"finite_difference"``; ``"hvp"`` is the central difference of an exact
    ``gradient`` callback, which must then be given, and sets the second
    derivative label to ``"approximated"``.

    The JVP is ``(F(x + t v) - F(x - t v)) / (2 t)`` with ``t = step (1 +
    ||x||_inf) / ||v||_inf`` (zero for ``v = 0``); the VJP and the gradient
    assemble ``J e_i`` for the ``n`` unit vectors; the HVP is the same
    difference applied to ``gradient``. The truncation error is
    ``O(t^2)`` and the rounding error ``O(eps / t)``.

    Args:
        value: Value callback returning a number or ``outputs`` numbers.
        dimension: Input length ``n``.
        outputs: Number of outputs ``m``.
        products: The products to approximate (required, no default).
        gradient: Exact gradient callback, required for ``"hvp"``; it is
            declared as a capability (source ``"analytic"``) unless
            ``"gradient"`` is also listed, which replaces it.
        step: Relative step ``> 0``.
        context: Optional cache context.
        name: Provider name.

    Returns:
        A :class:`ProductProvider`.

    Raises:
        ValueError: For an unknown product, an empty list, a bad step, a
            gradient or HVP on a vector model, or ``"hvp"`` without a
            ``gradient`` callback.

    References:
        [REF-PYTHON-DATAMODEL]. Central differences are classical, not read in
        this work.

    """
    chosen = tuple(products)
    if not chosen:
        raise ValueError("products must name at least one product to approximate")
    unknown = sorted(set(chosen) - set(_FD_PRODUCTS))
    if unknown:
        raise ValueError(f"unknown finite-difference products: {unknown}")
    if (
        isinstance(step, bool)
        or not isinstance(step, int | float)
        or not (math.isfinite(step) and step > 0)
    ):
        raise ValueError("step must be a positive finite number")
    if HVP in chosen and gradient is None:
        raise ValueError(
            "'hvp' is approximated from an exact gradient callback; pass gradient="
        )
    if (GRADIENT in chosen or HVP in chosen) and outputs != 1:
        raise ValueError("gradient and hvp need a scalar model (outputs == 1)")
    h = float(step)

    def evaluate(x: tuple[float, ...]) -> list[float]:
        """Evaluate the value callback as a list of floats.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return _as_floats(value(x), outputs)

    def shift(
        x: tuple[float, ...], v: tuple[float, ...], t: float, sign: float
    ) -> tuple[float, ...]:
        """Return ``x + sign t v``.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return tuple(a + sign * t * b for a, b in zip(x, v, strict=True))

    def directional(
        function: Callable[[tuple[float, ...]], list[float]],
        x: tuple[float, ...],
        v: tuple[float, ...],
    ) -> list[float]:
        """Return the central difference of ``function`` along ``v``.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        peak = max((abs(item) for item in v), default=0.0)
        if peak == 0.0:
            return [0.0] * len(function(x))
        t = h * (1.0 + max(abs(item) for item in x)) / peak
        plus = function(shift(x, v, t, 1.0))
        minus = function(shift(x, v, t, -1.0))
        return [(p - q) / (2.0 * t) for p, q in zip(plus, minus, strict=True)]

    def unit(i: int) -> tuple[float, ...]:
        """Return the ``i``-th unit vector.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return tuple(1.0 if j == i else 0.0 for j in range(dimension))

    def jvp(x: tuple[float, ...], v: tuple[float, ...]) -> list[float]:
        """Approximate ``J v`` by a central difference of the value.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return directional(evaluate, x, v)

    def vjp(x: tuple[float, ...], w: tuple[float, ...]) -> list[float]:
        """Approximate ``J' w`` from the ``n`` columns ``J e_i``.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return [
            math.fsum(
                a * b for a, b in zip(w, directional(evaluate, x, unit(i)), strict=True)
            )
            for i in range(dimension)
        ]

    def grad(x: tuple[float, ...]) -> list[float]:
        """Approximate the gradient of a scalar model.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return vjp(x, (1.0,))

    def hvp(x: tuple[float, ...], v: tuple[float, ...]) -> list[float]:
        """Approximate ``H v`` by a central difference of the exact gradient.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        assert gradient is not None
        return directional(lambda p: _as_floats(gradient(p), dimension), x, v)

    sources = {VALUE: SOURCE_ANALYTIC}
    callbacks: dict[str, Callable[..., Sequence[float]] | None] = {
        GRADIENT: None,
        JVP: None,
        VJP: None,
        HVP: None,
    }
    if gradient is not None:
        callbacks[GRADIENT] = gradient
        sources[GRADIENT] = SOURCE_ANALYTIC
    for product, function in ((GRADIENT, grad), (JVP, jvp), (VJP, vjp), (HVP, hvp)):
        if product in chosen:
            callbacks[product] = function
            sources[product] = SOURCE_FINITE_DIFFERENCE
    return ProductProvider(
        dimension,
        outputs,
        value=lambda x: evaluate(x),
        gradient=callbacks[GRADIENT],
        jvp=callbacks[JVP],
        vjp=callbacks[VJP],
        hvp=callbacks[HVP],
        sources=sources,
        second_derivative=SECOND_APPROXIMATED if HVP in chosen else None,
        context=context,
        name=name,
    )


@_equation("EQ-AD-FOR-001")
@_equation("EQ-AD-PROD-001")
@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Sections 3.1-3.2, Table 3.4 and Eq. (3.12)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives tangent and adjoint differentiation primitives. The provider "
        "API, named math functions and fallback selection are implementation "
        "details."
    ),
)
@_scientific_method(
    "uncertis.autodiff_provider", operation="numerics.autodiff.derivative_provider"
)
def autodiff_provider(
    function: Callable[[tuple[float, ...]], object],
    dimension: int,
    outputs: int = 1,
    *,
    context: EvaluationContext | None = None,
    name: str = "ad_provider",
) -> ProductProvider:
    """Wrap a function written with operators and ``admath`` as a provider.

    The value is the function called on floats; the JVP, the VJP and (for a
    scalar function) the gradient and the HVP are the library's exact
    forward-mode and reverse-mode drivers (sources ``"autodiff"``); the second
    derivative is ``"exact"`` for a scalar function (exact for the program
    that is run, up to rounding) and ``"unavailable"`` for a vector function.

    Args:
        function: A scalar function returning one number (``outputs == 1``) or
            a vector function returning a sequence of ``outputs`` numbers.
        dimension: Input length.
        outputs: Number of outputs.
        context: Optional cache context.
        name: Provider name.

    Returns:
        A :class:`ProductProvider`.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapters 3 and 5], [EQ-AD-PROD-001],
        [EQ-AD-REVERSE-001], [EQ-AD-FOR-001].

    """
    scalar = outputs == 1

    def as_vector(p: object) -> Sequence[object]:
        """Return the function's output as a sequence.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return (p,) if scalar else p  # type: ignore[return-value]

    def vector_function(x: tuple[object, ...]) -> Sequence[object]:
        """Call the user function and wrap a scalar output in a tuple.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return as_vector(function(x))  # type: ignore[arg-type]

    def value(x: tuple[float, ...]) -> object:
        """Evaluate the function on floats.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return function(x)

    def jvp(x: tuple[float, ...], v: tuple[float, ...]) -> Sequence[float]:
        """Forward-mode ``J v``.

        References:
            [EQ-AD-PROD-001]. No mathematical equation is evaluated here.

        """
        return jacobian_vector_product(vector_function, x, v).product  # type: ignore[arg-type]

    def vjp(x: tuple[float, ...], w: tuple[float, ...]) -> Sequence[float]:
        """Reverse-mode ``J' w``.

        References:
            [EQ-AD-REVERSE-001]. No mathematical equation is evaluated here.

        """
        return value_and_vjp(vector_function, x, w).product

    def gradient(x: tuple[float, ...]) -> Sequence[float]:
        """Reverse-mode gradient of a scalar function.

        References:
            [EQ-AD-REVERSE-001]. No mathematical equation is evaluated here.

        """
        return value_and_vjp(vector_function, x, (1.0,)).product

    def hvp(x: tuple[float, ...], v: tuple[float, ...]) -> Sequence[float]:
        """Forward-over-reverse ``H v`` of a scalar function.

        References:
            [EQ-AD-FOR-001]. No mathematical equation is evaluated here.

        """
        return value_and_hvp(function, x, v).product  # type: ignore[arg-type]

    sources = {k: SOURCE_AUTODIFF for k in (JVP, VJP)}
    if scalar:
        sources.update({GRADIENT: SOURCE_AUTODIFF, HVP: SOURCE_AUTODIFF})
    return ProductProvider(
        dimension,
        outputs,
        value=value,
        gradient=gradient if scalar else None,
        jvp=jvp,
        vjp=vjp,
        hvp=hvp if scalar else None,
        sources={VALUE: SOURCE_ANALYTIC, **sources},
        second_derivative=SECOND_EXACT if scalar else None,
        context=context,
        name=name,
    )
