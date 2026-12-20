"""Measurand definitions, method-defined quantities and variance shares.

A number is a measurement result only when the quantity it estimates is
defined: what, where, when, under which conditions, on which scale. A
:class:`Measurand` refuses an empty definition with a diagnostic instead of
letting a value stand for an undefined quantity. A nominal property is
examined, not measured (VIM 1.30 and the first note to 2.1), and the record
says so.

Some quantities exist only through a written procedure (hardness, many
test-method results). Their :class:`MeasurementProcedure` names the procedure
and its version, and the definitional component of the uncertainty stays a
separate, named source: repetition on the user's machine does not reduce it.
:func:`variance_shares` reports which component dominates
[EQ-MEAS-MND-001].

References:
    [REF-JCGM-200-2012, entries 1.30, 2.1 and 2.27],
    [REF-JCGM-100-2008, Annex H.6], [REF-JCGM-GUM-6-2020].

"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import ScaleType, require_finite_real

__all__ = [
    "MeasurandUndefinedError",
    "Measurand",
    "MeasurementProcedure",
    "VarianceShares",
    "variance_shares",
]


class MeasurandUndefinedError(ValueError):
    """Raised when a measurand is not defined well enough to be measured.

    References:
        [REF-JCGM-200-2012, entry 2.27]. No mathematical equation is
        evaluated.

    """


@dataclass(frozen=True)
class MeasurementProcedure:
    """A written procedure that defines or realizes a quantity.

    Attributes:
        name: Procedure name, for example a standard's designation.
        version: Edition or version; required, because a different version
            defines a different quantity for a method-defined measurand.
        definitional_source: Identifier of the uncertainty source that
            carries the incompleteness of the definition, if any.

    References:
        [REF-JCGM-GUM-6-2020]. No mathematical equation is evaluated.

    """

    name: str
    version: str
    definitional_source: str | None = None

    @_source("REF-JCGM-GUM-6-2020", where=None, relation="background")
    def __post_init__(self) -> None:
        """Require a name and a version.

        References:
            [REF-JCGM-GUM-6-2020]. No mathematical equation is evaluated.

        """
        if not self.name.strip() or not self.version.strip():
            raise MeasurandUndefinedError("a procedure needs a name and a version")


@dataclass(frozen=True)
class Measurand:
    """The quantity intended to be measured (VIM 2.3), defined operationally.

    Attributes:
        name: Short name.
        definition: Operational definition: quantity, object, region, time
            interval and conditions; required.
        unit: Unit symbol of the result.
        scale_type: Scale of the quantity; required, it decides which
            statistics are meaningful.
        procedure: Procedure; required when ``method_defined`` is true.
        method_defined: Whether the quantity exists only through the
            procedure.
        conditions: Influence quantities and their stated values.
        frame: Spatial frame, orientation or basis, where it applies.
        time_scale: Time scale and epoch of time-dependent results.

    References:
        [REF-JCGM-200-2012, entries 1.30 and 2.1], [REF-JCGM-GUM-6-2020].

    """

    name: str
    definition: str
    unit: str
    scale_type: ScaleType
    procedure: MeasurementProcedure | None = None
    method_defined: bool = False
    conditions: Mapping[str, str] = field(default_factory=dict)
    frame: str | None = None
    time_scale: str | None = None

    @_source(
        "REF-JCGM-200-2012",
        where="Chapter 2, entry 2.3 Note 1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (www.bipm.org). Earlier "
            "locator: entry 2.27."
        ),
    )
    def __post_init__(self) -> None:
        """Refuse an undefined measurand with an informative diagnostic.

        References:
            [REF-JCGM-200-2012, entry 2.27]. No mathematical equation is
            evaluated.

        """
        if not self.name.strip():
            raise MeasurandUndefinedError("a measurand needs a name")
        if not self.definition.strip():
            raise MeasurandUndefinedError(
                f"measurand {self.name!r} has no definition: state the quantity, "
                "the object, the region, the time interval and the conditions"
            )
        object.__setattr__(self, "scale_type", ScaleType(self.scale_type))
        if self.method_defined and self.procedure is None:
            raise MeasurandUndefinedError(
                f"method-defined measurand {self.name!r} needs its procedure "
                "and version"
            )

    @property
    @_source(
        "REF-JCGM-200-2012",
        where="entries 1.30 and 2.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def is_measurement(self) -> bool:
        """Return whether a value of this quantity is a measurement result.

        Returns:
            ``False`` for a nominal property, which is examined, not
            measured.

        References:
            [REF-JCGM-200-2012, entries 1.30 and 2.1]. No mathematical
            equation is evaluated.

        """
        return self.scale_type is not ScaleType.NOMINAL


@dataclass(frozen=True)
class VarianceShares:
    """Variance components and their shares of the combined variance.

    Attributes:
        combined_variance: ``u_c^2 = sum_i u_i^2``.
        combined_uncertainty: ``u_c``.
        shares: ``u_i^2 / u_c^2`` per component.
        dominant: Component with the largest share.
        definitional_share: Share of the definitional source, or ``None``
            when the procedure names none.
        irreducible_by_repetition: Components that repetition on the user's
            instrument does not reduce (the definitional source and any
            named as such).

    References:
        [EQ-MEAS-MND-001]. No mathematical equation is evaluated.

    """

    combined_variance: float
    combined_uncertainty: float
    shares: Mapping[str, float]
    dominant: str
    definitional_share: float | None
    irreducible_by_repetition: tuple[str, ...]


@_equation("EQ-MEAS-MND-001")
@_scientific_method(
    "uncertis.measurand.variance_shares",
    operation="measurement.uncertainty.budget_shares",
)
def variance_shares(
    variances: Mapping[str, float],
    *,
    procedure: MeasurementProcedure | None = None,
    irreducible: tuple[str, ...] = (),
) -> VarianceShares:
    """Return the shares of independent variance components.

    Args:
        variances: ``u_i^2`` of each independent component, with unit
            sensitivities (an additive model).
        procedure: Procedure whose ``definitional_source`` names a component.
        irreducible: Further components that repetition does not reduce.

    Returns:
        The combined variance and the shares.

    Raises:
        ValueError: If a variance is negative, the total is zero, or a named
            component is missing.

    References:
        [EQ-MEAS-MND-001].

    """
    if not variances:
        raise ValueError("at least one variance component is required")
    clean = {k: require_finite_real(v, name=k) for k, v in variances.items()}
    if any(v < 0.0 for v in clean.values()):
        raise ValueError("variances must be non-negative")
    total = math.fsum(clean.values())
    if total <= 0.0:
        raise ValueError("the combined variance is zero")
    shares = {k: v / total for k, v in clean.items()}
    dominant = max(shares, key=shares.__getitem__)
    definitional = procedure.definitional_source if procedure else None
    if definitional is not None and definitional not in clean:
        raise ValueError(f"definitional source {definitional!r} has no variance")
    missing = [k for k in irreducible if k not in clean]
    if missing:
        raise ValueError(f"unknown irreducible components: {missing}")
    fixed = tuple(
        dict.fromkeys(([definitional] if definitional else []) + list(irreducible))
    )
    return VarianceShares(
        total,
        math.sqrt(total),
        shares,
        dominant,
        shares[definitional] if definitional else None,
        fixed,
    )
