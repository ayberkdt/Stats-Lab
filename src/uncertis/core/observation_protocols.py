"""Structural protocols for observation models and covariance representations.

Observation chains, source graphs, covariance factors and the observation
laws of the inverse package were written independently. The protocols below
name the capabilities they already share, so that code at a higher layer (for
example a design criterion) can accept any object that provides them without
importing the concrete class.

Two families are defined.

*Covariance* (what a covariance matrix of observation errors must offer):

- :class:`CovarianceOperator`: ``dimension`` and ``apply(v) = Sigma v``;
- :class:`CovarianceLike`: an operator that also returns ``diagonal()`` and
  ``to_dense()``;
- :class:`SolvableCovariance`: an operator with ``solve(v) = Sigma^-1 v``
  and ``log_det()``; a singular (positive semidefinite) covariance must
  raise ``ValueError`` instead of returning a number;
- :class:`SubsettableCovariance`: an operator with ``subset(indices)``, the
  covariance of the listed components in the listed order.

*Observation models* (what a likelihood-bearing observation chain offers):

- :class:`ObservationLikelihood` (``log_likelihood``),
  :class:`ObservationSimulator` (``simulate``) and their conjunction
  :class:`ObservationModel`;
- :class:`ScoredObservationModel`: adds ``score`` and
  ``fisher_information``;
- :class:`RestrictableObservation` (``restrict``), :class:`ObservationIdentifiers`
  (``observation_ids``) and :class:`CapabilityDeclaring` (``capabilities``).

A ``runtime_checkable`` protocol checks that the attribute names exist, not
their signatures or meaning. The argument lists of ``log_likelihood`` and
``simulate`` differ between existing classes (an inverse law takes
``(y, eta)``, a quantized chain takes ``(codes, q)``), so the protocols fix
the names and the roles, and the concrete class documents the arguments.
:func:`covariance_capabilities` and :func:`observation_capabilities` report
which capabilities an object has, so a caller can refuse explicitly instead
of failing inside a computation.

Experimental (unreleased; ADR-0146).

References:
    [REF-JCGM-100-2008], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol, runtime_checkable

from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source


@runtime_checkable
class CovarianceOperator(Protocol):
    """A symmetric positive semidefinite covariance acting on vectors.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @property
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def dimension(self) -> int:
        """Return the number of components ``n``.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        ...

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def apply(self, vector: Sequence[float]) -> Sequence[float]:
        """Return the product ``Sigma v`` for a vector of length ``n``.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The product as a sequence of length ``n``.

        References:
            [REF-JCGM-100-2008]. The concrete class supplies the equation.

        """
        ...


@runtime_checkable
class CovarianceLike(CovarianceOperator, Protocol):
    """A covariance operator that can also report its diagonal and dense form.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.2.2, NOTE 2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def diagonal(self) -> Sequence[float]:
        """Return the variances ``Sigma_ii``.

        References:
            [REF-JCGM-100-2008, Section 5.2.2, NOTE 2]. The concrete class supplies the
            equation.

        """
        ...

    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.2.2, NOTE 2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def to_dense(self) -> Sequence[Sequence[float]]:
        """Return the full symmetric matrix ``Sigma`` as rows.

        References:
            [REF-JCGM-100-2008, Section 5.2.2, NOTE 2]. The concrete class supplies the
            equation.

        """
        ...


@runtime_checkable
class SolvableCovariance(CovarianceOperator, Protocol):
    """A covariance that supports ``Sigma^-1 v`` and ``log det Sigma``.

    A positive semidefinite but singular covariance must raise
    ``ValueError`` from both methods; it is never regularized silently.

    References:
        [REF-GOLUB-VANLOAN-2013]. No mathematical equation is evaluated.

    """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solve(self, vector: Sequence[float]) -> Sequence[float]:
        """Return ``Sigma^-1 v``.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The solution as a sequence of length ``n``.

        Raises:
            ValueError: If the covariance is singular.

        References:
            [REF-GOLUB-VANLOAN-2013]. The concrete class supplies the
            equation.

        """
        ...

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def log_det(self) -> float:
        """Return ``log det Sigma``.

        Raises:
            ValueError: If the covariance is singular.

        References:
            [REF-GOLUB-VANLOAN-2013]. The concrete class supplies the
            equation.

        """
        ...


@runtime_checkable
class SubsettableCovariance(CovarianceOperator, Protocol):
    """A covariance that can be restricted to a list of components.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def subset(self, indices: Sequence[int]) -> CovarianceOperator:
        """Return the covariance of the components ``indices``, in that order.

        Args:
            indices: Distinct zero-based component indices.

        Returns:
            A covariance operator of dimension ``len(indices)``.

        References:
            [REF-JCGM-100-2008]. The concrete class supplies the equation.

        """
        ...


@runtime_checkable
class ObservationLikelihood(Protocol):
    """An observation chain that evaluates the log-likelihood of data.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def log_likelihood(self, data: Any, prediction: Any, /) -> float:
        """Return the normalized ``log p(data | prediction)``.

        Args:
            data: Observed values or codes.
            prediction: Predicted quantity or noise-free prediction vector.

        Returns:
            The natural logarithm of the density or mass.

        References:
            [REF-JCGM-100-2008]. The concrete class supplies the equation.

        """
        ...


@runtime_checkable
class ObservationSimulator(Protocol):
    """An observation chain that draws simulated data.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def simulate(self, prediction: Any, /, *args: Any, **kwargs: Any) -> Any:
        """Return simulated data for ``prediction``.

        Args:
            prediction: Predicted quantity or noise-free prediction vector.
            *args: Further arguments of the concrete class (count, stream).
            **kwargs: Keyword arguments of the concrete class (seed).

        Returns:
            Simulated observations.

        References:
            [REF-JCGM-100-2008]. The concrete class supplies the equation.

        """
        ...


@runtime_checkable
class ObservationModel(ObservationLikelihood, ObservationSimulator, Protocol):
    """An observation chain with a likelihood and a simulator.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """


@runtime_checkable
class ScoredObservationModel(ObservationModel, Protocol):
    """An observation model with a score and an expected information.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def score(self, data: Any, prediction: Any, /) -> Sequence[float]:
        """Return ``d log p / d prediction``.

        Args:
            data: Observed values.
            prediction: Noise-free prediction vector.

        Returns:
            The score vector.

        References:
            [REF-JCGM-100-2008]. The concrete class supplies the equation.

        """
        ...

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def fisher_information(self, prediction: Any, /) -> Sequence[float]:
        """Return the expected information with respect to the prediction.

        Args:
            prediction: Noise-free prediction vector.

        Returns:
            The information (diagonal for independent observations).

        References:
            [REF-JCGM-100-2008]. The concrete class supplies the equation.

        """
        ...


@runtime_checkable
class RestrictableObservation(Protocol):
    """An observation chain that can be restricted to a list of components.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def restrict(self, indices: Sequence[int]) -> Any:
        """Return the chain for the listed components, in that order.

        Args:
            indices: Distinct zero-based component indices.

        Returns:
            The restricted chain.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        ...


@runtime_checkable
class ObservationIdentifiers(Protocol):
    """An object whose observations carry stable identifiers.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @property
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def observation_ids(self) -> tuple[str, ...]:
        """Return the observation identifiers in their order.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        ...


@runtime_checkable
class CapabilityDeclaring(Protocol):
    """An object that declares what it supports as named flags.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """

    @property
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def capabilities(self) -> dict[str, bool]:
        """Return flags such as ``exact_likelihood`` or ``differentiable``.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        ...


_COVARIANCE_PROTOCOLS: tuple[tuple[str, type], ...] = (
    ("operator", CovarianceOperator),
    ("like", CovarianceLike),
    ("solve", SolvableCovariance),
    ("subset", SubsettableCovariance),
)

_OBSERVATION_PROTOCOLS: tuple[tuple[str, type], ...] = (
    ("likelihood", ObservationLikelihood),
    ("simulate", ObservationSimulator),
    ("model", ObservationModel),
    ("scored", ScoredObservationModel),
    ("restrict", RestrictableObservation),
    ("identifiers", ObservationIdentifiers),
    ("declares", CapabilityDeclaring),
)


@_source(
    "REF-JCGM-100-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The guide specifies covariance in uncertainty propagation, but the "
        "software capability query has no identified passage."
    ),
)
@_scientific_method(
    "uncertis.covariance_capabilities", operation="core.protocols.capability_flags"
)
def covariance_capabilities(value: object) -> dict[str, bool]:
    """Report which covariance capabilities ``value`` has.

    Args:
        value: Any object.

    Returns:
        Flags ``operator``, ``like``, ``solve`` and ``subset`` (structural
        presence of the protocol members), and ``declared_positive_definite``
        (the object's own ``is_positive_definite`` flag when it has one,
        otherwise ``False``). The flags never inspect the numerical values.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    flags = {name: isinstance(value, proto) for name, proto in _COVARIANCE_PROTOCOLS}
    flags["declared_positive_definite"] = bool(
        getattr(value, "is_positive_definite", False)
    )
    return flags


@_source(
    "REF-JCGM-100-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The guide describes measurement models; no matching software "
        "capability query was located."
    ),
)
@_scientific_method(
    "uncertis.observation_capabilities", operation="core.protocols.capability_flags"
)
def observation_capabilities(value: object) -> dict[str, bool]:
    """Report which observation-model capabilities ``value`` has.

    Args:
        value: Any object.

    Returns:
        Flags ``likelihood``, ``simulate``, ``model``, ``scored``,
        ``restrict``, ``identifiers`` and ``declares`` (structural presence),
        plus one flag ``declared_<name>`` for every flag the object declares
        through its own ``capabilities`` property.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    flags = {name: isinstance(value, proto) for name, proto in _OBSERVATION_PROTOCOLS}
    declared: Iterable[tuple[str, bool]] = ()
    if flags["declares"]:
        declared = dict(value.capabilities).items()  # type: ignore[attr-defined]
    for key, flag in declared:
        flags[f"declared_{key}"] = bool(flag)
    return flags


__all__ = [
    "CapabilityDeclaring",
    "CovarianceLike",
    "CovarianceOperator",
    "ObservationIdentifiers",
    "ObservationLikelihood",
    "ObservationModel",
    "ObservationSimulator",
    "RestrictableObservation",
    "ScoredObservationModel",
    "SolvableCovariance",
    "SubsettableCovariance",
    "covariance_capabilities",
    "observation_capabilities",
]
