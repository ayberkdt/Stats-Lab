"""The covariance of a source graph as a ``CovarianceLike`` object.

:meth:`uncertis.uq.SourceGraph.covariance` returns the dense matrix
``A Sigma_s A^T`` [EQ-MEAS-SRC-001]. This module keeps its structure: a
source scoped to the observation contributes only to the diagonal, and every
source shared by several observations (reference, run, session or campaign
scope) contributes one column of the low-rank factor,

``Sigma = D + F W F^T`` [EQ-MEAS-OBS-001],

so that the product is ``O(n r)``, the solve uses the Woodbury identity when
``D`` is positive [EQ-MEAS-OBS-002], and subsetting by observation
identifier is exact [EQ-MEAS-OBS-004]. The result is positive semidefinite;
it is singular, and ``solve`` raises, when shared sources outnumber the
independent noise (for example a reference with no repeatability source).

Experimental (unreleased; ADR-0146).

References:
    [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020].

"""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.numerics.linalg.covariance_like import LowRankPlusDiagonalCovariance
from uncertis.uq.sources.graph import SourceGraph, SourceScope


class SourceGraphCovariance(LowRankPlusDiagonalCovariance):
    """A low-rank-plus-diagonal covariance with observation identifiers.

    Args:
        observation_ids: Unique identifiers, one per component.
        diagonal: The entries of ``D``.
        factor: The factor ``F`` as rows.
        weights: The positive entries of ``W``; ones by default.

    Raises:
        ValueError: If the identifiers repeat or do not match the shape.

    References:
        [EQ-MEAS-OBS-001], [EQ-MEAS-SRC-001].

    """

    @_equation("EQ-MEAS-OBS-001")
    def __init__(
        self,
        observation_ids: Sequence[str],
        diagonal: Sequence[float],
        factor: Sequence[Sequence[float]],
        weights: Sequence[float] | None = None,
    ) -> None:
        """Store the identifiers and the covariance parts.

        References:
            [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

        """
        super().__init__(diagonal, factor, weights)
        ids = tuple(str(x) for x in observation_ids)
        if len(ids) != self.dimension:
            raise ValueError("observation_ids must match the dimension")
        if len(set(ids)) != len(ids):
            raise ValueError("observation IDs must be unique")
        self._ids = ids

    @property
    @_equation("EQ-MEAS-SRC-001")
    def observation_ids(self) -> tuple[str, ...]:
        """Return the observation identifiers in component order.

        References:
            [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

        """
        return self._ids

    @property
    @_equation("EQ-MEAS-OBS-001")
    def independent_variances(self) -> tuple[float, ...]:
        """Return the diagonal ``D`` of the observation-scope sources.

        A zero entry means that the observation has no independent error,
        so that ``Sigma`` may be singular and ``solve`` would leave the
        Woodbury route for the dense matrix; callers that must stay
        structured read this before solving.

        Returns:
            The entries of ``D`` in component order.

        References:
            [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

        """
        return self._d

    @_equation("EQ-MEAS-OBS-004")
    def subset(self, indices: Sequence[int]) -> SourceGraphCovariance:
        """Return the covariance of the listed components, ids included.

        Args:
            indices: Distinct zero-based indices.

        Returns:
            The restricted covariance; a shared source stays shared.

        References:
            [EQ-MEAS-OBS-004].

        """
        part = super().subset(indices)
        chosen = tuple(self._ids[i] for i in indices)
        return SourceGraphCovariance(chosen, part._d, part._f, part._w)

    @_equation("EQ-MEAS-OBS-004")
    def subset_by_ids(self, observation_ids: Sequence[str]) -> SourceGraphCovariance:
        """Return the covariance of the observations with the given IDs.

        Args:
            observation_ids: Identifiers, in the wanted order.

        Returns:
            The restricted covariance.

        Raises:
            ValueError: If an identifier is unknown.

        References:
            [EQ-MEAS-OBS-004].

        """
        position = {name: i for i, name in enumerate(self._ids)}
        missing = [name for name in observation_ids if name not in position]
        if missing:
            raise ValueError(f"unknown observation IDs: {missing}")
        return self.subset([position[name] for name in observation_ids])


@_equation("EQ-MEAS-OBS-001")
@_equation("EQ-MEAS-SRC-001")
@_scientific_method(
    "uncertis.source_graph_covariance", operation="uq.sources.structured_covariance"
)
def source_graph_covariance(graph: SourceGraph) -> SourceGraphCovariance:
    """Return the structured covariance of a source graph.

    Args:
        graph: A validated :class:`~uncertis.uq.SourceGraph`.

    Returns:
        ``D + F W F^T`` equal to ``graph.covariance()``; sources of
        observation scope enter ``D``, every other scope one column of
        ``F`` with weight ``u^2``. Sources with zero uncertainty add nothing.

    References:
        [EQ-MEAS-OBS-001], [EQ-MEAS-SRC-001].

    """
    by_id = {s.source_id: s for s in graph.sources}
    n = len(graph.observations)
    # One pass over the sensitivities: the dense design matrix of
    # ``graph.design_matrix()`` has one column per observation-scope source
    # instance and costs O(n^2) memory, which the structured form avoids.
    # The coefficients, their accumulation order and the column order are
    # those of that matrix, so the result is unchanged.
    column_of: dict[str, int] = {}
    weights: list[float] = []
    row_coefficients: list[dict[str, float]] = []
    for obs in graph.observations:
        coefficients: dict[str, float] = {}
        for source_id, sensitivity in obs.sensitivities.items():
            key = graph._instance(obs, by_id[source_id])
            coefficients[key] = coefficients.get(key, 0.0) + sensitivity
            if key not in column_of:
                column_of[key] = len(column_of)
        row_coefficients.append(coefficients)
    diagonal = [0.0] * n
    shared: dict[str, int] = {}
    for key in column_of:
        source_id, scope, _ = key.split("|", 2)
        variance = by_id[source_id].standard_uncertainty ** 2
        if variance == 0.0 or scope == SourceScope.OBSERVATION.value:
            continue
        shared[key] = len(shared)
        weights.append(variance)
    for i, coefficients in enumerate(row_coefficients):
        for key, coefficient in coefficients.items():
            source_id, scope, _ = key.split("|", 2)
            variance = by_id[source_id].standard_uncertainty ** 2
            if variance != 0.0 and scope == SourceScope.OBSERVATION.value:
                diagonal[i] += variance * coefficient**2
    rank = len(shared)
    factor = []
    for coefficients in row_coefficients:
        row = [0.0] * rank
        for key, coefficient in coefficients.items():
            if key in shared:
                row[shared[key]] = coefficient
        factor.append(tuple(row))
    return SourceGraphCovariance(
        graph.observation_ids, diagonal, tuple(factor), weights
    )


__all__ = ["SourceGraphCovariance", "source_graph_covariance"]
