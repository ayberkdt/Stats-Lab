"""The covariance of a source graph as a ``CovarianceLike`` object.

:meth:`probstat.uq.SourceGraph.covariance` returns the dense matrix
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

from probstat.linalg.covariance_like import LowRankPlusDiagonalCovariance

from .measurement_sources import SourceGraph, SourceScope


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
    def observation_ids(self) -> tuple[str, ...]:
        """Return the observation identifiers in component order.

        References:
            [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

        """
        return self._ids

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


def source_graph_covariance(graph: SourceGraph) -> SourceGraphCovariance:
    """Return the structured covariance of a source graph.

    Args:
        graph: A validated :class:`~probstat.uq.SourceGraph`.

    Returns:
        ``D + F W F^T`` equal to ``graph.covariance()``; sources of
        observation scope enter ``D``, every other scope one column of
        ``F`` with weight ``u^2``. Sources with zero uncertainty add nothing.

    References:
        [EQ-MEAS-OBS-001], [EQ-MEAS-SRC-001].

    """
    by_id = {s.source_id: s for s in graph.sources}
    instances, a = graph.design_matrix()
    n = len(a)
    diagonal = [0.0] * n
    columns: list[int] = []
    weights: list[float] = []
    for j, key in enumerate(instances):
        source_id, scope, _ = key.split("|", 2)
        variance = by_id[source_id].standard_uncertainty ** 2
        if variance == 0.0:
            continue
        if scope == SourceScope.OBSERVATION.value:
            for i in range(n):
                diagonal[i] += variance * a[i][j] ** 2
        else:
            columns.append(j)
            weights.append(variance)
    factor = tuple(tuple(a[i][j] for j in columns) for i in range(n))
    return SourceGraphCovariance(graph.observation_ids, diagonal, factor, weights)


__all__ = ["SourceGraphCovariance", "source_graph_covariance"]
