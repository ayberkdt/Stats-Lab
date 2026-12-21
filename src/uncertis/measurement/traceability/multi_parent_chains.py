"""Multi-parent calibration chains and drift estimated from censored history.

:mod:`uncertis.measurement.traceability.traceability` models a chain as a tree: every
node is calibrated against one parent. Two extensions follow here.

*Multi-parent chains.* A calibration may derive its value from several
parent standards, ``x_n = sum_p c_np x_p + e_n``, and the parents often
share ancestors (two reference standards calibrated by one national
laboratory). :class:`TraceabilityDag` stores the chain as a directed acyclic
graph, rejects cycles and missing parents, and propagates the uncertainty
through the total sensitivity of a node to every ancestor, summed over all
paths, so a shared ancestor enters once, with the coherent sum of its path
sensitivities, and never once per parent [EQ-MEAS-TRC-004]. Treating the
parents as independent understates the variance when the sensitivities
share a sign and overstates it when they do not. The own errors of two
certificates may also be correlated explicitly; the correlation matrix must
be positive semidefinite.

*Drift from a calibration history.* Recalibration planning needs the drift
rate of an instrument, but an as-found inspection often only tells that the
deviation exceeded the tolerance: the entry is known to lie in an interval,
not at a value. :func:`fit_linear_drift` maximizes the likelihood of the
linear drift ``dev(t) = a + b t + eps`` with ``eps ~ N(0, sigma^2)`` when
every entry is either an exact deviation (a density term) or an interval
(a probability term) [EQ-MEAS-TRC-005]. Discarding the censored entries, or
replacing them by the tolerance limit, biases the drift.

Assumptions:
    Own errors of the nodes are independent unless a correlation is given;
    sensitivities are constants (linear propagation). Drift is linear in
    time with one normal error scale; the adjustment between calibrations
    is not modelled, so a history must be taken between adjustments.

Common pitfalls:
    - An out-of-tolerance entry is an interval ``[L, inf)`` or ``(-inf,
      -L]``; when only ``|dev| > L`` is known, the sign has to be declared,
      because a union of two intervals is not supported.
    - With few exact entries or one inspection time the slope and scale are
      not identified; the fit refuses those histories instead of returning
      a boundary solution.
    - Parameter uncertainty is the observed-information (asymptotic) value
      and is unreliable for short histories.

References:
    [REF-JCGM-100-2008], [REF-JCGM-200-2012, entry 2.41],
    [REF-ILAC-G24-2022], [REF-KLEIN-MOESCHBERGER-2003],
    [EQ-MEAS-TRC-001], [EQ-MEAS-TRC-004], [EQ-MEAS-TRC-005].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.traceability.traceability import (
    LinearDriftModel,
    TraceabilityGraph,
)
from uncertis.numerics.linalg import inverse_spd, solve_spd, symmetric_eigen
from uncertis.stats.distributions import Normal
from uncertis.uq.sources.graph import (
    EvaluationType,
    MeasurementSource,
    SourceGraph,
    SourceObservation,
    SourceScope,
)

__all__ = [
    "DagNode",
    "DriftObservation",
    "LinearDriftFit",
    "ParentLink",
    "TraceabilityDag",
    "fit_linear_drift",
]

# ------------------------------------------------------------ multi-parent


@dataclass(frozen=True)
class ParentLink:
    """One parent of a calibration node.

    Args:
        parent_id: Identifier of the parent node.
        sensitivity: Dimensionless coefficient ``c`` of the parent in the
            node's value (default 1: the parent's error enters one for one).

    Raises:
        ValueError: If the identifier is empty or the sensitivity is not
            finite.

    References:
        [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

    """

    parent_id: str
    sensitivity: float = 1.0

    @_equation("EQ-MEAS-TRC-004")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        if not isinstance(self.parent_id, str) or not self.parent_id.strip():
            raise ValueError("parent_id must be non-empty text")
        require_finite_real(self.sensitivity, name="sensitivity")


@dataclass(frozen=True)
class DagNode:
    """A standard or instrument that may derive from several parents.

    Args:
        node_id: Unique identifier.
        standard_uncertainty: Standard uncertainty of this node's own
            calibration error ``e_n`` (for a root, of the standard itself).
        unit: Unit symbol, the same as that of every parent.
        parents: Links to the parents; empty for a root.
        description: Free text.

    Raises:
        ValueError: If the identifier is empty, the uncertainty is negative
            or not finite, a parent repeats or is the node itself.

    References:
        [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

    """

    node_id: str
    standard_uncertainty: float
    unit: str
    parents: tuple[ParentLink, ...] = ()
    description: str = ""

    @_equation("EQ-MEAS-TRC-004")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("node_id must be non-empty text")
        if require_finite_real(self.standard_uncertainty, name="uncertainty") < 0.0:
            raise ValueError("standard_uncertainty must be non-negative")
        ids = [p.parent_id for p in self.parents]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.node_id}: a parent is listed twice")
        if self.node_id in ids:
            raise ValueError(f"{self.node_id} cannot derive from itself")
        object.__setattr__(self, "parents", tuple(self.parents))


@dataclass(frozen=True)
class TraceabilityDag:
    """Calibration chain with nodes that derive from several parents.

    The value of node ``n`` is ``x_n = sum_p c_np x_p + e_n``; the own errors
    ``e_n`` have standard uncertainty ``u_n`` and are independent unless
    ``error_correlations`` says otherwise.

    Args:
        nodes: Nodes with unique identifiers; every parent is a node.
        error_correlations: Correlation ``rho`` in ``[-1, 1]`` between the
            own errors of two nodes, keyed by an ``(id, id)`` pair given in
            either order. The resulting correlation matrix must be positive
            semidefinite.

    Raises:
        ValueError: On duplicate identifiers, a missing parent, a cycle, a
            parent in a different unit, an unknown or repeated correlation
            key, or a correlation matrix that is not positive semidefinite.

    References:
        [EQ-MEAS-TRC-004], [REF-JCGM-100-2008], [REF-JCGM-200-2012, entry
        2.41].

    """

    nodes: Sequence[DagNode]
    error_correlations: Mapping[tuple[str, str], float] = field(default_factory=dict)
    _order: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    @_equation("EQ-MEAS-TRC-004")
    def __post_init__(self) -> None:
        """Validate the graph and cache its topological order.

        Raises:
            ValueError: If the graph is inconsistent.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        nodes = tuple(self.nodes)
        by_id = {n.node_id: n for n in nodes}
        if len(by_id) != len(nodes):
            raise ValueError("node IDs must be unique")
        for node in nodes:
            for link in node.parents:
                if link.parent_id not in by_id:
                    raise ValueError(
                        f"{node.node_id}: missing upstream link {link.parent_id}"
                    )
                if by_id[link.parent_id].unit != node.unit:
                    raise ValueError(
                        f"unit of {node.node_id} ({node.unit}) differs from its "
                        f"parent {link.parent_id}"
                    )
        order = self._sorted(nodes)
        corr: dict[tuple[str, str], float] = {}
        for (a, b), rho in dict(self.error_correlations).items():
            if a not in by_id or b not in by_id or a == b:
                raise ValueError(f"invalid correlation pair ({a}, {b})")
            key = (a, b) if a <= b else (b, a)
            if key in corr:
                raise ValueError(f"correlation of {key} given twice")
            if not -1.0 <= require_finite_real(rho, name="correlation") <= 1.0:
                raise ValueError("correlations must lie in [-1, 1]")
            corr[key] = float(rho)
        if corr:
            ids = [n.node_id for n in nodes]
            matrix = [
                [
                    1.0 if i == j else corr.get((min(a, b), max(a, b)), 0.0)
                    for j, b in enumerate(ids)
                ]
                for i, a in enumerate(ids)
            ]
            if symmetric_eigen(tuple(tuple(r) for r in matrix))[0][0] < -1e-12:
                raise ValueError("error correlations are not positive semidefinite")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "error_correlations", corr)
        object.__setattr__(self, "_order", order)

    @staticmethod
    @_equation("EQ-MEAS-TRC-004")
    def _sorted(nodes: Sequence[DagNode]) -> tuple[str, ...]:
        """Return node IDs in parents-first order (Kahn's algorithm).

        Args:
            nodes: Nodes whose parents all exist.

        Returns:
            Identifiers, every parent before its children.

        Raises:
            ValueError: If the graph has a cycle.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        pending = {n.node_id: {p.parent_id for p in n.parents} for n in nodes}
        order: list[str] = []
        while pending:
            ready = [i for i, deps in pending.items() if not deps]
            if not ready:
                raise ValueError(
                    f"cycle among {sorted(pending)}: a calibration chain is acyclic"
                )
            for i in ready:
                order.append(i)
                del pending[i]
            for deps in pending.values():
                deps.difference_update(ready)
        return tuple(order)

    @_equation("EQ-MEAS-TRC-004")
    def _node(self, node_id: str) -> DagNode:
        """Return a node by identifier.

        Args:
            node_id: Identifier.

        Returns:
            The node.

        Raises:
            ValueError: If the identifier is unknown.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise ValueError(f"unknown node {node_id}")

    @_equation("EQ-MEAS-TRC-004")
    def topological_order(self) -> tuple[str, ...]:
        """Return the node IDs with every parent before its children.

        Returns:
            The order found at construction.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        return self._order

    @_equation("EQ-MEAS-TRC-004")
    def sensitivities(self, node_id: str) -> dict[str, float]:
        """Return the total sensitivity of a node to each ancestor.

        ``w_na`` is the sum over all directed paths from ``a`` down to ``n``
        of the product of the link sensitivities along the path, with
        ``w_nn = 1``; ancestors reached by no path are omitted.

        Args:
            node_id: The node.

        Returns:
            Mapping from ancestor ID (the node itself included) to ``w``.

        Raises:
            ValueError: If the identifier is unknown.

        References:
            [EQ-MEAS-TRC-004].

        """
        self._node(node_id)
        weights: dict[str, dict[str, float]] = {}
        for nid in self.topological_order():
            node = self._node(nid)
            acc: dict[str, float] = {nid: 1.0}
            for link in node.parents:
                for anc, w in weights[link.parent_id].items():
                    acc[anc] = acc.get(anc, 0.0) + link.sensitivity * w
            weights[nid] = acc
            if nid == node_id:
                break
        return dict(weights[node_id])

    @_equation("EQ-MEAS-TRC-004")
    def _error_cov(self, a: str, b: str) -> float:
        """Return the covariance of two own errors.

        Args:
            a: First node.
            b: Second node.

        Returns:
            ``u_a^2`` when equal, ``rho u_a u_b`` otherwise.

        References:
            [EQ-MEAS-TRC-004].

        """
        ua = self._node(a).standard_uncertainty
        if a == b:
            return ua * ua
        rho = self.error_correlations.get((min(a, b), max(a, b)), 0.0)
        return rho * ua * self._node(b).standard_uncertainty

    @_equation("EQ-MEAS-TRC-004")
    def covariance_of(
        self, first: Mapping[str, float], second: Mapping[str, float]
    ) -> float:
        """Return the covariance of two linear forms of the own errors.

        Args:
            first: Coefficients of the own errors of the first quantity.
            second: Coefficients of the second.

        Returns:
            ``sum_a sum_b first_a second_b Cov(e_a, e_b)``.

        References:
            [EQ-MEAS-TRC-004].

        """
        return math.fsum(
            wa * wb * self._error_cov(a, b)
            for a, wa in first.items()
            for b, wb in second.items()
        )

    @_equation("EQ-MEAS-TRC-004")
    def variance(self, node_id: str) -> float:
        """Return ``Var(x_n - x_n_true)``, shared ancestors counted once.

        Args:
            node_id: The node.

        Returns:
            The variance of the accumulated calibration error.

        References:
            [EQ-MEAS-TRC-004].

        """
        w = self.sensitivities(node_id)
        return self.covariance_of(w, w)

    @_equation("EQ-MEAS-TRC-004")
    def standard_uncertainty(self, node_id: str) -> float:
        """Return the standard uncertainty accumulated at a node.

        Args:
            node_id: The node.

        Returns:
            ``sqrt(variance)``.

        References:
            [EQ-MEAS-TRC-004].

        """
        return math.sqrt(self.variance(node_id))

    @_equation("EQ-MEAS-TRC-004")
    def covariance(self, first: str, second: str) -> float:
        """Return the covariance of the accumulated errors of two nodes.

        Args:
            first: First node.
            second: Second node.

        Returns:
            ``sum_a sum_b w_first,a w_second,b Cov(e_a, e_b)``.

        References:
            [EQ-MEAS-TRC-004].

        """
        return self.covariance_of(self.sensitivities(first), self.sensitivities(second))

    @_equation("EQ-MEAS-TRC-004")
    def correlation(self, first: str, second: str) -> float:
        """Return the correlation of the accumulated errors of two nodes.

        Args:
            first: First node.
            second: Second node.

        Returns:
            The correlation coefficient.

        Raises:
            ValueError: If either variance is zero.

        References:
            [EQ-MEAS-TRC-004].

        """
        va, vb = self.variance(first), self.variance(second)
        if va <= 0.0 or vb <= 0.0:
            raise ValueError("a variance is zero; the correlation is undefined")
        return self.covariance(first, second) / math.sqrt(va * vb)

    @_equation("EQ-MEAS-TRC-004")
    def combination_variance(self, coefficients: Mapping[str, float]) -> float:
        """Return the variance of ``sum_i g_i x_i`` over nodes.

        Args:
            coefficients: Weight ``g_i`` of each node ``i``.

        Returns:
            The variance of the combination of accumulated errors (a mean
            uses ``1/k`` per node, a difference ``+1`` and ``-1``).

        References:
            [EQ-MEAS-TRC-004].

        """
        total: dict[str, float] = {}
        for nid, g in coefficients.items():
            for anc, w in self.sensitivities(nid).items():
                total[anc] = total.get(anc, 0.0) + g * w
        return self.covariance_of(total, total)

    @_equation("EQ-MEAS-TRC-004")
    def independent_parents_variance(self, node_id: str) -> float:
        """Return the variance if the parents were wrongly taken independent.

        ``u_n^2 + sum_p c_np^2 Var(x_p)`` with each parent's exact variance
        but no covariance between parents, so a shared ancestor is counted
        once per parent. It is the comparison value that shows what the
        shared structure changes.

        Args:
            node_id: The node.

        Returns:
            The variance under the independence assumption.

        References:
            [EQ-MEAS-TRC-004].

        """
        node = self._node(node_id)
        return node.standard_uncertainty**2 + math.fsum(
            link.sensitivity**2 * self.variance(link.parent_id) for link in node.parents
        )

    @_equation("EQ-MEAS-TRC-004")
    def shared_ancestors(self, first: str, second: str) -> tuple[str, ...]:
        """Return the ancestors that both nodes depend on.

        Args:
            first: First node.
            second: Second node.

        Returns:
            Common ancestors (a node counts as its own ancestor), in
            topological order.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        a = self.sensitivities(first)
        b = self.sensitivities(second)
        return tuple(i for i in self.topological_order() if i in a and i in b)

    @_equation("EQ-MEAS-SRC-001")
    @_equation("EQ-MEAS-TRC-004")
    def source_graph(self, node_ids: Sequence[str]) -> SourceGraph:
        """Export the nodes as a :class:`~uncertis.uq.SourceGraph`.

        Each ancestor is one campaign-scoped source and an observation has
        the total sensitivity ``w_na`` to it, so the graph's covariance
        equals :meth:`covariance`.

        Args:
            node_ids: Nodes, one observation each.

        Returns:
            The source graph.

        Raises:
            ValueError: If an identifier is unknown or own-error
                correlations are declared (a source graph has independent
                sources).

        References:
            [EQ-MEAS-TRC-004], [EQ-MEAS-SRC-001].

        """
        if self.error_correlations:
            raise ValueError("a source graph cannot hold correlated own errors")
        ids = list(node_ids)
        sens = {i: self.sensitivities(i) for i in ids}
        used: dict[str, None] = {}
        for w in sens.values():
            for anc in w:
                used.setdefault(anc, None)
        sources = [
            MeasurementSource(
                anc,
                self._node(anc).standard_uncertainty,
                EvaluationType.TYPE_B,
                SourceScope.CAMPAIGN,
                unit=self._node(anc).unit,
                description=self._node(anc).description,
            )
            for anc in used
        ]
        return SourceGraph(sources, [SourceObservation(i, sens[i]) for i in ids])

    @classmethod
    @_equation("EQ-MEAS-TRC-001")
    @_equation("EQ-MEAS-TRC-004")
    def from_tree(cls, graph: TraceabilityGraph) -> TraceabilityDag:
        """Convert a one-parent :class:`TraceabilityGraph` to a DAG.

        Args:
            graph: A tree-shaped chain without missing links.

        Returns:
            The DAG with unit sensitivity on every link.

        Raises:
            ValueError: If the chain has a missing upstream link.

        References:
            [EQ-MEAS-TRC-004], [EQ-MEAS-TRC-001].

        """
        if graph.missing_links():
            raise ValueError("the chain has a missing upstream link")
        return cls(
            [
                DagNode(
                    n.node_id,
                    n.standard_uncertainty,
                    n.unit,
                    () if n.traced_to is None else (ParentLink(n.traced_to),),
                    n.description,
                )
                for n in graph.nodes
            ]
        )


# --------------------------------------------------- drift with censoring

_STD = Normal(0.0, 1.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


@dataclass(frozen=True)
class DriftObservation:
    """One inspection of the deviation of an instrument.

    The deviation is known exactly (``lower == upper``) or only to lie in
    ``[lower, upper]`` (an infinite end is allowed).

    Args:
        time: Time since the last adjustment, non-negative.
        lower: Lower end of the interval, ``-inf`` allowed.
        upper: Upper end, ``inf`` allowed.

    Raises:
        ValueError: If the time is invalid or ``lower > upper``.

    References:
        [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

    """

    time: float
    lower: float
    upper: float

    @_equation("EQ-MEAS-TRC-005")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

        """
        if require_finite_real(self.time, name="time") < 0.0:
            raise ValueError("time must be non-negative")
        if math.isnan(self.lower) or math.isnan(self.upper):
            raise ValueError("interval ends must not be NaN")
        if self.lower > self.upper:
            raise ValueError("lower must not exceed upper")
        if math.isinf(self.lower) and math.isinf(self.upper):
            if self.lower == self.upper:
                raise ValueError("an interval cannot be a single infinity")

    @classmethod
    @_equation("EQ-MEAS-TRC-005")
    def exact(cls, time: float, deviation: float) -> DriftObservation:
        """Return an exactly observed deviation.

        Args:
            time: Time since adjustment.
            deviation: Observed deviation.

        Returns:
            The observation.

        References:
            [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

        """
        d = require_finite_real(deviation, name="deviation")
        return cls(time, d, d)

    @classmethod
    @_equation("EQ-MEAS-TRC-005")
    def out_of_tolerance(
        cls, time: float, tolerance: float, side: str = "upper"
    ) -> DriftObservation:
        """Return an entry known only to be beyond a tolerance limit.

        Args:
            time: Time since adjustment.
            tolerance: Positive tolerance ``L``.
            side: ``upper`` for ``dev >= L`` or ``lower`` for ``dev <= -L``.

        Returns:
            The interval observation.

        Raises:
            ValueError: If the tolerance is not positive or the side is
                unknown.

        References:
            [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

        """
        lim = require_finite_real(tolerance, name="tolerance")
        if lim <= 0.0:
            raise ValueError("tolerance must be positive")
        if side == "upper":
            return cls(time, lim, math.inf)
        if side == "lower":
            return cls(time, -math.inf, -lim)
        raise ValueError("side must be 'upper' or 'lower'")

    @property
    @_equation("EQ-MEAS-TRC-005")
    def censored(self) -> bool:
        """Return whether the deviation is only known to lie in an interval.

        Returns:
            ``True`` when ``lower < upper``.

        References:
            [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

        """
        return self.lower < self.upper


@_equation("EQ-MEAS-TRC-005")
def _log_phi(z: float) -> float:
    """Return the log of the standard normal density.

    Args:
        z: Finite point.

    Returns:
        ``-z^2 / 2 - log sqrt(2 pi)``.

    References:
        [EQ-MEAS-TRC-005].

    """
    return -0.5 * z * z - _LOG_SQRT_2PI


@_equation("EQ-MEAS-TRC-005")
def _log_cdf(z: float) -> float:
    """Return ``log Phi(z)`` allowing infinite arguments.

    Args:
        z: Point, possibly infinite.

    Returns:
        ``0`` at ``+inf``, ``-inf`` at ``-inf``, else the stable value.

    References:
        [EQ-MEAS-TRC-005].

    """
    if math.isinf(z):
        return 0.0 if z > 0.0 else -math.inf
    return _STD.log_cdf(z)


@_equation("EQ-MEAS-TRC-005")
def _log_interval_mass(zl: float, zh: float) -> float:
    """Return ``log(Phi(zh) - Phi(zl))`` without cancellation.

    Args:
        zl: Lower standardized end.
        zh: Upper standardized end, ``>= zl``.

    Returns:
        The log probability; both ends are reflected into the lower tail
        when the interval lies above zero.

    References:
        [EQ-MEAS-TRC-005].

    """
    if zl >= 0.0:
        zl, zh = -zh, -zl
    if zh <= 0.0:
        lh, ll = _log_cdf(zh), _log_cdf(zl)
        if zl == -math.inf:
            return lh
        return lh + math.log1p(-min(math.exp(ll - lh), 1.0 - 1e-16))
    return math.log(math.exp(_log_cdf(zh)) - math.exp(_log_cdf(zl)))


@_equation("EQ-MEAS-TRC-005")
def _loglik_grad(
    theta: Sequence[float], obs: Sequence[DriftObservation]
) -> tuple[float, list[float]]:
    """Return the log likelihood and its gradient in ``(a, b, log sigma)``.

    Args:
        theta: ``(a, b, s)`` with ``sigma = exp(s)``.
        obs: Observations.

    Returns:
        ``(loglik, [d/da, d/db, d/ds])``.

    References:
        [EQ-MEAS-TRC-005].

    """
    a, b, s = theta
    sigma = math.exp(s)
    ll = 0.0
    ga = gb = gs = 0.0
    for o in obs:
        mu = a + b * o.time
        if not o.censored:
            z = (o.lower - mu) / sigma
            ll += -s + _log_phi(z)
            ga += z / sigma
            gb += z * o.time / sigma
            gs += z * z - 1.0
            continue
        zl = (o.lower - mu) / sigma if math.isfinite(o.lower) else -math.inf
        zh = (o.upper - mu) / sigma if math.isfinite(o.upper) else math.inf
        log_d = _log_interval_mass(zl, zh)
        ll += log_d
        rh = math.exp(_log_phi(zh) - log_d) if math.isfinite(zh) else 0.0
        rl = math.exp(_log_phi(zl) - log_d) if math.isfinite(zl) else 0.0
        g_mu = (rl - rh) / sigma
        ga += g_mu
        gb += g_mu * o.time
        gs += -(
            (zh * rh if math.isfinite(zh) else 0.0)
            - (zl * rl if math.isfinite(zl) else 0.0)
        )
    return ll, [ga, gb, gs]


@_equation("EQ-MEAS-TRC-005")
def _num_hessian(
    theta: Sequence[float], obs: Sequence[DriftObservation]
) -> list[list[float]]:
    """Return the Hessian by central differences of the analytic gradient.

    Args:
        theta: Parameters.
        obs: Observations.

    Returns:
        The symmetrized 3 x 3 Hessian.

    References:
        [EQ-MEAS-TRC-005].

    """
    cols: list[list[float]] = []
    for j in range(3):
        h = 1e-5 * max(1.0, abs(theta[j]))
        up = list(theta)
        dn = list(theta)
        up[j] += h
        dn[j] -= h
        gu = _loglik_grad(up, obs)[1]
        gd = _loglik_grad(dn, obs)[1]
        cols.append([(gu[i] - gd[i]) / (2.0 * h) for i in range(3)])
    return [[0.5 * (cols[j][i] + cols[i][j]) for j in range(3)] for i in range(3)]


@dataclass(frozen=True)
class LinearDriftFit:
    """Maximum-likelihood linear drift with its uncertainty.

    Attributes:
        intercept: Estimated ``a`` (deviation at adjustment).
        slope: Estimated drift rate ``b`` per time unit.
        sigma: Estimated normal error scale.
        log_likelihood: Maximized log likelihood.
        covariance: Asymptotic covariance of ``(a, b, log sigma)`` from the
            observed information, or ``None`` if it is not positive
            definite.
        n_exact: Number of exact entries.
        n_censored: Number of interval entries.
        iterations: Newton iterations used.
        converged: Whether the gradient fell below the tolerance.
        gradient_norm: Largest absolute gradient component at the estimate.

    References:
        [EQ-MEAS-TRC-005].

    """

    intercept: float
    slope: float
    sigma: float
    log_likelihood: float
    covariance: tuple[tuple[float, ...], ...] | None
    n_exact: int
    n_censored: int
    iterations: int
    converged: bool
    gradient_norm: float

    @property
    @_equation("EQ-MEAS-TRC-005")
    def slope_standard_error(self) -> float | None:
        """Return the asymptotic standard error of the drift rate.

        Returns:
            ``sqrt(Cov_bb)`` or ``None`` when no covariance is available.

        References:
            [EQ-MEAS-TRC-005].

        """
        if self.covariance is None:
            return None
        return math.sqrt(self.covariance[1][1])

    @_equation("EQ-MEAS-TRC-005")
    def predictive_sd(self, t: float, *, parameter_uncertainty: bool = True) -> float:
        """Return the standard deviation of a future deviation at ``t``.

        Args:
            t: Time since adjustment, non-negative.
            parameter_uncertainty: Add ``Var(a + b t)`` from the covariance
                (delta method) to ``sigma^2``.

        Returns:
            ``sqrt(sigma^2 + Var(a + b t))``, or ``sigma`` when the
            covariance is unavailable or not requested.

        References:
            [EQ-MEAS-TRC-005].

        """
        tt = require_finite_real(t, name="t")
        extra = 0.0
        if parameter_uncertainty and self.covariance is not None:
            c = self.covariance
            extra = c[0][0] + 2.0 * tt * c[0][1] + tt * tt * c[1][1]
        return math.sqrt(self.sigma**2 + max(extra, 0.0))

    @_equation("EQ-MEAS-TRC-002")
    @_equation("EQ-MEAS-TRC-005")
    def out_of_tolerance_probability(
        self, t: float, tolerance: float, *, parameter_uncertainty: bool = True
    ) -> float:
        """Return ``P(|a + b t + eps| > tolerance)`` for the fitted drift.

        Args:
            t: Time since adjustment, non-negative.
            tolerance: Positive tolerance limit.
            parameter_uncertainty: Include the delta-method parameter
                variance in the predictive spread.

        Returns:
            The probability, from the normal predictive law, evaluated through
            :class:`~uncertis.measurement.traceability.traceability.LinearDriftModel`.

        References:
            [EQ-MEAS-TRC-005], [EQ-MEAS-TRC-002].

        """
        model = LinearDriftModel(
            self.predictive_sd(t, parameter_uncertainty=parameter_uncertainty),
            0.0,
            0.0,
            tolerance,
            initial_mean=self.intercept + self.slope * require_finite_real(t, name="t"),
        )
        return model.out_of_tolerance_probability(0.0)


@_equation("EQ-MEAS-TRC-005")
def _initial(obs: Sequence[DriftObservation]) -> tuple[float, float, float]:
    """Return a starting point by least squares on finite interval ends.

    Args:
        obs: Observations.

    Returns:
        ``(a, b, s)``.

    Raises:
        ValueError: If the history cannot identify a drift.

    References:
        [EQ-MEAS-TRC-005].

    """
    pts = []
    for o in obs:
        if o.censored:
            ends = [v for v in (o.lower, o.upper) if math.isfinite(v)]
            if not ends:
                continue
            pts.append((o.time, math.fsum(ends) / len(ends)))
        else:
            pts.append((o.time, o.lower))
    times = {t for t, _ in pts}
    if len(pts) < 3 or len(times) < 2:
        raise ValueError("the history cannot identify a drift (need >= 3 entries)")
    tm = math.fsum(t for t, _ in pts) / len(pts)
    ym = math.fsum(y for _, y in pts) / len(pts)
    sxx = math.fsum((t - tm) ** 2 for t, _ in pts)
    b = math.fsum((t - tm) * (y - ym) for t, y in pts) / sxx
    a = ym - b * tm
    rss = math.fsum((y - a - b * t) ** 2 for t, y in pts)
    scale = math.sqrt(rss / len(pts))
    if scale <= 0.0:
        scale = 1e-6 * max(1.0, abs(ym))
    return a, b, math.log(scale)


@_equation("EQ-MEAS-TRC-005")
@_source("REF-KLEIN-MOESCHBERGER-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_linear_drift", operation="measurement.traceability.drift_model_fit"
)
def fit_linear_drift(
    observations: Sequence[DriftObservation],
    *,
    max_iterations: int = 200,
    tolerance: float = 1e-10,
) -> LinearDriftFit:
    """Fit ``dev(t) = a + b t + eps`` by maximum likelihood with censoring.

    An exact entry contributes the normal log density of its deviation, an
    interval entry the log probability that the deviation falls in the
    interval. The likelihood is maximized by damped Newton iteration in
    ``(a, b, log sigma)`` from a least-squares start, with a numerical
    Hessian of the analytic gradient.

    Args:
        observations: The history, at least three informative entries at
            two or more times, of which at least two are exact.
        max_iterations: Iteration limit.
        tolerance: Convergence tolerance on the Newton decrement
            ``g' (-H)^{-1} g`` (about twice the remaining log-likelihood
            gain), scaled by ``1 + |loglik|``.

    Returns:
        The fit; check ``converged`` before using it.

    Raises:
        ValueError: If the history is too short, has fewer than two exact
            entries, or the exact entries are collinear so that the scale
            is not estimable.

    References:
        [EQ-MEAS-TRC-005], [REF-KLEIN-MOESCHBERGER-2003].

    """
    obs = tuple(observations)
    n_exact = sum(1 for o in obs if not o.censored)
    n_cens = len(obs) - n_exact
    if n_exact < 2:
        raise ValueError("at least two exact entries are needed to estimate the scale")
    theta = list(_initial(obs))
    if all(not o.censored for o in obs) and theta[2] < math.log(1e-12):
        raise ValueError("the exact entries lie on a line; sigma is not estimable")
    ll, grad = _loglik_grad(theta, obs)
    converged = False
    it = 0
    while it < max_iterations:
        it += 1
        hess = _num_hessian(theta, obs)
        lam = 0.0
        step: Sequence[float] | None = None
        for _ in range(60):
            m = tuple(
                tuple(-hess[i][j] + (lam if i == j else 0.0) for j in range(3))
                for i in range(3)
            )
            try:
                step = solve_spd(m, tuple(grad))
                break
            except ValueError:
                lam = max(2.0 * lam, 1e-6)
        if step is None:
            break
        decrement = math.fsum(g * d for g, d in zip(grad, step, strict=True))
        done = decrement <= tolerance * (1.0 + abs(ll))
        scale = 1.0
        for _ in range(60):
            trial = [theta[i] + scale * step[i] for i in range(3)]
            ll_new, grad_new = _loglik_grad(trial, obs)
            if math.isfinite(ll_new) and ll_new >= ll:
                break
            scale *= 0.5
        else:
            converged = done
            break
        theta, ll, grad = trial, ll_new, grad_new
        if done:
            converged = True
            break
    gnorm = max(abs(g) for g in grad)
    cov: tuple[tuple[float, ...], ...] | None
    try:
        hess_fit = _num_hessian(theta, obs)
        inv = inverse_spd(tuple(tuple(-x for x in row) for row in hess_fit))
        cov = tuple(tuple(row) for row in inv)
    except ValueError:
        cov = None
    return LinearDriftFit(
        theta[0],
        theta[1],
        math.exp(theta[2]),
        ll,
        cov,
        n_exact,
        n_cens,
        it,
        converged,
        gnorm,
    )
