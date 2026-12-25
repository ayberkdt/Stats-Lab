"""API stability labels and the deprecation helper.

Every package area (a key of ``PACKAGE_STABILITY`` such as ``core`` or
``stats.distributions``) carries one of three labels (ADR-0048, ADR-0452):

- ``stable``: names and semantics change only after a deprecation period of
  at least one minor release, announced by :func:`deprecated`.
- ``provisional``: the design is settled but signatures may still change;
  changes are deprecated first whenever a shim is practical.
- ``experimental``: recently added; anything may change in any release.

While the library is below 1.0 the labels describe intent, not a semantic
versioning guarantee; the changelog records every breaking change.
"""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Literal, ParamSpec, TypeVar

from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source

Stability = Literal["stable", "provisional", "experimental"]

_P = ParamSpec("_P")
_R = TypeVar("_R")

PACKAGE_STABILITY: Mapping[str, Stability] = MappingProxyType(
    {
        "core": "stable",
        "numerics": "stable",
        "numerics.linalg": "stable",
        "stats.probability": "stable",
        "stats.descriptive": "stable",
        "stats.distributions": "stable",
        "uq.sampling": "stable",
        "numerics.optimize": "stable",
        "numerics.optimize.polynomial": "experimental",
        "uq.monte_carlo": "provisional",
        "stats.multivariate": "provisional",
        "stats.inference": "provisional",
        "uq": "provisional",
        "stats.processes": "provisional",
        "uq.modeling": "provisional",
        "uq.propagation": "provisional",
        "inverse": "provisional",
        "engineering.reliability": "provisional",
        "uq.sensitivity": "provisional",
        "uq.surrogates": "provisional",
        "uq.validation": "provisional",
        "engineering.risk": "provisional",
        "inverse.filtering": "provisional",
        "inverse.assimilation": "provisional",
        "workflow": "provisional",
        "visualization": "provisional",
        "stats.information": "experimental",
        "stats.directional": "experimental",
        "stats.causal": "experimental",
        "measurement.design": "experimental",
        "stats.conformal": "experimental",
        "stats.timeseries": "experimental",
        "engineering.systems": "experimental",
        "engineering.cost": "experimental",
        "stats.generative": "experimental",
        "methodlab": "experimental",
        "engineering.aerospace": "experimental",
        "measurement": "experimental",
        "numerics.transforms": "experimental",
        "numerics.verified": "experimental",
        "numerics.tensor": "experimental",
        "numerics.approximation": "experimental",
        "numerics.pde": "experimental",
        "numerics.geometry": "experimental",
        "numerics.lie": "experimental",
        "numerics.spectral": "experimental",
        "numerics.matrix_equations": "experimental",
        "numerics.integral_equations": "experimental",
        "numerics.sets": "experimental",
        "numerics.topology": "experimental",
        "numerics.fractional": "experimental",
        "dynamics": "experimental",
        "dynamics.geometric": "experimental",
        "dynamics.control": "experimental",
        "dynamics.stochastic": "experimental",
        "dynamics.operators": "experimental",
        "dynamics.reduction": "experimental",
        "dynamics.reachability": "experimental",
        "dynamics.symmetry": "experimental",
    }
)

MODULE_STABILITY: Mapping[str, Stability] = MappingProxyType(
    {
        "inverse.filtering.extended_score": "experimental",
        "inverse.filtering.inertial": "experimental",
        "inverse.filtering.on_groups": "experimental",
        "inverse.filtering.state_space_dual_derivatives": "experimental",
        "core.campaign_report": "experimental",
        "core.parallel_executor": "experimental",
        "core.resource_records": "experimental",
        "core.solver_status": "experimental",
        "inverse.adjoint.adaptive": "experimental",
        "inverse.gaussian.goal_oriented": "experimental",
        "inverse.gaussian.laplace": "experimental",
        "inverse.gaussian.qoi_covariance": "experimental",
        "inverse.adjoint.reduced": "experimental",
        "inverse.pose_graphs": "experimental",
        "inverse.pose_graphs.certified": "experimental",
        "inverse.pose_graphs.least_squares": "experimental",
        "numerics.linalg.amg": "experimental",
        "numerics.linalg.banded": "experimental",
        "numerics.linalg.covariance_preconditioner": "experimental",
        "numerics.linalg.deflated_trace": "experimental",
        "numerics.linalg.gmres": "experimental",
        "numerics.linalg.incomplete_factorization": "experimental",
        "numerics.linalg.kkt": "experimental",
        "numerics.linalg.minres": "experimental",
        "numerics.linalg.minres_qlp": "experimental",
        "numerics.linalg.preconditioners": "experimental",
        "numerics.linalg.sparse": "experimental",
        "numerics.linalg.sparse_factorization": "experimental",
        "numerics.linalg.sparse_lu": "experimental",
        "numerics.linalg.stochastic_quadrature": "experimental",
        "uq.monte_carlo.two_phase_importance": "experimental",
        "stats.multivariate.batch_normal": "experimental",
        "numerics.autodiff.capabilities": "experimental",
        "numerics.autodiff.products": "experimental",
        "numerics.autodiff.cache": "experimental",
        "numerics.gradient_provider": "experimental",
        "numerics.implicit.tangent_adjoint": "experimental",
        "numerics.implicit.nlp_adapter": "experimental",
        "numerics.ode.adjoint": "experimental",
        "numerics.ode.event_adjoint": "experimental",
        "numerics.ode.event_reset": "experimental",
        "numerics.ode.event_sensitivity": "experimental",
        "numerics.implicit.kkt": "experimental",
        "numerics.implicit.scaling": "experimental",
        "numerics.optimize.unconstrained.box_projected": "experimental",
        "numerics.optimize.constrained.filter_line_search": "experimental",
        "numerics.optimize.constrained.interior_point": "experimental",
        "numerics.optimize.constrained.interior_point_sparse": "experimental",
        "numerics.optimize.unconstrained.lbfgs": "experimental",
        "numerics.optimize.manifold.spd": "experimental",
        "numerics.optimize.manifold.embedded": "experimental",
        "numerics.optimize.constrained.nlp": "experimental",
        "numerics.optimize.least_squares.operator_least_squares": "experimental",
        "numerics.optimize.sparse_derivatives": "experimental",
        "numerics.optimize.convex.cones": "experimental",
        "numerics.optimize.convex.conic": "experimental",
        "numerics.optimize.convex.equality_qp": "experimental",
        "numerics.optimize.convex.inequality_qp": "experimental",
        "numerics.optimize.manifold.first_order": "experimental",
        "numerics.optimize.manifold.lbfgs": "experimental",
        "numerics.optimize.manifold.trust_region": "experimental",
        "numerics.optimize.stochastic.sample_average": "experimental",
        "numerics.optimize.stochastic.sgd": "experimental",
        "numerics.optimize.constrained.sqp": "experimental",
        "numerics.optimize.stochastic.variance_reduced": "experimental",
        "engineering.reliability.robust": "experimental",
        "engineering.risk.measures.dro": "experimental",
        "engineering.risk.measures.cvar_optimization": "experimental",
        "engineering.risk.measures.wasserstein_dro": "experimental",
        "stats.descriptive.accumulator_state": "experimental",
        "stats.descriptive.log_weights": "experimental",
        "stats.descriptive.model_calls": "experimental",
        "uq.sources.linear_model": "experimental",
        "workflow.campaign_data": "experimental",
        "numerics.differential_algebra": "experimental",
        "numerics.autodiff.sparse": "experimental",
        "numerics.autodiff.graph": "experimental",
        "numerics.linalg.nonsymmetric": "experimental",
        "numerics.ode.taylor_series": "experimental",
        "numerics.ode.ensemble": "experimental",
        "numerics.differential_algebra.monomials": "experimental",
        "numerics.differential_algebra.series": "experimental",
        "numerics.differential_algebra.maps": "experimental",
        "numerics.differential_algebra.flow": "experimental",
        "numerics.differential_algebra.moments": "experimental",
        "numerics.differential_algebra.complex_series": "experimental",
        "numerics.linalg.semiseparable": "experimental",
        "numerics.linalg.lyapunov": "experimental",
        "uq.surrogates.state_space_gp": "experimental",
        "uq.surrogates.tensor_train": "experimental",
        "numerics.autodiff.sparse.pattern": "experimental",
        "numerics.autodiff.sparse.detection": "experimental",
        "numerics.autodiff.sparse.coloring": "experimental",
        "numerics.autodiff.sparse.compression": "experimental",
    }
)
"""Labels of single modules that are newer than their package.

A module listed here overrides the label of its package in
:func:`package_stability`; the module is ``experimental`` while the package
keeps its own label. Keys are dotted names without the ``uncertis.`` prefix.
"""


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
@_scientific_method(
    "uncertis.package_stability", operation="core.stability.package_label"
)
def package_stability(name: str) -> Stability:
    """Return the stability label of a package or of a labelled module.

    Args:
        name: Package or module name with or without the ``uncertis.``
            prefix. A module (or a name below it) listed in
            ``MODULE_STABILITY`` returns that label; every other name
            returns the label of the longest package area that contains
            it.

    Returns:
        ``"stable"``, ``"provisional"``, or ``"experimental"``.

    Raises:
        KeyError: If the package has no label.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    dotted = name.removeprefix("uncertis.")
    for module, label in MODULE_STABILITY.items():
        if dotted == module or dotted.startswith(module + "."):
            return label
    parts = dotted.split(".")
    for k in range(len(parts), 0, -1):
        area = ".".join(parts[:k])
        if area in PACKAGE_STABILITY:
            return PACKAGE_STABILITY[area]
    raise KeyError(dotted)


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
@_scientific_method("uncertis.deprecated", operation="core.api.deprecation_notice")
def deprecated(
    *, since: str, removal: str, alternative: str | None = None
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Return a decorator that marks a callable as deprecated.

    Calling the decorated function emits a :class:`DeprecationWarning` that
    names the version that deprecated it, the version that will remove it,
    and the replacement; the docstring gains a ``Deprecated`` note.

    Args:
        since: Version in which the deprecation was announced, e.g. ``"0.15"``.
        removal: Earliest version in which the callable may be removed.
        alternative: Replacement to use instead, if any.

    Returns:
        A decorator that preserves the wrapped callable's signature.

    Raises:
        ValueError: If ``since`` or ``removal`` is empty.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    if not since.strip() or not removal.strip():
        raise ValueError("since and removal must be non-empty version strings")

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        """Wrap ``function`` so that each call warns.

        References:
            Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

        """
        message = (
            f"{function.__qualname__} is deprecated since {since} and may be "
            f"removed in {removal}"
            + (f"; use {alternative} instead" if alternative else "")
        )

        @functools.wraps(function)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            """Warn, then call the deprecated function.

            References:
                Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

            """
            warnings.warn(message, DeprecationWarning, stacklevel=2)
            return function(*args, **kwargs)

        note = f"\n\nDeprecated:\n    {message}.\n"
        # cleandoc first, so the unindented note does not stop inspect.getdoc
        # from removing the body's indentation.
        wrapper.__doc__ = inspect.cleandoc(function.__doc__ or "") + note
        return wrapper

    return decorate
