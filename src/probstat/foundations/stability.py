"""API stability labels and the deprecation helper.

Every top-level package carries one of three labels (ADR-0048):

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

Stability = Literal["stable", "provisional", "experimental"]

_P = ParamSpec("_P")
_R = TypeVar("_R")

PACKAGE_STABILITY: Mapping[str, Stability] = MappingProxyType(
    {
        "foundations": "stable",
        "numerics": "stable",
        "linalg": "stable",
        "probability": "stable",
        "statistics": "stable",
        "distributions": "stable",
        "sampling": "stable",
        "optimization": "stable",
        "monte_carlo": "provisional",
        "multivariate": "provisional",
        "inference": "provisional",
        "uq": "provisional",
        "processes": "provisional",
        "modeling": "provisional",
        "propagation": "provisional",
        "inverse": "provisional",
        "reliability": "provisional",
        "sensitivity": "provisional",
        "surrogates": "provisional",
        "validation": "provisional",
        "risk": "provisional",
        "filtering": "provisional",
        "data_assimilation": "provisional",
        "workflow": "provisional",
        "visualization": "provisional",
        "information": "experimental",
        "causal": "experimental",
        "design": "experimental",
        "conformal": "experimental",
        "timeseries": "experimental",
        "systems": "experimental",
        "cost": "experimental",
        "generative": "experimental",
        "methodlab": "experimental",
        "aerospace": "experimental",
        "measurement": "experimental",
    }
)

MODULE_STABILITY: Mapping[str, Stability] = MappingProxyType(
    {
        "filtering.extended_score": "experimental",
        "filtering.state_space_dual_derivatives": "experimental",
        "foundations.campaign_report": "experimental",
        "foundations.parallel_executor": "experimental",
        "foundations.resource_records": "experimental",
        "foundations.solver_status": "experimental",
        "inverse.adaptive_adjoint": "experimental",
        "inverse.goal_posterior": "experimental",
        "inverse.laplace_posterior": "experimental",
        "inverse.qoi_covariance": "experimental",
        "inverse.reduced_functional": "experimental",
        "linalg.amg": "experimental",
        "linalg.covariance_preconditioner": "experimental",
        "linalg.deflated_trace": "experimental",
        "linalg.gmres": "experimental",
        "linalg.incomplete_factorization": "experimental",
        "linalg.kkt": "experimental",
        "linalg.minres": "experimental",
        "linalg.minres_qlp": "experimental",
        "linalg.preconditioners": "experimental",
        "linalg.sparse": "experimental",
        "linalg.sparse_factorization": "experimental",
        "linalg.sparse_lu": "experimental",
        "linalg.stochastic_quadrature": "experimental",
        "monte_carlo.two_phase_importance": "experimental",
        "multivariate.batch_normal": "experimental",
        "numerics.derivative_capabilities": "experimental",
        "numerics.derivative_products": "experimental",
        "numerics.evaluation_cache": "experimental",
        "numerics.gradient_provider": "experimental",
        "numerics.implicit_derivatives": "experimental",
        "numerics.nlp_solution_adapter": "experimental",
        "numerics.ode_adjoint": "experimental",
        "numerics.ode_event_adjoint": "experimental",
        "numerics.ode_event_reset": "experimental",
        "numerics.ode_event_sensitivity": "experimental",
        "numerics.solution_derivatives": "experimental",
        "numerics.variable_scaling": "experimental",
        "optimization.box_active_set": "experimental",
        "optimization.filter_line_search": "experimental",
        "optimization.interior_point": "experimental",
        "optimization.interior_point_sparse": "experimental",
        "optimization.lbfgs": "experimental",
        "optimization.manifold_spd": "experimental",
        "optimization.manifolds": "experimental",
        "optimization.nlp": "experimental",
        "optimization.operator_least_squares": "experimental",
        "optimization.qp": "experimental",
        "optimization.qp_active_set": "experimental",
        "optimization.riemannian": "experimental",
        "optimization.riemannian_lbfgs": "experimental",
        "optimization.riemannian_trust_region": "experimental",
        "optimization.saa": "experimental",
        "optimization.sgd": "experimental",
        "optimization.sqp": "experimental",
        "optimization.variance_reduced": "experimental",
        "reliability.robust": "experimental",
        "risk.dro": "experimental",
        "risk.optimization": "experimental",
        "risk.wasserstein_dro": "experimental",
        "statistics.accumulator_state": "experimental",
        "statistics.log_weights": "experimental",
        "statistics.model_calls": "experimental",
        "uq.linear_source_model": "experimental",
        "workflow.campaign_data": "experimental",
    }
)
"""Labels of single modules that are newer than their package.

A module listed here overrides the label of its package in
:func:`package_stability`; the module is ``experimental`` while the package
keeps its own label. Keys are dotted names without the ``probstat.`` prefix.
"""


def package_stability(name: str) -> Stability:
    """Return the stability label of a package or of a labelled module.

    Args:
        name: Package or module name with or without the ``probstat.``
            prefix. A module (or a name below it) listed in
            ``MODULE_STABILITY`` returns that label; every other name
            returns the label of its top-level package.

    Returns:
        ``"stable"``, ``"provisional"``, or ``"experimental"``.

    Raises:
        KeyError: If the package has no label.

    References:
        Project API policy [REF-PROBSTAT-API]. No equation is evaluated.

    """
    dotted = name.removeprefix("probstat.")
    for module, label in MODULE_STABILITY.items():
        if dotted == module or dotted.startswith(module + "."):
            return label
    return PACKAGE_STABILITY[dotted.split(".")[0]]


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
        Project API policy [REF-PROBSTAT-API]. No equation is evaluated.

    """
    if not since.strip() or not removal.strip():
        raise ValueError("since and removal must be non-empty version strings")

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        """Wrap ``function`` so that each call warns.

        References:
            Project API policy [REF-PROBSTAT-API]. No equation is evaluated.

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
                Project API policy [REF-PROBSTAT-API]. No equation is evaluated.

            """
            warnings.warn(message, DeprecationWarning, stacklevel=2)
            return function(*args, **kwargs)

        note = f"\n\nDeprecated:\n    {message}.\n"
        # cleandoc first, so the unindented note does not stop inspect.getdoc
        # from removing the body's indentation.
        wrapper.__doc__ = inspect.cleandoc(function.__doc__ or "") + note
        return wrapper

    return decorate
