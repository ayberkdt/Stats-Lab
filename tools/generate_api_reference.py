"""Generate ``docs/api-reference.md`` from the public API of ``uncertis``.

Every package's ``__all__`` (and that of public subpackages such as
``inference.survival``) is listed with the kind of each name and the first
line of its docstring. Run from the repository root::

    PYTHONPATH=src python tools/generate_api_reference.py

``tests/test_api_reference.py`` fails when the committed file is stale.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys
from pathlib import Path
from types import ModuleType

GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "Core and numerics",
        "Seeds, validation and records; special functions, quadrature, "
        "automatic differentiation, linear algebra, optimizers with conic and "
        "polynomial programs, tensor trains, approximation of functions, boundary "
        "value problems and elliptic equations, tensor calculus on manifolds, Lie "
        "algebras and groups, "
        "discrete Fourier transforms, and "
        "results with proved error bounds.",
        (
            "core",
            "numerics",
            "numerics.linalg",
            "numerics.optimize",
            "numerics.optimize.polynomial",
            "numerics.tensor",
            "numerics.approximation",
            "numerics.pde",
            "numerics.geometry",
            "numerics.lie",
            "numerics.spectral",
            "numerics.matrix_equations",
            "numerics.integral_equations",
            "numerics.sets",
            "numerics.topology",
            "numerics.fractional",
            "numerics.transforms",
            "numerics.verified",
        ),
    ),
    (
        "Dynamics",
        "Long-time behaviour of differential equations and maps: Lyapunov "
        "exponents, periodic orbits, continuation and bifurcations, invariant "
        "manifolds and transport, stability proofs, integration that keeps the "
        "structure of a mechanical system, optimal control, and systems driven "
        "by noise.",
        (
            "dynamics",
            "dynamics.geometric",
            "dynamics.control",
            "dynamics.stochastic",
            "dynamics.operators",
            "dynamics.reduction",
            "dynamics.reachability",
            "dynamics.symmetry",
        ),
    ),
    (
        "Probability and statistics",
        "Exact finite probability, distribution families, descriptive and "
        "test statistics, multivariate laws, stochastic processes, "
        "information measures, estimation and Bayesian computation, time "
        "series, causal effects, conformal prediction, and generative models.",
        (
            "stats.probability",
            "stats.distributions",
            "stats.descriptive",
            "stats.multivariate",
            "stats.processes",
            "stats.information",
            "stats.directional",
            "stats.inference",
            "stats.timeseries",
            "stats.causal",
            "stats.conformal",
            "stats.generative",
        ),
    ),
    (
        "Uncertainty quantification",
        "The central probabilistic model, uncertainty taxonomy, sampling "
        "designs, Monte Carlo, propagation, sensitivity, surrogates, and "
        "model validation.",
        (
            "uq",
            "uq.modeling",
            "uq.sampling",
            "uq.monte_carlo",
            "uq.propagation",
            "uq.sensitivity",
            "uq.surrogates",
            "uq.validation",
        ),
    ),
    (
        "Inverse problems",
        "Calibration and identification, filtering, and data assimilation.",
        ("inverse", "inverse.filtering", "inverse.assimilation"),
    ),
    (
        "Measurement science",
        "Physical measurement (calibration lines, uncertainty budgets, "
        "traceability, records) and the design of experiments.",
        ("measurement", "measurement.design"),
    ),
    (
        "Engineering",
        "Structural and system reliability, risk measures and extremes, "
        "life-cycle cost, and rocket propulsion models with uncertainty.",
        (
            "engineering.reliability",
            "engineering.systems",
            "engineering.risk",
            "engineering.cost",
            "engineering.aerospace",
        ),
    ),
    (
        "Method development",
        "Estimator combinators, certification checks, pre-specified "
        "simulation studies, and candidate selection.",
        ("methodlab",),
    ),
    (
        "Orchestration and figures",
        "The `UQStudy` workflow and the themed figure library.",
        ("workflow", "visualization"),
    ),
)
"""Sections of the reference; each entry is a package area of
``uncertis.core.stability.PACKAGE_STABILITY`` (ADR-0452)."""


def _kind(value: object) -> str:
    """Return a short kind label for a public object.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    if inspect.isclass(value):
        return "class"
    if inspect.isfunction(value) or inspect.isbuiltin(value):
        return "function"
    if isinstance(value, ModuleType):
        return "module"
    return "constant"


def _summary(value: object) -> str:
    """Return the first docstring line of a class or function, else ``""``.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    if not (inspect.isclass(value) or inspect.isroutine(value)):
        return ""
    doc = inspect.getdoc(value) or ""
    first = doc.strip().splitlines()[0] if doc.strip() else ""
    return first.replace("|", "\\|")


def _module_labels(dotted: str, label: str) -> dict[str, str]:
    """Return labels of exported names defined in a differently labelled module.

    A module listed in ``MODULE_STABILITY`` can carry a label other than its
    package's; the names it exports through the package ``__all__`` are
    returned with that label. A module that defines its own ``__all__``
    contributes the names listed there; a module without one contributes
    every exported class or function whose ``__module__`` is the module (or a
    module below it).

    References:
        Project documentation tooling. No equation is evaluated.

    """
    from uncertis.core.stability import MODULE_STABILITY

    own = dotted.removeprefix("uncertis.")
    package = importlib.import_module(dotted)
    exported = list(getattr(package, "__all__", ()))
    found: dict[str, str] = {}
    for module_name, module_label in MODULE_STABILITY.items():
        if module_label == label or not module_name.startswith(own + "."):
            continue
        module = importlib.import_module(f"uncertis.{module_name}")
        for item in getattr(module, "__all__", ()):
            found[item] = module_label
        full = f"uncertis.{module_name}"
        for item in exported:
            value = getattr(package, item, None)
            if not (inspect.isclass(value) or inspect.isroutine(value)):
                continue
            origin = getattr(value, "__module__", None)
            if isinstance(origin, str) and (
                origin == full or origin.startswith(full + ".")
            ):
                found[item] = module_label
    return found


def _public_modules(name: str) -> list[ModuleType]:
    """Return an area package and its public subpackages that define ``__all__``.

    Subpackages are searched recursively; a subpackage that is itself an area
    is left to its own entry.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    from uncertis.core.stability import PACKAGE_STABILITY

    package = importlib.import_module(f"uncertis.{name}")
    found = [package]

    def visit(parent: ModuleType) -> None:
        for info in sorted(pkgutil.iter_modules(parent.__path__), key=lambda m: m.name):
            if not info.ispkg or info.name.startswith("_"):
                continue
            dotted = f"{parent.__name__}.{info.name}"
            if dotted.removeprefix("uncertis.") in PACKAGE_STABILITY:
                continue
            child = importlib.import_module(dotted)
            if getattr(child, "__all__", None):
                found.append(child)
            visit(child)

    visit(package)
    return found


def areas() -> list[str]:
    """Return the package areas in reference order, checked against the labels.

    Raises:
        ValueError: If an area of ``PACKAGE_STABILITY`` is missing from, or
            listed twice in, ``GROUPS``, or ``GROUPS`` names an unknown area.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    from uncertis.core.stability import PACKAGE_STABILITY

    grouped = [name for _, _, names in GROUPS for name in names]
    if sorted(grouped) != sorted(PACKAGE_STABILITY):
        missing = sorted(set(PACKAGE_STABILITY) - set(grouped))
        extra = sorted(set(grouped) - set(PACKAGE_STABILITY))
        twice = sorted({n for n in grouped if grouped.count(n) > 1})
        raise ValueError(
            f"GROUPS out of date: missing {missing}, unknown {extra}, "
            f"listed twice {twice}"
        )
    return grouped


def _anchor(text: str) -> str:
    """Return the GitHub heading anchor for ``text``.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    kept = "".join(c for c in text.lower() if c.isalnum() or c in " -_")
    return kept.replace(" ", "-")


def render() -> str:
    """Return the Markdown API reference for the installed ``uncertis``.

    Raises:
        ValueError: If ``GROUPS`` and the package areas disagree (see
            :func:`areas`).

    References:
        Project documentation tooling. No equation is evaluated.

    """
    from uncertis.core.stability import PACKAGE_STABILITY

    grouped = areas()
    total = 0
    sections: list[str] = []
    for title, blurb, names in GROUPS:
        sections.append(f"## {title}\n\n{blurb}\n")
        for name in names:
            for module in _public_modules(name):
                exported = sorted(module.__all__, key=str.lower)
                total += len(exported)
                dotted = module.__name__
                label = PACKAGE_STABILITY[name]
                sections.append(f"### `{dotted}` · {label}\n")
                doc = (module.__doc__ or "").strip().splitlines()
                if doc:
                    sections.append(f"{doc[0]}\n")
                sections.append("| Name | Kind | Summary |\n|---|---|---|")
                overrides = _module_labels(dotted, label)
                for item in exported:
                    value = getattr(module, item)
                    summary = _summary(value)
                    if item in overrides:
                        summary = f"*{overrides[item]}.* {summary}".rstrip()
                    row = f"| `{item}` | {_kind(value)} | {summary} |"
                    sections.append(row)
                sections.append("")
    contents = "\n".join(f"- [{title}](#{_anchor(title)})" for title, _, _ in GROUPS)
    header = (
        "# API reference\n\n"
        "Generated by `tools/generate_api_reference.py` from each package's "
        f"`__all__`; {total} public names in {len(grouped)} package areas. Each "
        "entry shows the first line of the docstring; the full docstring "
        "states arguments, equations (`EQ-*`, see "
        "[equation-registry.md](equation-registry.md)) and references "
        "(`REF-*`, see [references.md](references.md)). Each package heading "
        "carries the stability label of its area (ADR-0048): *stable* changes "
        "only after a deprecation period, *provisional* may still change but is "
        "deprecated first where practical, *experimental* may change in any "
        "release.\n\n"
        f"{contents}\n"
    )
    return header + "\n" + "\n".join(sections).rstrip() + "\n"


def main() -> None:
    """Write ``docs/api-reference.md`` next to this script's repository.

    References:
        Project documentation tooling. No equation is evaluated.

    """
    target = Path(__file__).resolve().parents[1] / "docs" / "api-reference.md"
    target.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {target}")


if __name__ == "__main__":
    sys.exit(main())
