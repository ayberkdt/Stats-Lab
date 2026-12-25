"""Static tests for package dependency direction and acyclicity."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

SOURCE_ROOT = Path(__file__).parents[1] / "src" / "uncertis"
LAYER = {
    "uncertis": 0,
    "uncertis.core": 0,
    "uncertis.numerics": 0,
    "uncertis.numerics.linalg": 0,
    "uncertis.numerics.transforms": 0,
    "uncertis.numerics.verified": 0,
    "uncertis.numerics.tensor": 0,
    "uncertis.numerics.approximation": 0,
    "uncertis.numerics.pde": 0,
    "uncertis.numerics.geometry": 0,
    "uncertis.numerics.lie": 0,
    "uncertis.numerics.spectral": 0,
    "uncertis.numerics.matrix_equations": 0,
    "uncertis.numerics.integral_equations": 0,
    "uncertis.numerics.sets": 0,
    "uncertis.numerics.topology": 0,
    "uncertis.numerics.fractional": 0,
    "uncertis.numerics.optimize": 1,
    "uncertis.numerics.optimize.polynomial": 1,
    "uncertis.uq.sampling": 1,
    "uncertis.dynamics": 1,
    "uncertis.dynamics.geometric": 1,
    "uncertis.dynamics.control": 2,
    "uncertis.dynamics.stochastic": 2,
    "uncertis.dynamics.operators": 2,
    "uncertis.dynamics.reduction": 2,
    "uncertis.dynamics.reachability": 2,
    "uncertis.dynamics.symmetry": 2,
    "uncertis.stats.probability": 1,
    "uncertis.stats.descriptive": 1,
    "uncertis.stats.distributions": 1,
    "uncertis.stats.inference": 2,
    "uncertis.stats.multivariate": 2,
    "uncertis.uq": 2,
    "uncertis.stats.processes": 2,
    "uncertis.stats.information": 2,
    "uncertis.stats.directional": 2,
    "uncertis.uq.monte_carlo": 3,
    "uncertis.uq.modeling": 3,
    "uncertis.uq.propagation": 4,
    "uncertis.inverse": 4,
    "uncertis.measurement.design": 5,
    "uncertis.engineering.reliability": 5,
    "uncertis.uq.sensitivity": 5,
    "uncertis.uq.validation": 5,
    "uncertis.measurement": 5,
    "uncertis.engineering.risk": 6,
    "uncertis.engineering.systems": 6,
    "uncertis.engineering.cost": 6,
    "uncertis.uq.surrogates": 5,
    "uncertis.inverse.filtering": 6,
    "uncertis.inverse.assimilation": 6,
    "uncertis.stats.conformal": 6,
    "uncertis.stats.causal": 3,
    "uncertis.stats.generative": 3,
    "uncertis.workflow": 7,
    "uncertis.stats.timeseries": 7,
    "uncertis.methodlab": 7,
    "uncertis.engineering.aerospace": 7,
    "uncertis.visualization": 9,
}


# The areas that import each other. ``numerics.optimize.stochastic.sample_average``
# uses the running moments of ``stats.descriptive`` through a deferred import, and
# ``stats.descriptive`` uses ``brent_root``. Moving the running moments to layer 0
# would remove the cycle. No other one is allowed.
KNOWN_AREA_CYCLES = [
    [
        "uncertis.numerics.optimize",
        "uncertis.stats.descriptive",
        "uncertis.stats.distributions",
    ]
]


def module_name(path: Path) -> str:
    """Convert a package source path to its importable module name.

    Args:
        path: Python file below ``src/uncertis``.

    Returns:
        Fully qualified module or package name.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    relative = path.relative_to(SOURCE_ROOT.parent).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def imported_uncertis_modules(path: Path) -> set[str]:
    """Extract absolute ``uncertis`` import targets from one syntax tree.

    Args:
        path: Python source file to parse.

    Returns:
        A set of fully qualified import targets.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(
                alias.name
                for alias in node.names
                if alias.name.startswith("uncertis")
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("uncertis"):
                # ``from package import submodule`` depends on the submodule
                for alias in node.names:
                    target = f"{node.module}.{alias.name}"
                    if is_module(target):
                        imports.add(target)
                    else:
                        imports.add(node.module)
    return imports


def is_module(name: str) -> bool:
    """Tell whether a dotted name is a module or package below ``src``.

    Args:
        name: Fully qualified dotted name.

    Returns:
        True when a matching ``.py`` file or package directory exists.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    path = SOURCE_ROOT.parent.joinpath(*name.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def area(module: str) -> str:
    """Return the key of ``LAYER`` that owns a module.

    Args:
        module: Fully qualified ``uncertis`` module name.

    Returns:
        The longest matching package name.

    References:
        Project architecture policy. No mathematical equation is evaluated.

    """
    return max(
        (p for p in LAYER if module == p or module.startswith(f"{p}.")), key=len
    )


def reachable(graph: dict[str, set[str]], start: str) -> set[str]:
    """Return every node that a path of at least one edge from ``start`` meets.

    Args:
        graph: Successors of each node.
        start: First node.

    Returns:
        The reachable nodes; ``start`` itself only when it lies on a cycle.

    References:
        Project architecture policy. No mathematical equation is evaluated.

    """
    found: set[str] = set()
    waiting = list(graph.get(start, ()))
    while waiting:
        node = waiting.pop()
        if node not in found:
            found.add(node)
            waiting.extend(graph.get(node, ()))
    return found


def package_layer(module: str) -> int:
    """Return the declared layer for a module or its nearest package.

    Args:
        module: Fully qualified ``uncertis`` module name.

    Returns:
        Integer layer, where a larger value may depend on a smaller value.

    Raises:
        KeyError: If no architecture layer owns the module.

    References:
        Project architecture policy. No mathematical equation is evaluated.

    """
    candidates = sorted(LAYER, key=len, reverse=True)
    for package in candidates:
        if module == package or module.startswith(f"{package}."):
            return LAYER[package]
    raise KeyError(f"No architecture layer declared for {module}")


class ArchitectureTests(unittest.TestCase):
    """Reject upward dependencies and import cycles within the package."""

    def test_dependencies_point_downward(self) -> None:
        """Every internal import targets the same or a lower layer."""
        violations: list[str] = []
        for path in SOURCE_ROOT.rglob("*.py"):
            source = module_name(path)
            for target in imported_uncertis_modules(path):
                if package_layer(target) > package_layer(source):
                    violations.append(f"{source} -> {target}")
        self.assertEqual(violations, [], "Upward imports: " + ", ".join(violations))

    def test_package_areas_form_no_new_cycle(self) -> None:
        """Areas of one layer may use each other in one direction only.

        The module graph can be acyclic while two packages depend on each other
        through different modules. Deferred imports count.
        """
        graph: dict[str, set[str]] = {}
        for path in SOURCE_ROOT.rglob("*.py"):
            source = area(module_name(path))
            targets = {area(target) for target in imported_uncertis_modules(path)}
            graph.setdefault(source, set()).update(targets - {source})
        reach = {node: reachable(graph, node) for node in graph}
        cycles = {
            tuple(sorted(other for other in reach[node] if node in reach[other]))
            for node in graph
            if node in reach[node]
        }
        self.assertEqual(sorted(map(list, cycles)), KNOWN_AREA_CYCLES)

    def test_internal_import_graph_is_acyclic(self) -> None:
        """Depth-first traversal finds no cycle among repository modules."""
        paths = tuple(SOURCE_ROOT.rglob("*.py"))
        modules = {module_name(path) for path in paths}
        graph = {
            module_name(path): imported_uncertis_modules(path) & modules
            for path in paths
        }
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str, trail: tuple[str, ...]) -> None:
            """Visit one node and fail with the complete detected cycle."""
            if node in visiting:
                cycle_start = trail.index(node)
                cycle = trail[cycle_start:] + (node,)
                self.fail("Import cycle: " + " -> ".join(cycle))
            if node in visited:
                return
            visiting.add(node)
            for target in graph[node]:
                visit(target, trail + (node,))
            visiting.remove(node)
            visited.add(node)

        for module in graph:
            visit(module, ())


if __name__ == "__main__":
    unittest.main()

