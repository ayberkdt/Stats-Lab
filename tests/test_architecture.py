"""Static tests for package dependency direction and acyclicity."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

SOURCE_ROOT = Path(__file__).parents[1] / "src" / "uncertis"
LAYER = {
    "uncertis": 0,
    "uncertis.foundations": 0,
    "uncertis.numerics": 0,
    "uncertis.linalg": 0,
    "uncertis.optimization": 1,
    "uncertis.sampling": 1,
    "uncertis.probability": 1,
    "uncertis.statistics": 1,
    "uncertis.distributions": 1,
    "uncertis.inference": 2,
    "uncertis.multivariate": 2,
    "uncertis.uq": 2,
    "uncertis.processes": 2,
    "uncertis.information": 2,
    "uncertis.monte_carlo": 3,
    "uncertis.modeling": 3,
    "uncertis.propagation": 4,
    "uncertis.inverse": 4,
    "uncertis.design": 5,
    "uncertis.reliability": 5,
    "uncertis.sensitivity": 5,
    "uncertis.validation": 5,
    "uncertis.measurement": 5,
    "uncertis.risk": 6,
    "uncertis.systems": 6,
    "uncertis.cost": 6,
    "uncertis.surrogates": 5,
    "uncertis.filtering": 6,
    "uncertis.data_assimilation": 6,
    "uncertis.conformal": 6,
    "uncertis.causal": 3,
    "uncertis.generative": 3,
    "uncertis.workflow": 7,
    "uncertis.timeseries": 7,
    "uncertis.methodlab": 7,
    "uncertis.aerospace": 7,
    "uncertis.visualization": 9,
}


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
                imports.add(node.module)
    return imports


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

