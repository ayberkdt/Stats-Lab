"""The common solver status vocabulary, with a mapping rule and a source audit.

Document 01 of the mathematical-infrastructure specification fixes one list of
fourteen statuses for every solve, factorization, optimization and derivative
route. This module holds the list as constants and three small rules around
it:

``is_success``
    Only ``"converged"`` is a success. Every other status, an unknown string
    and a non-string are not.
``is_certified``
    ``"infeasible_certified"`` and ``"unbounded_certified"`` assert a proved
    conclusion (a checked certificate); ``"converged"`` does not, because a
    small residual is evidence of optimality, not a global error bound.
``map_external_status``
    Translates the status string of an external or legacy routine through a
    caller-supplied table. A name that is not in the table maps to
    ``"unsupported"``, never to success.

:func:`audit_status_strings` scans the library's own source (read only, by
syntax tree) for the string literals that result classes use as a ``status``
and lists those outside the vocabulary. The scan is a finding generator for
the ledger: nothing in an existing module is changed by it.

Assumptions:
    The vocabulary is a closed list of lower-case ASCII names compared
    exactly (no case folding, no stripping). The audit sees string literals in
    code only: a status built at run time, a status named in a docstring and a
    string passed through a variable are not seen.

Common pitfalls:
    - ``"converged"`` of a one-shot operation (a factorization, a product)
      means "completed with finite values"; it is not an optimality claim.
    - A table that maps an external name to a string outside the vocabulary is
      refused when the mapping is made (``ValueError``), because a typo in a
      table would otherwise escape as a status no caller handles.
    - The audit reports every literal found next to the name ``status``,
      including internal outcome labels of a solver that never reach a result;
      read the module and line before calling one a defect.

Experimental (unreleased; ADR-0432).

References:
    [REF-PYTHON-AST], [REF-PYTHON-DATAMODEL]. Document 01 of the
    mathematical-infrastructure specification (the list of statuses).

"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source

__all__ = [
    "BREAKDOWN",
    "BUDGET_EXHAUSTED",
    "CANCELLED",
    "CERTIFIED_STATUSES",
    "CONVERGED",
    "INFEASIBLE_CERTIFIED",
    "INVALID_STRUCTURE",
    "MAX_ITERATIONS",
    "NONDIFFERENTIABLE",
    "NONFINITE",
    "SINGULAR",
    "STAGNATION",
    "STATUSES",
    "SUCCESS_STATUSES",
    "SUSPECTED_INFEASIBLE",
    "UNBOUNDED_CERTIFIED",
    "UNSUPPORTED",
    "StatusAudit",
    "StatusOccurrence",
    "audit_status_strings",
    "is_certified",
    "is_status",
    "is_success",
    "map_external_status",
]

CONVERGED = "converged"
MAX_ITERATIONS = "max_iterations"
BUDGET_EXHAUSTED = "budget_exhausted"
STAGNATION = "stagnation"
BREAKDOWN = "breakdown"
NONFINITE = "nonfinite"
INVALID_STRUCTURE = "invalid_structure"
INFEASIBLE_CERTIFIED = "infeasible_certified"
UNBOUNDED_CERTIFIED = "unbounded_certified"
SUSPECTED_INFEASIBLE = "suspected_infeasible"
SINGULAR = "singular"
NONDIFFERENTIABLE = "nondifferentiable"
UNSUPPORTED = "unsupported"
CANCELLED = "cancelled"

STATUSES: tuple[str, ...] = (
    CONVERGED,
    MAX_ITERATIONS,
    BUDGET_EXHAUSTED,
    STAGNATION,
    BREAKDOWN,
    NONFINITE,
    INVALID_STRUCTURE,
    INFEASIBLE_CERTIFIED,
    UNBOUNDED_CERTIFIED,
    SUSPECTED_INFEASIBLE,
    SINGULAR,
    NONDIFFERENTIABLE,
    UNSUPPORTED,
    CANCELLED,
)
"""The fourteen statuses of document 01, in the order of the specification."""

SUCCESS_STATUSES: frozenset[str] = frozenset({CONVERGED})
"""The statuses that count as success: exactly ``"converged"``."""

CERTIFIED_STATUSES: frozenset[str] = frozenset(
    {INFEASIBLE_CERTIFIED, UNBOUNDED_CERTIFIED}
)
"""The statuses that assert a proved conclusion backed by a checked certificate."""

_VOCABULARY = frozenset(STATUSES)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
@_scientific_method("uncertis.is_status", operation="numerics.solver_status.classify")
def is_status(name: object) -> bool:
    """Tell whether ``name`` is one of the fourteen statuses.

    Args:
        name: Any object.

    Returns:
        ``True`` for a string equal to a status of :data:`STATUSES`; ``False``
        for every other string and for a non-string.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    return isinstance(name, str) and name in _VOCABULARY


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
@_scientific_method("uncertis.is_success", operation="numerics.solver_status.classify")
def is_success(status: object) -> bool:
    """Tell whether a status is a success.

    Args:
        status: Any object, normally a status string.

    Returns:
        ``True`` only for ``"converged"``. An unknown string, a status such as
        ``"max_iterations"`` or ``"suspected_infeasible"``, and a non-string
        are all ``False``: an unknown state never reads as success.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    return isinstance(status, str) and status in SUCCESS_STATUSES


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
@_scientific_method(
    "uncertis.is_certified", operation="numerics.solver_status.classify"
)
def is_certified(status: object) -> bool:
    """Tell whether a status asserts a proved conclusion.

    ``"infeasible_certified"`` and ``"unbounded_certified"`` are returned only
    with a certificate that was checked; ``"converged"`` is not certified,
    because a residual that meets a tolerance is not a global error bound, and
    ``"suspected_infeasible"`` is evidence only.

    Args:
        status: Any object, normally a status string.

    Returns:
        ``True`` for the two certified statuses, ``False`` otherwise.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    return isinstance(status, str) and status in CERTIFIED_STATUSES


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
@_scientific_method(
    "uncertis.map_external_status", operation="numerics.solver_status.map_external_name"
)
def map_external_status(name: object, table: Mapping[str, str]) -> str:
    """Translate an external status name into the common vocabulary.

    The table is the whole policy: only the names it lists are translated, and
    a name it does not list becomes ``"unsupported"``. Nothing is guessed from
    the spelling of the name.

    Args:
        name: The status name reported by the external routine. A non-string
            (``None``, a number, ``NaN``) is not in any table.
        table: Mapping from external name to a status of :data:`STATUSES`.

    Returns:
        The mapped status, or ``"unsupported"`` when ``name`` is not a key.

    Raises:
        TypeError: If ``table`` is not a mapping.
        ValueError: If a value of ``table`` is not in the vocabulary.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if not isinstance(table, Mapping):
        raise TypeError("table must be a mapping from external names to statuses")
    bad = sorted(
        (str(key), repr(value)) for key, value in table.items() if not is_status(value)
    )
    if bad:
        raise ValueError(
            "table values must be statuses of the common vocabulary; "
            f"offending entries (key, value): {bad}"
        )
    if not isinstance(name, str):
        return UNSUPPORTED
    return table.get(name, UNSUPPORTED)


@dataclass(frozen=True, slots=True)
class StatusOccurrence:
    """One string literal that the audit found in the position of a status.

    Attributes:
        module: Path of the source file relative to the scanned root, with
            forward slashes (``"numerics/linalg/gmres.py"``).
        line: Line number of the literal (1-based).
        value: The string literal.
        context: How the literal is used: ``"keyword"`` (``status="x"`` in a
            call), ``"assignment"`` (``status = "x"``, including a tuple
            target and both branches of a conditional), ``"comparison"``
            (``status == "x"`` or ``status in (...)``), ``"default"`` (a
            default value of a parameter or field called ``status``),
            ``"mapping"`` (a value of a table named like a status table) or
            ``"return"`` (a literal returned by a function called
            ``status``).

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """

    module: str
    line: int
    value: str
    context: str


@dataclass(frozen=True, slots=True)
class StatusAudit:
    """The result of :func:`audit_status_strings`.

    Attributes:
        scanned: Relative paths of the files that were parsed, sorted.
        occurrences: Every literal found, sorted by module and line.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """

    scanned: tuple[str, ...]
    occurrences: tuple[StatusOccurrence, ...]

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def strings_by_module(self) -> dict[str, tuple[str, ...]]:
        """Return, for each module with a hit, its distinct strings (sorted).

        Returns:
            A dictionary from module path to the sorted distinct literals.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        found: dict[str, set[str]] = {}
        for item in self.occurrences:
            found.setdefault(item.module, set()).add(item.value)
        return {
            module: tuple(sorted(values)) for module, values in sorted(found.items())
        }

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def outside_vocabulary(self) -> dict[str, tuple[str, ...]]:
        """Return the literals that are not statuses, with the modules using them.

        Returns:
            A dictionary from literal to the sorted modules that use it. The
            empty string is a literal like any other.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        found: dict[str, set[str]] = {}
        for item in self.occurrences:
            if item.value not in _VOCABULARY:
                found.setdefault(item.value, set()).add(item.module)
        return {value: tuple(sorted(mods)) for value, mods in sorted(found.items())}

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def vocabulary_not_used(self) -> tuple[str, ...]:
        """Return the statuses of the vocabulary that no scanned literal uses.

        Returns:
            The unused statuses, in the order of :data:`STATUSES`.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        used = {item.value for item in self.occurrences}
        return tuple(s for s in STATUSES if s not in used)


@_source(
    "REF-PYTHON-AST",
    where="Python 3.12 ast: ast.Attribute, ast.Name",
    review="locator_checked",
    relation="background",
)
def _is_status_name(node: ast.AST) -> bool:
    """Tell whether a node is the name ``status`` or an attribute ``.status``.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    if isinstance(node, ast.Name):
        return node.id == "status"
    return isinstance(node, ast.Attribute) and node.attr == "status"


@_source(
    "REF-PYTHON-AST",
    where="Python 3.12 ast: ast.Constant, ast.IfExp, ast.List, ast.Set, ast.Tuple",
    review="locator_checked",
    relation="background",
)
def _strings(node: ast.AST | None) -> list[ast.Constant]:
    """Collect string constants a value expression can take (both branches).

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    if node is None:
        return []
    if isinstance(node, ast.Constant):
        return [node] if isinstance(node.value, str) else []
    if isinstance(node, ast.IfExp):
        return _strings(node.body) + _strings(node.orelse)
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return [hit for element in node.elts for hit in _strings(element)]
    return []


@_source(
    "REF-PYTHON-AST",
    where="Python 3.12 ast: ast.Constant, ast.IfExp, ast.Tuple",
    review="locator_checked",
    relation="background",
)
def _paired(target: ast.AST, value: ast.AST) -> list[ast.Constant]:
    """Return the constants assigned to the name ``status`` by one assignment.

    Handles ``status = x``, ``a, status = u, v`` and the conditional forms
    ``a, status = (u, v) if c else (w, z)``.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    if _is_status_name(target):
        return _strings(value)
    if isinstance(target, ast.Tuple):
        branches = (
            [value.body, value.orelse] if isinstance(value, ast.IfExp) else [value]
        )
        hits: list[ast.Constant] = []
        for branch in branches:
            if isinstance(branch, ast.Tuple) and len(branch.elts) == len(target.elts):
                for sub_target, sub_value in zip(target.elts, branch.elts, strict=True):
                    hits += _paired(sub_target, sub_value)
        return hits
    return []


class _Collector(ast.NodeVisitor):
    """Walk one syntax tree and record the literals in the position of a status.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """

    @_source("REF-PYTHON-AST", where=None, relation="background")
    def __init__(self, module: str) -> None:
        """Start an empty collection for one module.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        self.module = module
        self.found: list[StatusOccurrence] = []

    @_source("REF-PYTHON-AST", where=None, relation="background")
    def _add(self, nodes: Iterable[ast.Constant], context: str) -> None:
        """Record constants with a context.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        for node in nodes:
            self.found.append(
                StatusOccurrence(self.module, node.lineno, str(node.value), context)
            )

    @_source(
        "REF-PYTHON-AST",
        where='Section "Expressions": ast.Call',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (docs.python.org).",
    )
    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        """Record ``status="x"`` keywords.

        References:
            [REF-PYTHON-AST, Section "Expressions": ast.Call]. No mathematical equation
            is evaluated.

        """
        for keyword in node.keywords:
            if keyword.arg == "status":
                self._add(_strings(keyword.value), "keyword")
        self.generic_visit(node)

    @_source(
        "REF-PYTHON-AST",
        where="Python 3.12 ast: ast.Dict, ast.Name",
        review="locator_checked",
        relation="background",
    )
    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        """Record assignments to ``status`` and status tables.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        for target in node.targets:
            self._add(_paired(target, node.value), "assignment")
            if (
                isinstance(target, ast.Name)
                and "status" in target.id.lower()
                and isinstance(node.value, ast.Dict)
            ):
                self._add(
                    [hit for v in node.value.values for hit in _strings(v)], "mapping"
                )
        self.generic_visit(node)

    @_source(
        "REF-PYTHON-AST",
        where="Python 3.12 ast: ast.Name",
        review="locator_checked",
        relation="background",
    )
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802
        """Record a field or variable ``status: str = "x"`` (a default).

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        if node.value is not None:
            context = "default" if isinstance(node.target, ast.Name) else "assignment"
            self._add(_paired(node.target, node.value), context)
        self.generic_visit(node)

    @_source(
        "REF-PYTHON-AST",
        where='Section "Expressions": ast.Compare',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (docs.python.org).",
    )
    def visit_Compare(self, node: ast.Compare) -> None:  # noqa: N802
        """Record ``status == "x"``, ``status != "x"`` and ``status in (...)``.

        References:
            [REF-PYTHON-AST, Section "Expressions": ast.Compare]. No mathematical
            equation is evaluated.

        """
        operands = [node.left, *node.comparators]
        if any(_is_status_name(item) for item in operands):
            for item in operands:
                if not _is_status_name(item):
                    self._add(_strings(item), "comparison")
        self.generic_visit(node)

    @_source(
        "REF-PYTHON-AST",
        where="Python 3.12 ast: ast.Return, ast.walk",
        review="locator_checked",
        relation="background",
    )
    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Record defaults named ``status`` and returns of a function ``status``.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        args = node.args
        positional = [*args.posonlyargs, *args.args]
        for arg, default in zip(
            positional[len(positional) - len(args.defaults) :],
            args.defaults,
            strict=True,
        ):
            if arg.arg == "status":
                self._add(_strings(default), "default")
        for arg, kw_default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
            if arg.arg == "status":
                self._add(_strings(kw_default), "default")
        if node.name == "status":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Return):
                    self._add(_strings(inner.value), "return")
        self.generic_visit(node)

    @_source(
        "REF-PYTHON-AST",
        where='Section "Function and class definitions": ast.FunctionDef',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (docs.python.org).",
    )
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        """Visit a function definition.

        References:
            [REF-PYTHON-AST, Section "Function and class definitions": ast.FunctionDef].
            No mathematical equation is evaluated.

        """
        self._function(node)

    @_source(
        "REF-PYTHON-AST",
        where='Section "Async and await": ast.AsyncFunctionDef',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (docs.python.org).",
    )
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        """Visit an asynchronous function definition.

        References:
            [REF-PYTHON-AST, Section "Async and await": ast.AsyncFunctionDef]. No
            mathematical equation is evaluated.

        """
        self._function(node)


@_source(
    "REF-PYTHON-AST",
    where="Python 3.12 ast: ast.parse",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.audit_status_strings", operation="workflow.status.audit_source_literals"
)
def audit_status_strings(
    root: str | Path | None = None,
    modules: Iterable[str] | None = None,
) -> StatusAudit:
    """List the status string literals that the library's source uses.

    The scan is read only: every file is parsed, none is imported or changed.
    It looks at ``status=`` keywords, assignments to a name or attribute
    ``status`` (also in a tuple target and in both branches of a conditional),
    comparisons with it, fields and parameters named ``status`` with a string
    default, tables whose name contains ``status``, and the literals returned
    by a function called ``status``.

    Args:
        root: Directory of the ``uncertis`` source tree. ``None`` uses the
            directory of the installed package.
        modules: Relative paths (forward slashes) of the files to scan, for
            example ``("numerics/linalg/gmres.py",)``. ``None`` scans every ``.py``
            file below ``root``.

    Returns:
        A :class:`StatusAudit`.

    Raises:
        FileNotFoundError: If ``root`` or a named module does not exist (a
            wheel without sources cannot be audited).

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    if not base.is_dir():
        raise FileNotFoundError(f"source root {str(base)!r} does not exist")
    if modules is None:
        paths = sorted(base.rglob("*.py"))
    else:
        paths = [base / name for name in sorted(set(modules))]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"modules not found: {missing}")
    found: list[StatusOccurrence] = []
    scanned: list[str] = []
    for path in paths:
        relative = path.relative_to(base).as_posix()
        scanned.append(relative)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        collector = _Collector(relative)
        collector.visit(tree)
        found.extend(collector.found)
    found.sort(key=lambda item: (item.module, item.line, item.value, item.context))
    return StatusAudit(tuple(scanned), tuple(found))
