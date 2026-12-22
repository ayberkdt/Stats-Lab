"""Index the source declarations and documented citations of Python definitions."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

if __package__:
    from .call_graph import CallGraph
else:
    from call_graph import CallGraph

CITATION = re.compile(r"\[((?:EQ|REF)-[A-Z0-9-]+)(?:,\s+([^\[\]]+))?\]")
REFERENCE_HEADING = re.compile(r"(?m)^## (REF-[A-Z0-9-]+)[ \t]*$")
DECORATORS = {"equation", "infrastructure", "scientific_method", "source"}
Definition = ast.FunctionDef | ast.AsyncFunctionDef
#: Review states of a locator that was found in a copy of the work.
CHECKED = frozenset({"locator_checked", "equation_read", "mapping_reviewed"})
_PAGES = re.compile(r"\bpp?\.\s*[\d\s,\u2013-]+")
_ARXIV = re.compile(r"arXiv:\S+|\barXiv v\d+")
_NUMBER = re.compile(r"\b(?:[A-Z]\.)?\d+(?:\.\d+)*")


def documented_citations(text: str) -> dict[str, list[str | None]]:
    """Return registry IDs and any locations written next to them."""
    citations: dict[str, list[str | None]] = {}
    for match in CITATION.finditer(text):
        key, where = match.groups()
        locator = " ".join(where.split()) if where else None
        locations = citations.setdefault(key, [])
        if locator not in locations:
            locations.append(locator)
    return citations


def locator_numbers(locator: str) -> set[str]:
    """Return the chapter, section, equation and theorem numbers of a locator.

    Page numbers and arXiv identifiers are left out: they count something else.
    """
    return set(_NUMBER.findall(_PAGES.sub(" ", _ARXIV.sub(" ", locator))))


def locators_agree(written: str, checked: str) -> bool:
    """Return whether two locators of one work can name the same place.

    They agree when one number of each is equal to, or a subdivision of, a
    number of the other (``Chapter 2`` and ``Section 2.4``). A locator without
    any number, such as a title, cannot be compared and counts as agreeing.
    """
    left, right = locator_numbers(written), locator_numbers(checked)
    if not left or not right:
        return True
    return any(
        a == b or a.startswith(b + ".") or b.startswith(a + ".")
        for a in left
        for b in right
    )


def contradicting_locators(
    definitions: dict[str, list[dict[str, Any]]],
) -> list[dict[str, str]]:
    """List docstring locators that no checked declaration of the work supports.

    A docstring is what ``help()`` shows, and ``@source`` holds the locator that
    was looked up in the work. When a review moves the latter and the former
    stays, readers are sent to the wrong section.
    """
    found = []
    for symbol, records in sorted(definitions.items()):
        for record in records:
            checked: dict[str, list[str]] = {}
            for declaration in record["declarations"]:
                kwargs = declaration["kwargs"]
                if declaration["decorator"] == "source" and (
                    kwargs.get("review") in CHECKED
                ):
                    key = declaration["args"][0]
                    checked.setdefault(key, []).append(kwargs["where"])
            for key, places in checked.items():
                for written in record["documented_citations"].get(key, ()):
                    if written and not any(locators_agree(written, p) for p in places):
                        found.append(
                            {
                                "symbol": symbol,
                                "reference": key,
                                "docstring": written,
                                "checked": "; ".join(places),
                            }
                        )
    return found


def decorator_aliases(tree: ast.Module) -> dict[str, str]:
    """Resolve the package's direct metadata imports without importing any code."""
    return {
        alias.asname or alias.name: alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "uncertis._scimeta"
        for alias in node.names
        if alias.name in DECORATORS
    }


def _declarations(node: Definition, aliases: dict[str, str]) -> list[dict[str, Any]]:
    entries = []
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call) or not isinstance(
            decorator.func, ast.Name
        ):
            continue
        kind = aliases.get(decorator.func.id)
        if kind is not None:
            entries.append(
                {
                    "decorator": kind,
                    "args": [ast.literal_eval(value) for value in decorator.args],
                    "kwargs": {
                        keyword.arg: ast.literal_eval(keyword.value)
                        for keyword in decorator.keywords
                    },
                }
            )
    return entries


def _role(node: Definition) -> str:
    decorators = {ast.unparse(decorator) for decorator in node.decorator_list}
    for decorator in decorators:
        if decorator in {"overload", "typing.overload"}:
            return "overload"
        if decorator in {
            "property",
            "builtins.property",
            "cached_property",
            "functools.cached_property",
        }:
            return "getter"
        if decorator.startswith(f"{node.name}."):
            return decorator.rsplit(".", 1)[1]
    return "definition"


class _Definitions(ast.NodeVisitor):
    def __init__(self, tree: ast.Module, path: Path, module: str) -> None:
        self.path = path.as_posix()
        self.scope = [module]
        self.aliases = decorator_aliases(tree)
        self.records: dict[str, list[dict[str, Any]]] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Include the containing class in each method's qualified name."""
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: Definition) -> None:
        """Collect source declarations and citations from this exact definition."""
        symbol = ".".join([*self.scope, node.name])
        self.records.setdefault(symbol, []).append(
            {
                "path": self.path,
                "line": node.lineno,
                "role": _role(node),
                "declarations": _declarations(node, self.aliases),
                "documented_citations": documented_citations(
                    ast.get_docstring(node) or ""
                ),
            }
        )
        self.scope.extend((node.name, "<locals>"))
        self.generic_visit(node)
        del self.scope[-2:]

    visit_AsyncFunctionDef = visit_FunctionDef


def attribution_index(
    root: Path,
    source: Path,
    equations: dict[str, dict[str, object]],
    *,
    calls: CallGraph | None = None,
) -> dict[str, Any]:
    """Build a reproducible index of source definitions and registry locations."""
    bibliography = Path("docs/references.md")
    content = (root / bibliography).read_text(encoding="utf-8")
    references = {}
    headings = list(REFERENCE_HEADING.finditer(content))
    ends = [*(match.start() for match in headings[1:]), len(content)]
    for match, end in zip(headings, ends, strict=True):
        key = match[1]
        if key in references:
            raise ValueError(f"duplicate bibliography heading: {key}")
        references[key] = {
            "path": bibliography.as_posix(),
            "line": content.count("\n", 0, match.start()) + 1,
            "anchor": key.lower(),
            "entry": content[match.end() : end].strip(),
        }

    definitions = {}
    for path in sorted((root / source / "uncertis").rglob("*.py")):
        relative = path.relative_to(root / source)
        module = ".".join(relative.with_suffix("").parts).removesuffix(".__init__")
        tree = ast.parse(path.read_bytes(), filename=str(path))
        visitor = _Definitions(tree, source / relative, module)
        visitor.visit(tree)
        if calls is not None:
            package = (
                module if relative.stem == "__init__" else module.rpartition(".")[0]
            )
            calls.collect(tree, module, package)
        for symbol, records in visitor.records.items():
            for record in records:
                keys = set(record["documented_citations"])
                for declaration in record["declarations"]:
                    if declaration["decorator"] in {"equation", "source"}:
                        keys.add(declaration["args"][0])
                if not keys:
                    raise ValueError(
                        f"missing attribution: {symbol} at {record['line']}"
                    )
                for key in sorted(keys):
                    if key not in references and key not in equations:
                        raise ValueError(f"unregistered citation {key}: {symbol}")
            definitions.setdefault(symbol, []).extend(records)
    return {
        "schema_version": "1.0",
        "definitions": definitions,
        "references": references,
    }
