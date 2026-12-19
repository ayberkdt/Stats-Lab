"""Read equation-specific evidence directly from a function body."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterator

INLINE_EXPRESSION = re.compile(r"``([^`\n]+)``")
MATH_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.MatMult, ast.Pow, ast.Mod)
RESULT_OPERATORS = (ast.Mult, ast.Div, ast.MatMult, ast.Pow)


def _body_nodes(body: list[ast.stmt]) -> Iterator[ast.AST]:
    unvisited: list[ast.AST] = list(reversed(body))
    while unvisited:
        node = unvisited.pop()
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            continue
        yield node
        unvisited.extend(reversed(list(ast.iter_child_nodes(node))))


def documented_formula_lines(body: list[ast.stmt], docstring: str) -> tuple[int, ...]:
    """Find nontrivial docstring formulas reproduced in the executable body."""
    formulas = set()
    for match in INLINE_EXPRESSION.finditer(docstring):
        expression = match[1].strip()
        # An inline formula can name its result with a simple assignment.
        expression = re.sub(r"^[A-Za-z_]\w*\s*=\s*(?!=)", "", expression)
        try:
            node = ast.parse(expression, mode="eval").body
        except SyntaxError:
            continue
        operations = list(ast.walk(node))
        if sum(isinstance(item, ast.BinOp | ast.Call) for item in operations) < 2:
            continue
        if isinstance(node, ast.BinOp | ast.Call) and any(
            isinstance(item, MATH_OPERATORS) for item in operations
        ):
            formulas.add(ast.dump(node))
    if not formulas:
        return ()

    lines = set()
    for node in _body_nodes(body):
        if isinstance(node, ast.BinOp | ast.Call) and ast.dump(node) in formulas:
            lines.add(node.lineno)
    return tuple(sorted(lines))


def arithmetic_result_lines(body: list[ast.stmt]) -> tuple[int, ...]:
    """Find arithmetic in returned values or unreassigned locals they contain."""
    assigned: dict[str, list[ast.expr | None]] = defaultdict(list)
    results = []
    for node in _body_nodes(body):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned[target.id].append(node.value)
        elif isinstance(node, ast.AnnAssign | ast.AugAssign) and isinstance(
            node.target, ast.Name
        ):
            assigned[node.target.id].append(
                node.value if isinstance(node, ast.AnnAssign) else None
            )
        elif isinstance(node, ast.Return) and node.value is not None:
            results.append(node.value)
    lines = set()
    visited = set()
    while results:
        node = results.pop()
        if isinstance(node, ast.Name) and node.id not in visited:
            visited.add(node.id)
            bindings = assigned.get(node.id, ())
            if len(bindings) == 1 and bindings[0] is not None:
                results.append(bindings[0])
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, RESULT_OPERATORS):
                lines.add(node.lineno)
            results.extend((node.left, node.right))
        elif isinstance(node, ast.Tuple | ast.List):
            results.extend(node.elts)
        elif isinstance(node, ast.IfExp):
            results.extend((node.body, node.orelse))
    return tuple(sorted(lines))
