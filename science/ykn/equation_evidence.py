"""Read equation-specific evidence directly from a function body."""

from __future__ import annotations

import ast
import re

INLINE_EXPRESSION = re.compile(r"``([^`\n]+)``")
MATH_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.MatMult, ast.Pow, ast.Mod)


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
    unvisited: list[ast.AST] = list(body)
    while unvisited:
        node = unvisited.pop()
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            continue
        if isinstance(node, ast.BinOp | ast.Call) and ast.dump(node) in formulas:
            lines.add(node.lineno)
        unvisited.extend(ast.iter_child_nodes(node))
    return tuple(sorted(lines))
