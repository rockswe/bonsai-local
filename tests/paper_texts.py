"""Texts from the paper's code, read out of the harness-cg checkout without running any of it.

Tests use this to check that bonsai's copies are the paper's to the character. The checkout is
reference material kept beside the project and may be absent; `strings` then returns None and the
test is skipped.
"""

import ast
import os
import textwrap

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness-cg")


def strings(relative_path: str, names: list[str]) -> dict | None:
    """Module-level string values of a file in the checkout: literals, `a + b` of earlier names,
    `textwrap.dedent("...")` and `"sep".join([...])`."""
    path = os.path.join(HARNESS, relative_path)
    if not os.path.exists(path):
        return None
    found: dict[str, str] = {}

    def value(node) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return value(node.left) + value(node.right)
        if isinstance(node, ast.Name) and node.id in found:
            return found[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "dedent":
                return textwrap.dedent(value(node.args[0]))
            if node.func.attr == "join" and isinstance(node.args[0], ast.List):
                return value(node.func.value).join(value(item) for item in node.args[0].elts)
        raise ValueError("not a plain string")

    with open(path) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = value(node.value)
            except ValueError:
                pass
    return {name: found[name] for name in names}
