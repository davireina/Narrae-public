"""Limite de tamanho das docstrings: nenhuma passa de `MAX_LINES` linhas."""

import ast
from pathlib import Path

import pytest

MAX_LINES = 30
ROOT = Path(__file__).resolve().parent.parent
FILES = sorted(
    p
    for pasta in ("src", "scripts", "tests")
    for p in (ROOT / pasta).rglob("*.py")
    if "__pycache__" not in p.parts
)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_docstrings_stay_within_the_line_limit(path):
    too_long = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            doc = ast.get_docstring(node)
            if doc and len(doc.splitlines()) > MAX_LINES:
                too_long.append((getattr(node, "name", "<módulo>"), len(doc.splitlines())))
    assert not too_long, f"docstrings acima de {MAX_LINES} linhas: {too_long}"
