#!/usr/bin/env python3
"""Fail closed on undefined Python names (F821) across askPDF runtime packages."""

from __future__ import annotations

import argparse
import ast
import builtins
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

DEFAULT_PACKAGES = (
    "langgraph_runtime",
    "rag_service",
    "runtime_protocol",
    "hermes_runtime",
    "browser_capture",
)


def _iter_python_files(roots: Iterable[Path]) -> Iterator[Path]:
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if any(part.startswith(".") for part in path.parts):
                continue
            yield path


class _PyflakesCollector:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def unexpectedError(self, filename: str, msg: str) -> None:
        self.messages.append(f"{filename}: {msg}")

    def syntaxError(self, filename: str, msg: str, lineno: int, offset: int, text: str) -> None:
        self.messages.append(f"{filename}:{lineno}: {msg}")

    def flake(self, message) -> None:
        if type(message).__name__ != "UndefinedName":
            return
        self.messages.append(f"{message.filename}:{message.lineno}: {message}")


def _pyflakes_check(paths: list[Path]) -> list[str] | None:
    try:
        import pyflakes.api
    except ImportError:
        return None
    findings: list[str] = []
    for path in paths:
        collector = _PyflakesCollector()
        pyflakes.api.checkPath(str(path), collector)
        findings.extend(collector.messages)
    return findings


def _ruff_check(paths: list[Path]) -> list[str] | None:
    ruff = shutil.which("ruff")
    if not ruff:
        return None
    command = [ruff, "check", "--select", "F821", *[str(path) for path in paths]]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode == 0:
        return []
    return [line for line in completed.stdout.splitlines() if line.strip()]


@dataclass
class _Scope:
    parent: _Scope | None
    names: set[str] = field(default_factory=set)
    global_names: set[str] = field(default_factory=set)
    nonlocal_names: set[str] = field(default_factory=set)

    def define(self, name: str) -> None:
        self.names.add(name)

    def resolve(self, name: str) -> bool:
        if name in self.global_names or name in self.nonlocal_names:
            return True
        if name in self.names:
            return True
        if self.parent is not None:
            return self.parent.resolve(name)
        return False


class _UndefinedNameVisitor(ast.NodeVisitor):
    """Stdlib fallback when pyflakes/ruff are unavailable."""

    def __init__(self) -> None:
        self.scope = _Scope(parent=None)
        self.issues: list[tuple[int, str]] = []

    def _define(self, name: str | None) -> None:
        if name:
            self.scope.define(name)

    def _prescan_block(self, statements: list[ast.stmt]) -> None:
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self._define(stmt.name)

    def _check_load(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not self.scope.resolve(node.id):
            self.issues.append((node.lineno, node.id))

    def visit_Global(self, node: ast.Global) -> None:
        for name in node.names:
            self.scope.global_names.add(name)
            if self.scope.parent is not None:
                self.scope.parent.define(name)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        for name in node.names:
            self.scope.nonlocal_names.add(name)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._define(node.id)
        elif isinstance(node.ctx, ast.Del):
            self.scope.names.discard(node.id)
        else:
            self._check_load(node)

    def visit_Module(self, node: ast.Module) -> None:
        self._prescan_block(node.body)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        parent = self.scope
        self.scope = _Scope(parent=parent)
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            self._define(arg.arg)
        if node.args.vararg:
            self._define(node.args.vararg.arg)
        if node.args.kwarg:
            self._define(node.args.kwarg.arg)
        self._prescan_block(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self.scope = parent

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._define(node.name)
        parent = self.scope
        self.scope = _Scope(parent=parent)
        self._prescan_block(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self.scope = parent

    def visit_DictComp(self, node: ast.DictComp) -> None:
        parent = self.scope
        self.scope = _Scope(parent=parent)
        for gen in node.generators:
            self.visit(gen.iter)
            self._visit_assignment_target(gen.target)
            for if_clause in gen.ifs:
                self.visit(if_clause)
        self.visit(node.key)
        self.visit(node.value)
        self.scope = parent

    def _visit_comprehension(self, generators: list[ast.comprehension], elt: ast.AST) -> None:
        parent = self.scope
        self.scope = _Scope(parent=parent)
        for gen in generators:
            self.visit(gen.iter)
            self._visit_assignment_target(gen.target)
            for if_clause in gen.ifs:
                self.visit(if_clause)
        self.visit(elt)
        self.scope = parent

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, node.elt)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, node.elt)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, node.elt)

    def _visit_assignment_target(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self._define(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._visit_assignment_target(elt)
        elif isinstance(target, ast.Starred):
            self._visit_assignment_target(target.value)
        else:
            self.visit(target)


def _stdlib_check(paths: list[Path]) -> list[str]:
    findings: list[str] = []
    builtin_names = set(dir(builtins))
    for path in paths:
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            findings.append(f"{path}:{exc.lineno}: syntax error: {exc.msg}")
            continue
        visitor = _UndefinedNameVisitor()
        for name in builtin_names:
            visitor.scope.define(name)
        visitor.visit(tree)
        for lineno, name in visitor.issues:
            findings.append(f"{path}:{lineno}: undefined name {name!r}")
    return findings


def check_packages(repo_root: Path, package_names: Iterable[str]) -> list[str]:
    roots = [repo_root / name for name in package_names]
    paths = list(_iter_python_files(roots))
    findings = _pyflakes_check(paths)
    if findings is not None:
        return findings
    findings = _ruff_check(paths)
    if findings is not None:
        return findings
    return _stdlib_check(paths)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("packages", nargs="*", default=list(DEFAULT_PACKAGES))
    args = parser.parse_args(argv)
    findings = check_packages(args.repo_root, args.packages)
    if findings:
        print("Undefined-name check failed:", file=sys.stderr)
        for line in findings:
            print(line, file=sys.stderr)
        return 1
    print(f"Undefined-name check passed ({len(args.packages)} packages).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())