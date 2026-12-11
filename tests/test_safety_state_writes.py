"""Source scan: only methods of SafetyFSM (in src/vaani/safety/fsm.py) write ``_state``.

HUMAN-OWNED TEST FILE. Do not weaken.

Uses the Python AST (not text search), so comments and strings are ignored. A "write" is:
an attribute assignment / augmented assignment / annotated assignment / deletion of
``<obj>._state``, a ``setattr``/``delattr``/``__setattr__``/``__delattr__`` call with the
literal name "_state", or a subscript store like ``obj.__dict__["_state"] = ...``.
The only allowed writer is ``self._state`` inside class ``SafetyFSM`` in fsm.py.

Limitation: a dynamically built name (e.g. ``setattr(fsm, "_st" + "ate", x)``) is not
detected. Code review must still check for that.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import NamedTuple

import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SCAN_DIRS: tuple[str, ...] = ("src", "scripts", "tests")
FSM_FILE: Path = REPO_ROOT / "src" / "vaani" / "safety" / "fsm.py"
ALLOWED_CLASS: str = "SafetyFSM"
ATTR: str = "_state"
SETTERS: frozenset[str] = frozenset({"setattr", "delattr", "__setattr__", "__delattr__"})


class Write(NamedTuple):
    """One detected write to ``_state``."""

    path: str
    line: int
    enclosing_class: str | None
    via_self: bool


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def find_state_writes(source: str, path: str) -> list[Write]:
    """Return every write to ``_state`` in ``source`` with its enclosing class.

    Args:
        source: Python source code.
        path: File name used in the results.
    """
    writes: list[Write] = []

    def visit(node: ast.AST, cls: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if (
                isinstance(child, ast.Attribute)
                and child.attr == ATTR
                and isinstance(child.ctx, (ast.Store, ast.Del))
            ):
                via_self = isinstance(child.value, ast.Name) and child.value.id == "self"
                writes.append(Write(path, child.lineno, cls, via_self))
            elif (
                isinstance(child, ast.Subscript)
                and isinstance(child.ctx, (ast.Store, ast.Del))
                and isinstance(child.slice, ast.Constant)
                and child.slice.value == ATTR
            ):
                writes.append(Write(path, child.lineno, cls, False))
            elif (
                isinstance(child, ast.Call)
                and _call_name(child) in SETTERS
                and any(isinstance(a, ast.Constant) and a.value == ATTR for a in child.args)
            ):
                writes.append(Write(path, child.lineno, cls, False))
            visit(child, child.name if isinstance(child, ast.ClassDef) else cls)

    visit(ast.parse(source, filename=path), None)
    return writes


def is_allowed(write: Write, path: Path) -> bool:
    """Only ``self._state`` inside class SafetyFSM in fsm.py is allowed."""
    return path.resolve() == FSM_FILE.resolve() and write.enclosing_class == ALLOWED_CLASS and write.via_self


def _python_files() -> list[Path]:
    files: list[Path] = []
    for name in SCAN_DIRS:
        files.extend(sorted((REPO_ROOT / name).rglob("*.py")))
    return files


def test_only_safety_fsm_writes_state() -> None:
    violations: list[str] = []
    allowed_found = 0
    for path in _python_files():
        for write in find_state_writes(path.read_text(encoding="utf-8"), str(path)):
            if is_allowed(write, path):
                allowed_found += 1
            else:
                rel = path.relative_to(REPO_ROOT)
                violations.append(f"{rel}:{write.line} (class {write.enclosing_class})")
    assert not violations, "only SafetyFSM may write _state; found writes at: " + ", ".join(violations)
    assert allowed_found > 0, "scanner found no writes in SafetyFSM itself: the scan is broken"


# --- the scanner must be able to fail (self-test on synthetic code) -------------------


@pytest.mark.parametrize(
    "source",
    [
        "fsm._state = 0",
        "fsm._state += 1",
        "del fsm._state",
        "a, fsm._state = 1, 2",
        "setattr(fsm, '_state', 0)",
        "object.__setattr__(fsm, '_state', 0)",
        "fsm.__dict__['_state'] = 0",
        "vars(fsm)['_state'] = 0",
        "class Engine:\n    def f(self):\n        self._state = 0",
        "class SafetyFSM:\n    def f(self, other):\n        other._state = 0",
    ],
)
def test_scanner_detects_forbidden_writes(source: str) -> None:
    writes = find_state_writes(source, str(FSM_FILE))
    assert writes, f"scanner missed: {source!r}"
    assert not all(is_allowed(w, FSM_FILE) for w in writes)


def test_scanner_allows_self_write_in_safety_fsm_only() -> None:
    source = "class SafetyFSM:\n    def f(self):\n        self._state = 1"
    (write,) = find_state_writes(source, str(FSM_FILE))
    assert is_allowed(write, FSM_FILE)
    assert not is_allowed(write, REPO_ROOT / "src" / "vaani" / "streaming" / "engine.py")


def test_scanner_ignores_reads_comments_and_strings() -> None:
    source = "x = fsm._state\n# fsm._state = 1\ns = 'fsm._state = 1'\nif fsm._state == 2: pass"
    assert find_state_writes(source, "x.py") == []
