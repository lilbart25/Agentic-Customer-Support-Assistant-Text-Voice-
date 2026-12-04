"""Structural proof: no unchecked message can reach the RAG agent or the tool agent.

The runtime half is tested elsewhere: CheckedMessage can't be built outside the guard
(test_input_guard), the router and every agent refuse anything that isn't exactly a
CheckedMessage (test_router, test_rag_agent, test_tool_agent, test_pipeline), and a guard
failure blocks (test_input_guard, test_pipeline).

This file is the static half. It reads the source with `ast` and checks the rules that
make those runtime checks sufficient:
1. Only src/pipeline.py imports the agent package, and nothing imports modules dynamically.
2. Only the input guard builds a CheckedMessage or touches the flag that allows it.
3. Every agent starts by refusing anything that isn't a CheckedMessage.
4. Agents are only reachable through the router: the pipeline only creates them to put
   them in the registry, and nothing but the router reads the registry.

"Runtime code" below means every .py file in the repo except tests/ and .venv/. Tests are
allowed to import agents directly to unit-test them.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = "src/guards/input_guard.py"
PIPELINE = "src/pipeline.py"
ROUTER = "src/router.py"


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def python_files(include_tests: bool = False) -> list[Path]:
    skip = {".venv", ".git", "__pycache__", ".pytest_cache"} | (set() if include_tests else {"tests"})
    return sorted(p for p in ROOT.rglob("*.py") if not skip & set(p.relative_to(ROOT).parts))


RUNTIME = python_files()
EVERYTHING = python_files(include_tests=True)


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def imported_modules(tree: ast.Module) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{alias.name}" for alias in node.names}  # from src import agents
    return found


def test_the_scan_sees_the_code():
    names = {rel(p) for p in RUNTIME}
    assert {PIPELINE, GUARD, ROUTER, "cli.py", "src/agents/rag_agent.py"} <= names
    assert not any(n.startswith("tests/") for n in names)


# --- 1. imports ---------------------------------------------------------------------------

def test_only_the_pipeline_imports_the_agents():
    offenders = []
    for path in RUNTIME:
        name = rel(path)
        if name == PIPELINE or name.startswith("src/agents/"):
            continue
        agent_imports = {m for m in imported_modules(parse(path)) if m == "src.agents" or m.startswith("src.agents.")}
        if agent_imports:
            offenders.append((name, sorted(agent_imports)))
    assert offenders == []


def test_no_dynamic_imports_in_runtime_code():
    offenders = []
    for path in RUNTIME:
        tree = parse(path)
        if "importlib" in imported_modules(tree):
            offenders.append(rel(path))
        offenders += [rel(path) for node in ast.walk(tree)
                      if isinstance(node, ast.Name) and node.id == "__import__"]
    assert offenders == []


# --- 2. only the guard mints a CheckedMessage ------------------------------------------------

def test_only_the_guard_touches_the_minting_flag():
    offenders = [rel(p) for p in EVERYTHING if rel(p) != GUARD
                 for node in ast.walk(parse(p))
                 if (isinstance(node, ast.Name) and node.id == "_minting")
                 or (isinstance(node, ast.Attribute) and node.attr == "_minting")
                 or (isinstance(node, ast.alias) and node.name == "_minting")]
    assert offenders == []


def _calls(tree: ast.Module):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


def _callee(call: ast.Call) -> str:
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def test_only_the_guard_constructs_a_checked_message():
    offenders = [rel(p) for p in RUNTIME if rel(p) != GUARD
                 for call in _calls(parse(p)) if _callee(call) == "CheckedMessage"]
    assert offenders == []


def test_nothing_bypasses_the_constructor():
    # object.__new__(CheckedMessage) / object.__setattr__ would skip __post_init__.
    offenders = [rel(p) for p in RUNTIME
                 for call in _calls(parse(p)) if _callee(call) in {"__new__", "__setattr__"}]
    assert offenders == []


# --- 3. every agent checks its input first ----------------------------------------------------

def _agent_classes() -> dict[str, ast.AsyncFunctionDef | ast.FunctionDef]:
    """{class name: its __call__} for every class in src/agents/ that can be called."""
    found = {}
    for path in (ROOT / "src" / "agents").glob("*.py"):
        for node in parse(path).body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__call__":
                        found[node.name] = item
    return found


def _registered_agent_classes() -> set[str]:
    """Agent classes the pipeline imports from src.agents (the ones that can be registered)."""
    names = set()
    for node in ast.walk(parse(ROOT / PIPELINE)):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src.agents."):
            names |= {alias.name for alias in node.names}
    return names


def test_every_registered_agent_is_a_known_callable_class():
    assert _registered_agent_classes() == {"RagAgent", "ToolAgent", "EscalationAgent"}
    assert _registered_agent_classes() <= set(_agent_classes())


@pytest.mark.parametrize("name", sorted(_agent_classes()))
def test_agent_refuses_unchecked_input_before_doing_anything(name):
    body = [s for s in _agent_classes()[name].body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]  # skip a docstring
    first = body[0]
    assert isinstance(first, ast.Assign) and isinstance(first.value, ast.Call), f"{name}: first statement"
    assert _callee(first.value) == "require_checked", f"{name} must start with msg = require_checked(msg)"
    assert [t.id for t in first.targets if isinstance(t, ast.Name)] == ["msg"]
    assert [a.id for a in first.value.args if isinstance(a, ast.Name)] == ["msg"]


# --- 4. agents are reachable only through the router ------------------------------------------

def test_pipeline_uses_agent_classes_only_to_build_the_registry():
    tree = parse(ROOT / PIPELINE)
    agents = _registered_agent_classes()
    builder = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_pipeline")
    inside = {id(n) for n in ast.walk(builder)}
    outside = [n.id for n in ast.walk(tree)
               if isinstance(n, ast.Name) and n.id in agents and id(n) not in inside]
    assert outside == []


def test_only_the_router_reads_the_handler_registry():
    offenders = [rel(p) for p in RUNTIME if rel(p) != ROUTER
                 for node in ast.walk(parse(p))
                 if isinstance(node, ast.Attribute) and node.attr == "_handlers"]
    assert offenders == []


def test_handle_turn_reaches_agents_only_via_router_dispatch():
    tree = parse(ROOT / PIPELINE)
    handle_turn = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "handle_turn")
    router_calls = sorted({call.func.attr for call in _calls(handle_turn)
                           if isinstance(call.func, ast.Attribute)
                           and isinstance(call.func.value, ast.Attribute) and call.func.value.attr == "router"})
    assert router_calls == ["classify", "dispatch"]
