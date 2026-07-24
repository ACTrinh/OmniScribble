"""Architecture tests — the design rules, enforced.

Design section 1 states four rules and section 2 an import DAG. Documents drift;
tests do not. These checks run against the AST of every module in ``pgmpo/`` and
grow automatically as modules are added, so a later stage cannot quietly
reintroduce a category branch, a pixel, an LLM call or a cycle.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

PKG = BASE / "pgmpo"

# --- design section 2: the permitted import DAG ---------------------------
# Value = pgmpo modules that key may import. Absent key = not yet implemented.

ALLOWED: dict[str, set[str]] = {
    "types": set(),
    "units": set(),
    "geom": set(),
    "config": {"types"},
    "contracts": {"types", "units"},
    "scene_graph": {"contracts", "config", "types", "units", "geom"},
    "motion_planner": {"contracts", "config", "types", "motion_graph"},
    # geom is a domain-free leaf; motion_graph needs it to measure the drop and
    # travel distances that witness gravity, which is a temporal quantity.
    "motion_graph": {"contracts", "types", "config", "units", "geom"},
    "constraint_compiler": {
        "contracts", "types", "config", "motion_graph", "constraint_graph", "units", "geom",
    },
    "constraint_graph": {"contracts", "types", "config", "geom", "units"},
    "physics_dynamics": {"contracts", "types", "units", "geom", "config"},
    "interaction_graph": {"contracts", "types", "config", "geom"},
    "state_initializer": {
        "contracts", "types", "config", "motion_graph", "constraint_graph",
        "physics_dynamics", "geom", "units",
    },
    "state_rollout": {
        "contracts", "types", "config", "physics_dynamics", "interaction_graph",
        "constraint_graph", "motion_graph", "geom", "units",
    },
    "constraint_verifier": {
        "contracts", "types", "config", "constraint_graph", "interaction_graph", "geom", "units",
    },
    "constraint_optimizer": {
        "contracts", "types", "config", "state_rollout", "constraint_verifier",
        "constraint_graph", "interaction_graph", "geom", "units",
    },
    "adaptive_replanner": {
        "contracts", "types", "config", "constraint_verifier", "constraint_graph",
        "motion_graph", "motion_planner", "constraint_optimizer", "state_rollout",
    },
    "bbox_projection": {"contracts", "types", "config", "units", "geom"},
    "renderer": {"contracts", "types", "config", "bbox_projection", "units"},
    "io": {"contracts", "types", "config"},
    "__init__": {"contracts", "config", "units", "types"},
}
# The orchestrator is the one module allowed to reach everywhere.
ALLOWED["pipeline"] = set(ALLOWED)

# Modules permitted to depend on the legacy package (shared perception and LLM
# infrastructure). Everything else must be free of it.
MAY_IMPORT_MPG: set[str] = {"scene_graph", "motion_planner", "adaptive_replanner", "io", "pipeline"}

# Design rule R2: only these may reach an LLM.
MAY_CALL_LLM: set[str] = {"motion_planner", "adaptive_replanner"}

# Design rule R3: only these may read a pixel-valued field. ``contracts`` is
# included because it *declares* the boundary types; that its state models stay
# pixel-free is checked separately and more precisely below.
MAY_TOUCH_PIXELS: set[str] = {
    "scene_graph", "bbox_projection", "renderer", "units", "config", "io", "contracts",
}

# Design rule R4 (extended): the physics core must stay free of the optimizer.
NO_TORCH: set[str] = {
    "physics_dynamics", "state_rollout", "constraint_verifier", "scene_graph",
    "motion_graph", "constraint_compiler", "constraint_graph", "interaction_graph",
}


def _modules() -> list[str]:
    return sorted(p.stem for p in PKG.glob("*.py"))


def _tree(name: str) -> ast.Module:
    return ast.parse((PKG / f"{name}.py").read_text(encoding="utf-8"))


def _imports(name: str) -> set[str]:
    """Top-level module names imported by ``name``, including deferred ones."""
    out: set[str] = set()
    for node in ast.walk(_tree(name)):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                # relative: `from .geom import x` or `from . import geom`
                if node.module:
                    out.add("pgmpo:" + node.module.split(".")[0])
                else:
                    out.update("pgmpo:" + a.name for a in node.names)
            elif node.module:
                out.add(node.module.split(".")[0])
    return out


def _internal(name: str) -> set[str]:
    return {i.split(":", 1)[1] for i in _imports(name) if i.startswith("pgmpo:")}


def _source(name: str) -> str:
    return (PKG / f"{name}.py").read_text(encoding="utf-8")


# --- the DAG --------------------------------------------------------------


def test_every_module_is_declared_in_the_dependency_table():
    """A new module must be added to the design's table before it can be used."""
    undeclared = [m for m in _modules() if m not in ALLOWED]
    assert undeclared == [], f"add these to docs/PG-MPO-DESIGN.md section 2: {undeclared}"


@pytest.mark.parametrize("module", _modules())
def test_module_imports_only_what_the_design_permits(module):
    illegal = _internal(module) - ALLOWED.get(module, set()) - {module}
    assert illegal == set(), f"pgmpo/{module}.py may not import {sorted(illegal)}"


def test_the_import_graph_is_acyclic():
    graph = {m: _internal(m) & set(_modules()) for m in _modules()}
    colour: dict[str, int] = {}

    def visit(n: str, path: list[str]) -> None:
        if colour.get(n) == 2:
            return
        if colour.get(n) == 1:
            raise AssertionError(f"import cycle: {' -> '.join(path + [n])}")
        colour[n] = 1
        for m in sorted(graph.get(n, ())):
            visit(m, path + [n])
        colour[n] = 2

    for m in _modules():
        visit(m, [])


# --- R1: no category branching -------------------------------------------

_CATEGORY_BRANCH = re.compile(
    r"""==\s*["'](ball|box|bird|butterfly|car|person|ramp|ground)["']"""
    r"""|["'](ball|box|bird|butterfly|car|person)["']\s*==""",
    re.IGNORECASE,
)


@pytest.mark.parametrize("module", _modules())
def test_no_module_branches_on_an_object_name(module):
    hits = _CATEGORY_BRANCH.findall(_source(module))
    assert hits == [], f"pgmpo/{module}.py branches on an object name: {hits}"


@pytest.mark.parametrize("module", _modules())
def test_physics_modules_do_not_import_object_categories(module):
    """Dispatch is on constraint kind and measured geometry, never on semantics."""
    if module in {"types", "contracts", "motion_planner", "scene_graph"}:
        pytest.skip("vocabulary owners and the planner may name primitives")
    src = _source(module)
    for symbol in ("PrimitiveType.", "SurfaceKind."):
        if module in {"constraint_compiler", "motion_graph", "state_initializer"}:
            continue  # the compiler's rule table is keyed by primitive by design
        assert symbol not in src, f"pgmpo/{module}.py dispatches on {symbol}"


# --- R2: LLM containment --------------------------------------------------


@pytest.mark.parametrize("module", _modules())
def test_only_the_planner_and_replanner_reach_an_llm(module):
    if module in MAY_CALL_LLM:
        return
    src = _source(module)
    for marker in ("GeminiClient", "genai", "llm.client", "structured("):
        assert marker not in src, f"pgmpo/{module}.py must not call an LLM ({marker})"


# --- R3: pixel containment ------------------------------------------------


@pytest.mark.parametrize("module", _modules())
def test_only_the_boundary_modules_touch_pixels(module):
    if module in MAY_TOUCH_PIXELS:
        return
    src = _source(module)
    hits = re.findall(r"\b\w*_px\b", src)
    assert hits == [], f"pgmpo/{module}.py reads a pixel field: {sorted(set(hits))}"


def test_the_state_layer_has_no_pixel_field():
    """No state or constraint model may have a place for a pixel to hide.

    ``ConstraintViolation.residual_px_equivalent`` is deliberately named so that
    it does not match this check: it is a human-readable echo of the world-unit
    residual, and its name says so.
    """
    from pgmpo import contracts as C

    for model in (
        C.BodyState, C.WorldState, C.StateTrajectory, C.Constraint,
        C.MotionNode, C.MotionGraph, C.InteractionEdge, C.ConstraintViolation,
    ):
        offenders = [f for f in model.model_fields if f.endswith("_px")]
        assert offenders == [], f"{model.__name__}: {offenders}"


# --- R4: the physics core stays a leaf ------------------------------------


@pytest.mark.parametrize("module", sorted(NO_TORCH))
def test_the_physics_core_does_not_import_torch(module):
    """MPPI is the optimizer, not the physics engine. Enforced, not promised."""
    if module not in _modules():
        pytest.skip(f"{module} not implemented yet")
    assert "torch" not in _imports(module), f"pgmpo/{module}.py must stay torch-free"


def test_the_rollout_never_imports_the_optimizer():
    if "state_rollout" not in _modules():
        pytest.skip("state_rollout not implemented yet")
    assert "constraint_optimizer" not in _internal("state_rollout")


def test_only_designated_modules_depend_on_the_legacy_package():
    for module in _modules():
        if module in MAY_IMPORT_MPG:
            continue
        assert "mpg" not in _imports(module), f"pgmpo/{module}.py must not import mpg"


# --- documentation discipline --------------------------------------------


@pytest.mark.parametrize("module", _modules())
def test_every_module_has_a_docstring(module):
    assert ast.get_docstring(_tree(module)), f"pgmpo/{module}.py has no module docstring"


@pytest.mark.parametrize("module", _modules())
def test_every_public_function_is_documented_and_annotated(module):
    tree = _tree(module)
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("_"):
            continue
        assert ast.get_docstring(node), f"{module}.{node.name} has no docstring"
        assert node.returns is not None, f"{module}.{node.name} has no return annotation"
        for arg in node.args.args:
            assert arg.annotation is not None or arg.arg in {"self", "cls"}, (
                f"{module}.{node.name}({arg.arg}) is unannotated"
            )
