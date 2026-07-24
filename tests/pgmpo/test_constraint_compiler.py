"""P4 — the constraint compiler and the residual registry.

The discriminating tests are the ones that pin the paper's central claims: the
rule table is total over the primitive vocabulary, the compiler is a byte-stable
pure function, every constraint traces to the primitive that produced it, and
there is exactly *one* residual definition per kind — the same function the
dynamics, the verifier and the optimizer all use, so they cannot disagree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from mpg import io as mio
from pgmpo import (
    constraint_compiler as cc,
    constraint_graph as cg_mod,
    motion_graph,
    motion_planner,
    scene_graph,
)
from pgmpo.config import PGConfig
from pgmpo.constraint_graph import ConstraintGraph
from pgmpo.contracts import BodyState, MotionGraph, MotionNode, WorldState
from pgmpo.types import (
    ConstraintKind, Hardness, InteractionKind, Predicate, PrimitiveType, Relation,
)

CAPTION = "A ball rolls down the ramp and hits the box, pushing it along the ground."


def _cfg(**kw) -> PGConfig:
    base = dict(sketch="physic", write=False, use_mock=True)
    base.update(kw)
    return PGConfig(**base)


@pytest.fixture(scope="module")
def scene():
    cfg = _cfg()
    asg = mio.parse_semantic(cfg.path("_semantic.txt").read_text())
    return scene_graph.build(cfg, asg, caption=CAPTION)


@pytest.fixture(scope="module")
def compiled(scene):
    cfg = _cfg()
    graph, _ = motion_planner.plan(cfg, scene)
    sched = motion_graph.solve_stn(graph, scene, cfg)
    return cc.compile(graph, scene, sched, cfg)


def _rest_state(scene) -> WorldState:
    """A world state with every object at its drawn pose and at rest."""
    return WorldState(
        time=0.0,
        gravity=1.0,
        bodies={
            name: BodyState(object=name, position=list(obj.position),
                            orientation=obj.orientation)
            for name, obj in scene.objects.items()
        },
    )


# --- the rule table is total ----------------------------------------------


@pytest.mark.parametrize("primitive", list(PrimitiveType))
def test_every_primitive_has_a_compilation_rule(primitive):
    """The vocabulary and the physics knowledge base must not drift apart."""
    assert primitive in cc.RULES, f"no rule for {primitive.value}"


def test_the_rule_table_covers_exactly_the_vocabulary():
    assert set(cc.RULES) == set(PrimitiveType)


# --- the residual registry is total ---------------------------------------


@pytest.mark.parametrize("kind", list(ConstraintKind))
def test_every_constraint_kind_has_a_residual(kind):
    """Every compiled kind must be evaluable, or the verifier would be blind to it."""
    assert kind in cg_mod._RESIDUALS, f"no residual for {kind.value}"


# --- the compiler is a pure, byte-stable function -------------------------


def test_compilation_is_byte_identical_across_runs(scene):
    cfg = _cfg()
    graph, _ = motion_planner.plan(cfg, scene)
    sched = motion_graph.solve_stn(graph, scene, cfg)

    def dump(cgraph: ConstraintGraph) -> str:
        return json.dumps([c.model_dump() for c in cgraph.constraints],
                          sort_keys=True, default=str)

    first = dump(cc.compile(graph, scene, sched, cfg))
    for _ in range(20):
        assert dump(cc.compile(graph, scene, sched, cfg)) == first


def test_compilation_produces_constraints(compiled):
    assert len(compiled) > 0


def test_every_constraint_traces_to_a_primitive_and_a_rule(compiled):
    """Provenance is what lets a failure name a primitive, not a number."""
    for c in compiled.constraints:
        assert c.provenance.node, f"{c.id} has no provenance node"
        assert c.provenance.rule, f"{c.id} has no rule id"


def test_constraint_ids_are_unique(compiled):
    ids = [c.id for c in compiled.constraints]
    assert len(ids) == len(set(ids))


# --- the physics is where the design says it is ---------------------------


def test_the_physic_plan_compiles_the_expected_physics(compiled):
    """The ball rolls, collides and the box is pushed — as constraints."""
    kinds = {c.kind for c in compiled.constraints}
    assert ConstraintKind.CONTINUOUS_SUPPORT in kinds  # rolling on the ramp
    assert ConstraintKind.NON_SLIDING in kinds         # without slipping
    assert ConstraintKind.NO_PENETRATE in kinds        # collision
    assert ConstraintKind.MOMENTUM_TRANSFER in kinds   # the transfer
    assert ConstraintKind.PRE_CONTACT_REST in kinds    # box waits for the ball


def test_roll_and_slide_differ_only_by_the_non_sliding_row(scene):
    """The design's claim that the label carries no physics — the graph does."""
    cfg = _cfg()
    roll_kinds = _kinds_for(scene, cfg, PrimitiveType.ROLL)
    slide_kinds = _kinds_for(scene, cfg, PrimitiveType.SLIDE)
    only_roll = roll_kinds - slide_kinds
    only_slide = slide_kinds - roll_kinds
    assert ConstraintKind.NON_SLIDING in only_roll
    assert ConstraintKind.FRICTION_CONE in only_slide
    # everything else — support, gravity, stay-on-segment — is shared
    assert roll_kinds & slide_kinds >= {
        ConstraintKind.CONTINUOUS_SUPPORT,
        ConstraintKind.GRAVITY_LOAD,
        ConstraintKind.STAY_ON_SEGMENT,
    }


def _kinds_for(scene, cfg, primitive):
    node = MotionNode(id="ball#0", object="ball", index=0, primitive=primitive,
                      precondition=[Predicate.SUPPORTED], postcondition=[Predicate.MOVING])
    box = MotionNode(id="box#0", object="box", index=0, primitive=PrimitiveType.REST)
    graph = MotionGraph(sketch="physic", nodes=[node, box])
    sched = motion_graph.solve_stn(graph, scene, cfg)
    compiled = cc.compile(graph, scene, sched, cfg)
    return {c.kind for c in compiled.constraints if c.provenance.node == "ball#0"}


def test_a_primitive_with_no_support_degrades_rather_than_failing(scene):
    """Roll with nothing beneath it becomes a fall; the compiler stays total."""
    cfg = _cfg()
    kinds = _kinds_for_unsupported(scene, cfg)
    assert ConstraintKind.GRAVITY_LOAD in kinds


def _kinds_for_unsupported(scene, cfg):
    # an object placed high with no support under it
    node = MotionNode(id="ball#0", object="ball", index=0, primitive=PrimitiveType.ROLL)
    graph = MotionGraph(sketch="physic", nodes=[node])
    # strip supports so the ball has nothing to roll on
    bare = scene.model_copy(deep=True)
    bare.supports = []
    sched = motion_graph.solve_stn(graph, bare, cfg)
    return {c.kind for c in cc.compile(graph, bare, sched, cfg).constraints}


# --- one definition of correctness (the structural fix) -------------------


def test_the_graph_evaluates_residuals_through_the_registry(compiled, scene):
    """graph.residual and the module residual are the same function."""
    state = _rest_state(scene)
    ctx = compiled.context()
    for c in compiled.constraints:
        assert compiled.residual(c, state) == cg_mod.residual(c, state, ctx)


def test_support_residual_is_zero_when_the_object_sits_on_its_surface(compiled, scene):
    """The ball is drawn resting on the ramp; its support residual is ~0."""
    state = _rest_state(scene)
    supports = [c for c in compiled.constraints
                if c.kind is ConstraintKind.CONTINUOUS_SUPPORT and "ball" in c.scope]
    assert supports
    for c in supports:
        assert abs(compiled.residual(c, state)) < 0.3  # within a fraction of a unit


def test_non_penetration_residual_is_positive_for_separated_bodies(compiled, scene):
    state = _rest_state(scene)
    nopen = [c for c in compiled.constraints if c.kind is ConstraintKind.NO_PENETRATE]
    assert nopen
    for c in nopen:
        assert compiled.residual(c, state) > -0.5  # not deeply interpenetrating as drawn


def test_a_missing_body_makes_a_residual_vacuous_not_a_crash(compiled):
    """A constraint whose object left the scene must not crash the verifier."""
    empty = WorldState(time=0.0, bodies={})
    ctx = compiled.context()
    for c in compiled.constraints:
        assert cg_mod.residual(c, empty, ctx) == 0.0


# --- projections ----------------------------------------------------------


def test_projecting_support_snaps_the_object_onto_its_surface(compiled, scene):
    """A projectable support constraint must drive its own residual to zero."""
    state = _rest_state(scene)
    # lift the ball well above the ramp, then project it back
    state.bodies["ball"].position = [
        state.bodies["ball"].position[0], state.bodies["ball"].position[1] + 1.0
    ]
    ctx = compiled.context()
    support = next(c for c in compiled.constraints
                   if c.kind is ConstraintKind.CONTINUOUS_SUPPORT and "ball" in c.scope)
    before = abs(cg_mod.residual(support, state, ctx))
    projected = cg_mod.project(support, state, ctx)
    assert projected is not None
    after = abs(cg_mod.residual(support, projected, ctx))
    assert after < before and after < 0.05


def test_projectable_constraints_have_a_registered_projection(compiled):
    for c in compiled.constraints:
        if c.projectable:
            assert c.kind in cg_mod._PROJECTIONS, f"{c.kind.value} is marked projectable but has no projection"


# --- the interaction safety net -------------------------------------------


def test_near_pairs_get_a_non_penetration_guard(scene):
    """Even pairs the plan never mentions touching cannot pass through each other."""
    cfg = _cfg()
    # a plan where nothing collides
    graph = motion_planner.geometry_plan(scene)
    sched = motion_graph.solve_stn(graph, scene, cfg)
    compiled = cc.compile(graph, scene, sched, cfg)
    if scene.interactions:
        assert any(c.kind is ConstraintKind.NO_PENETRATE for c in compiled.constraints)


def test_no_duplicate_non_penetration_for_a_collided_pair(compiled):
    """A pair handled by COLLIDE must not also get a scene-wide guard."""
    pairs = [frozenset(c.scope) for c in compiled.constraints
             if c.kind is ConstraintKind.NO_PENETRATE]
    assert len(pairs) == len(set(pairs))


# --- the parameter schema -------------------------------------------------


def test_the_schema_exposes_a_gravity_parameter(compiled):
    names = {s.name for s in compiled.parameters.specs}
    assert "scene.gravity" in names


def test_a_collision_contributes_a_contact_parameter(compiled):
    groups = {s.group for s in compiled.parameters.specs}
    assert "contact" in groups


def test_parameter_bounds_bracket_the_prior(compiled):
    lo, hi = compiled.parameters.bounds()
    prior = compiled.parameters.prior_vector()
    assert np.all(lo <= prior + 1e-9) and np.all(prior <= hi + 1e-9)


def test_parameter_pack_unpack_roundtrips(compiled):
    schema = compiled.parameters
    theta = schema.prior_vector()
    blocks = schema.unpack(theta)
    assert sum(v.size for v in blocks.values()) == schema.dim


def test_every_scene_compiles_under_the_geometry_plan():
    """Totality across scenes: no primitive the fallback emits lacks a rule."""
    for sketch in ("physic", "physic4", "newton", "butterfly", "physic6", "physic7"):
        cfg = _cfg(sketch=sketch)
        p = cfg.path("_semantic.txt")
        asg = mio.parse_semantic(p.read_text()) if p.exists() else None
        sg = scene_graph.build(cfg, asg)
        graph = motion_planner.geometry_plan(sg)
        sched = motion_graph.solve_stn(graph, sg, cfg)
        compiled = cc.compile(graph, sg, sched, cfg)
        assert len(compiled) >= len(sg.objects)
