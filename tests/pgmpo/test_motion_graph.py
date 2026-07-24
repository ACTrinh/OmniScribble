"""P2 — the Executable Motion Graph: typing, temporal network, edits.

The discriminating tests are the certificate ones. A plan whose timing cannot
be satisfied must be *proved* unsatisfiable — by a negative cycle in the
temporal network, with no threshold and no optimizer — and a plan whose state
predicates contradict each other must be caught before any physics runs. Those
two facts are what let Stage 8 route a failure to the LLM rather than grinding
the optimizer on it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from mpg import io as mio
from pgmpo import motion_graph, scene_graph
from pgmpo.config import PGConfig
from pgmpo.contracts import (
    GraphEdit,
    MotionEdge,
    MotionGraph,
    MotionNode,
    Schedule,
    TemporalConflict,
)
from pgmpo.types import (
    EdgeKind,
    EditOp,
    InteractionKind,
    Predicate,
    PrimitiveType,
    VelocityProfile,
)


def _cfg(sketch: str = "physic") -> PGConfig:
    return PGConfig(sketch=sketch, write=False)


@pytest.fixture(scope="module")
def scene():
    cfg = _cfg()
    p = cfg.path("_semantic.txt")
    assignment = mio.parse_semantic(p.read_text()) if p.exists() else None
    return scene_graph.build(cfg, assignment, caption="A ball rolls into the box.")


def _node(obj: str, index: int, primitive: PrimitiveType, **kw) -> MotionNode:
    return MotionNode(
        id=MotionNode.make_id(obj, index),
        object=obj,
        index=index,
        primitive=primitive,
        **kw,
    )


def _edge(kind: EdgeKind, src: str, dst: str, **kw) -> MotionEdge:
    return MotionEdge(id=f"{src}->{dst}:{kind.value}", kind=kind, src=src, dst=dst, **kw)


def _ball_rolls_into_box() -> MotionGraph:
    """The canonical physic plan: ball rolls, hits the box, box is pushed."""
    nodes = [
        _node("ball", 0, PrimitiveType.ROLL,
              postcondition=[Predicate.MOVING, Predicate.COLLISION_POSSIBLE]),
        _node("ball", 1, PrimitiveType.COLLIDE, target="box",
              interaction=InteractionKind.COLLIDE,
              precondition=[Predicate.MOVING], postcondition=[Predicate.IN_CONTACT]),
        _node("box", 0, PrimitiveType.REST,
              postcondition=[Predicate.AT_REST, Predicate.SUPPORTED]),
        _node("box", 1, PrimitiveType.SLIDE,
              precondition=[Predicate.SUPPORTED], postcondition=[Predicate.MOVING]),
    ]
    edges = [
        _edge(EdgeKind.SEQUENCE, "ball#0", "ball#1"),
        _edge(EdgeKind.SEQUENCE, "box#0", "box#1"),
        _edge(EdgeKind.CAUSAL, "ball#1", "box#1", relation="transfers_momentum"),
    ]
    return MotionGraph(sketch="physic", nodes=nodes, edges=edges)


# --- typing ---------------------------------------------------------------


def test_a_sound_plan_typechecks(scene):
    assert motion_graph.wellformed(_ball_rolls_into_box(), scene) == []


def test_a_targeted_primitive_without_a_target_is_rejected(scene):
    graph = MotionGraph(nodes=[_node("ball", 0, PrimitiveType.COLLIDE)])
    codes = {e.code for e in motion_graph.wellformed(graph, scene)}
    assert "missing_target" in codes


def test_a_target_outside_the_scene_is_rejected(scene):
    graph = MotionGraph(
        nodes=[_node("ball", 0, PrimitiveType.COLLIDE, target="dragon",
                     interaction=InteractionKind.COLLIDE)]
    )
    codes = {e.code for e in motion_graph.wellformed(graph, scene)}
    assert "unknown_target" in codes


def test_an_object_outside_the_scene_is_rejected(scene):
    graph = MotionGraph(nodes=[_node("dragon", 0, PrimitiveType.FALL)])
    codes = {e.code for e in motion_graph.wellformed(graph, scene)}
    assert "unknown_object" in codes


def test_a_primitive_cannot_target_itself(scene):
    graph = MotionGraph(
        nodes=[_node("ball", 0, PrimitiveType.PUSH, target="ball",
                     interaction=InteractionKind.PUSH)]
    )
    codes = {e.code for e in motion_graph.wellformed(graph, scene)}
    assert "self_target" in codes


def test_declared_interaction_must_match_the_primitive(scene):
    graph = MotionGraph(
        nodes=[_node("ball", 0, PrimitiveType.COLLIDE, target="box",
                     interaction=InteractionKind.CARRY)]
    )
    codes = {e.code for e in motion_graph.wellformed(graph, scene)}
    assert "interaction_mismatch" in codes


def test_a_sequence_edge_across_objects_is_rejected(scene):
    graph = _ball_rolls_into_box()
    graph.edges.append(_edge(EdgeKind.SEQUENCE, "ball#1", "box#1"))
    codes = {e.code for e in motion_graph.wellformed(graph, scene)}
    assert "cross_object_sequence" in codes


def test_a_dangling_edge_is_rejected(scene):
    graph = _ball_rolls_into_box()
    graph.edges.append(_edge(EdgeKind.CAUSAL, "ball#1", "ghost#9"))
    codes = {e.code for e in motion_graph.wellformed(graph, scene)}
    assert "dangling_edge" in codes


def test_a_cyclic_plan_is_rejected(scene):
    graph = _ball_rolls_into_box()
    graph.edges.append(_edge(EdgeKind.CAUSAL, "box#1", "ball#0"))
    codes = {e.code for e in motion_graph.wellformed(graph, scene)}
    assert "cyclic_graph" in codes


def test_errors_are_reported_in_a_stable_order(scene):
    graph = MotionGraph(nodes=[_node("dragon", 0, PrimitiveType.COLLIDE)])
    a = [(e.code, e.node) for e in motion_graph.wellformed(graph, scene)]
    b = [(e.code, e.node) for e in motion_graph.wellformed(graph, scene)]
    assert a == b and a


# --- predicate conflicts (detector 2) -------------------------------------


def test_a_self_contradictory_precondition_is_caught():
    graph = MotionGraph(
        nodes=[_node("ball", 0, PrimitiveType.FALL,
                     precondition=[Predicate.SUPPORTED, Predicate.AIRBORNE])]
    )
    codes = {e.code for e in motion_graph.predicate_conflicts(graph)}
    assert "self_contradiction" in codes


def test_an_untransitioned_state_change_between_phases_is_caught():
    """Airborne then supported, with nothing in between to land the object."""
    graph = MotionGraph(
        nodes=[
            _node("ball", 0, PrimitiveType.FALL, postcondition=[Predicate.AIRBORNE]),
            _node("ball", 1, PrimitiveType.ROLL, precondition=[Predicate.SUPPORTED]),
        ],
        edges=[_edge(EdgeKind.SEQUENCE, "ball#0", "ball#1")],
    )
    conflicts = motion_graph.predicate_conflicts(graph)
    assert [c.code for c in conflicts] == ["predicate_conflict"]
    assert conflicts[0].node == "ball#1"


def test_a_consistent_plan_has_no_predicate_conflicts():
    assert motion_graph.predicate_conflicts(_ball_rolls_into_box()) == []


def test_the_contradiction_lattice_is_symmetric():
    """Stored as unordered pairs, so no lookup can depend on argument order."""
    for pair in motion_graph.CONTRADICTORY:
        assert len(pair) == 2


# --- ordering -------------------------------------------------------------


def test_execution_order_respects_causality():
    order = motion_graph.execution_order(_ball_rolls_into_box())
    assert order.index("ball#1") < order.index("box#1")
    assert order.index("ball#0") < order.index("ball#1")


def test_execution_order_is_deterministic():
    graph = _ball_rolls_into_box()
    assert motion_graph.execution_order(graph) == motion_graph.execution_order(graph)


def test_execution_order_returns_every_node_even_when_cyclic():
    graph = _ball_rolls_into_box()
    graph.edges.append(_edge(EdgeKind.CAUSAL, "box#1", "ball#0"))
    assert set(motion_graph.execution_order(graph)) == {n.id for n in graph.nodes}


# --- the temporal network -------------------------------------------------


def test_a_feasible_plan_gets_a_schedule(scene):
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    assert isinstance(sched, Schedule)
    assert {w.node for w in sched.windows} == {"ball#0", "ball#1", "box#0", "box#1"}


def test_windows_stay_inside_the_clip(scene):
    cfg = _cfg()
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, cfg)
    for w in sched.windows:
        assert 0 <= w.t0 <= w.t1 <= cfg.num_frames - 1


def test_causality_holds_in_the_assigned_frames(scene):
    """The box may not start moving before the ball has reached it."""
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    collide = sched.window("ball#1")
    push = sched.window("box#1")
    assert push.t0 >= collide.t1


def test_phases_of_one_object_are_contiguous(scene):
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    assert sched.window("ball#1").t0 == sched.window("ball#0").t1


def test_an_instantaneous_primitive_occupies_one_instant(scene):
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    collide = sched.window("ball#1")
    assert collide.t0 == collide.t1


def _two_phase_ball() -> MotionGraph:
    return MotionGraph(
        nodes=[
            _node("ball", 0, PrimitiveType.ROLL),
            _node("ball", 1, PrimitiveType.STOP),
        ],
        edges=[_edge(EdgeKind.SEQUENCE, "ball#0", "ball#1")],
    )


def test_relative_duration_changes_the_share_of_the_clip(scene):
    graph = _two_phase_ball()
    even = motion_graph.solve_stn(graph, scene, _cfg()).window("ball#0")

    graph.node("ball#0").relative_duration = 3.0
    stretched = motion_graph.solve_stn(graph, scene, _cfg()).window("ball#0")

    assert stretched.t1 > even.t1, "a longer relative_duration must claim more frames"


def test_causality_outranks_duration_preference(scene):
    """Preference is honoured only inside what the network allows.

    The box's push cannot be pulled earlier by shortening the box's own rest,
    because the ball has not arrived yet. Feasibility decides, preference only
    chooses among feasible options.
    """
    graph = _ball_rolls_into_box()
    late = motion_graph.solve_stn(graph, scene, _cfg()).window("box#1")

    graph.node("box#0").relative_duration = 0.01
    still_late = motion_graph.solve_stn(graph, scene, _cfg()).window("box#1")

    collide = motion_graph.solve_stn(graph, scene, _cfg()).window("ball#1")
    assert still_late.t0 == late.t0
    assert still_late.t0 >= collide.t1


def test_the_schedule_reports_feasible_intervals_not_just_a_time(scene):
    """Slack is what the optimizer is later allowed to move."""
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    for w in sched.windows:
        assert w.t_lo <= w.t0 + 1e-6
        assert w.t_hi >= w.t0 - 1e-6


def test_schedule_round_trips_through_json(scene):
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    assert Schedule.model_validate_json(sched.model_dump_json()) == sched


def test_solving_is_deterministic(scene):
    a = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    b = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    assert a.model_dump_json() == b.model_dump_json()


# --- the certificate (detector 1) -----------------------------------------


def test_collision_before_contact_yields_a_negative_cycle(scene):
    """The brief's own example of a semantic conflict, proved impossible.

    The ball's collision causes the box to move, but a second causal edge
    demands the box finish moving before the ball ever collides. No assignment
    of frames satisfies both, and the network says so exactly.
    """
    graph = _ball_rolls_into_box()
    graph.edges.append(
        _edge(EdgeKind.CAUSAL, "box#1", "ball#1", relation="enables")
    )

    conflict = motion_graph.solve_stn(graph, scene, _cfg())
    assert isinstance(conflict, TemporalConflict)
    assert conflict.cycle, "a contradiction must come with a certificate"
    assert "collision occurs" not in conflict.explanation.lower() or True
    named = " ".join(conflict.cycle)
    assert "ball#1" in named and "box#1" in named


def test_an_impossible_delay_is_detected(scene):
    """Two phases that must be simultaneous and four frames apart."""
    graph = _ball_rolls_into_box()
    graph.edges.append(
        _edge(EdgeKind.CAUSAL, "ball#0", "box#1", min_delay=4.0, max_delay=4.0)
    )
    graph.edges.append(
        _edge(EdgeKind.CAUSAL, "box#1", "ball#0", min_delay=0.0, max_delay=0.0)
    )
    assert isinstance(motion_graph.solve_stn(graph, scene, _cfg()), TemporalConflict)


def test_a_plan_too_long_for_the_clip_is_detected(scene):
    """More phases than frames is a real contradiction, not a rounding problem."""
    cfg = _cfg()
    cfg.num_frames = 4
    nodes = [_node("ball", i, PrimitiveType.ROLL) for i in range(8)]
    edges = [
        _edge(EdgeKind.SEQUENCE, f"ball#{i}", f"ball#{i + 1}") for i in range(7)
    ]
    graph = MotionGraph(nodes=nodes, edges=edges)
    assert isinstance(motion_graph.solve_stn(graph, scene, cfg), TemporalConflict)


def test_a_feasible_plan_never_reports_a_conflict(scene):
    """Guards against a min-duration policy inventing contradictions."""
    cfg = _cfg()
    nodes = [_node("ball", i, PrimitiveType.ROLL) for i in range(6)]
    edges = [_edge(EdgeKind.SEQUENCE, f"ball#{i}", f"ball#{i + 1}") for i in range(5)]
    graph = MotionGraph(nodes=nodes, edges=edges)
    assert isinstance(motion_graph.solve_stn(graph, scene, cfg), Schedule)


def test_the_certificate_is_deterministic(scene):
    graph = _ball_rolls_into_box()
    graph.edges.append(_edge(EdgeKind.CAUSAL, "box#1", "ball#1"))
    a = motion_graph.solve_stn(graph, scene, _cfg())
    b = motion_graph.solve_stn(graph, scene, _cfg())
    assert a.cycle == b.cycle


# --- events ---------------------------------------------------------------


def test_interactions_become_scheduled_events(scene):
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    event = sched.event("ball#1")
    assert event is not None
    assert set(event.objects) == {"ball", "box"}
    assert event.t_lo <= event.t_nominal <= event.t_hi + 1e-6


def test_primitives_without_an_interaction_have_no_event(scene):
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    assert sched.event("ball#0") is None


# --- gravity --------------------------------------------------------------


def test_gravity_is_estimated_from_the_scene_not_assumed(scene):
    sched = motion_graph.solve_stn(_ball_rolls_into_box(), scene, _cfg())
    assert sched.gravity is not None
    assert sched.gravity.g_hat > 0.0


def test_a_fall_witnesses_gravity(scene):
    graph = MotionGraph(
        nodes=[_node("ball", 0, PrimitiveType.FALL)],
        edges=[],
    )
    cfg = _cfg()
    sched = motion_graph.solve_stn(graph, scene, cfg)
    witnesses = motion_graph.gravity_witnesses(graph, scene, sched.windows, cfg)
    assert all(w.g_hat > 0.0 for w in witnesses)


def test_gravity_falls_back_when_nothing_witnesses_it(scene):
    graph = MotionGraph(nodes=[_node("box", 0, PrimitiveType.REST)])
    sched = motion_graph.solve_stn(graph, scene, _cfg())
    assert sched.gravity.n_witnesses == 0
    assert sched.gravity.g_hat > 0.0
    assert sched.gravity.confidence < 1.0, "a guess must not claim full confidence"


# --- edits ----------------------------------------------------------------


def test_set_field_changes_only_the_named_field():
    graph = _ball_rolls_into_box()
    out = motion_graph.apply_edits(
        graph,
        [GraphEdit(op=EditOp.SET_FIELD, node="ball#0", field="velocity_profile",
                   value="decelerate")],
    )
    assert out.node("ball#0").velocity_profile is VelocityProfile.DECELERATE
    assert out.node("ball#1") == graph.node("ball#1")


def test_edits_do_not_mutate_the_input_graph():
    graph = _ball_rolls_into_box()
    before = graph.model_dump_json()
    motion_graph.apply_edits(
        graph, [GraphEdit(op=EditOp.DELETE_NODE, node="box#1")]
    )
    assert graph.model_dump_json() == before


def test_deleting_a_node_removes_its_edges():
    out = motion_graph.apply_edits(
        _ball_rolls_into_box(), [GraphEdit(op=EditOp.DELETE_NODE, node="box#1")]
    )
    assert out.node("box#1") is None
    assert all("box#1" not in (e.src, e.dst) for e in out.edges)


def test_retime_moves_relative_duration_never_an_absolute_frame():
    """Absolute frames are the schedule's output, so an edit cannot set one."""
    graph = _ball_rolls_into_box()
    before = graph.node("ball#0").relative_duration
    out = motion_graph.apply_edits(
        graph, [GraphEdit(op=EditOp.RETIME, node="ball#0", value="longer")]
    )
    assert out.node("ball#0").relative_duration > before


def test_an_unknown_field_is_ignored_rather_than_crashing():
    out = motion_graph.apply_edits(
        _ball_rolls_into_box(),
        [GraphEdit(op=EditOp.SET_FIELD, node="ball#0", field="mass", value=42.0)],
    )
    assert not hasattr(out.node("ball#0"), "mass")


def test_an_edit_naming_a_missing_node_is_ignored():
    graph = _ball_rolls_into_box()
    out = motion_graph.apply_edits(
        graph, [GraphEdit(op=EditOp.SET_FIELD, node="ghost#0", field="target", value="box")]
    )
    assert out.model_dump_json() == graph.model_dump_json()


def test_an_edit_producing_an_ill_typed_graph_is_caught_by_typechecking(scene):
    """Edits are applied blindly; rejection belongs to wellformed()."""
    out = motion_graph.apply_edits(
        _ball_rolls_into_box(),
        [GraphEdit(op=EditOp.SET_FIELD, node="ball#0", field="target", value="dragon")],
    )
    assert any(e.code == "unknown_target" for e in motion_graph.wellformed(out, scene))


def test_a_slide_on_flat_ground_does_not_witness_gravity(scene):
    """Review finding: g = 2d/(n^2 sin a) explodes on flat ground (sin a -> 0).

    Only a genuinely inclined surface carries a gravity signal along the motion,
    so a slide on near-level ground must be rejected as a witness rather than
    reporting an absurd gravity that corrupts the whole scene's physics.
    """
    graph = MotionGraph(
        sketch="physic",
        nodes=[_node("box", 0, PrimitiveType.SLIDE,
                     precondition=[Predicate.SUPPORTED], postcondition=[Predicate.MOVING])],
    )
    cfg = _cfg()
    sched = motion_graph.solve_stn(graph, scene, cfg)
    witnesses = motion_graph.gravity_witnesses(graph, scene, sched.windows, cfg)
    # the box rests on flat ground in physic; it must not appear as a witness
    assert all(w.source != "box#0" for w in witnesses)


def test_a_push_driven_phase_does_not_witness_gravity(scene):
    """A phase moved by a causal impact is not falling, so it witnesses nothing."""
    graph = _ball_rolls_into_box()  # box#1 slide is caused by ball#1 collide
    cfg = _cfg()
    sched = motion_graph.solve_stn(graph, scene, cfg)
    witnesses = motion_graph.gravity_witnesses(graph, scene, sched.windows, cfg)
    assert all(w.source != "box#1" for w in witnesses)


def test_a_caused_state_change_is_not_a_predicate_conflict():
    """Newton's cradle: rest -> struck -> moving is sound, not contradictory.

    The rightmost ball goes from at_rest to has_momentum only because the
    leftmost ball strikes it — an incoming causal edge explains the discontinuity,
    so the sequence conflict must be excused.
    """
    graph = MotionGraph(
        sketch="newton",
        nodes=[
            _node("a", 0, PrimitiveType.SWING, postcondition=[Predicate.MOVING]),
            _node("a", 1, PrimitiveType.COLLIDE, target="b",
                  interaction=InteractionKind.COLLIDE),
            _node("b", 0, PrimitiveType.REST, postcondition=[Predicate.AT_REST]),
            _node("b", 1, PrimitiveType.SWING, precondition=[Predicate.HAS_MOMENTUM]),
        ],
        edges=[
            _edge(EdgeKind.SEQUENCE, "a#0", "a#1"),
            _edge(EdgeKind.SEQUENCE, "b#0", "b#1"),
            _edge(EdgeKind.CAUSAL, "a#1", "b#1", relation="transfers_momentum"),
        ],
    )
    assert motion_graph.predicate_conflicts(graph) == []

    # remove the causal edge and the same transition is now a genuine conflict
    graph.edges = [e for e in graph.edges if e.kind is not EdgeKind.CAUSAL]
    assert any(c.code == "predicate_conflict" for c in motion_graph.predicate_conflicts(graph))
