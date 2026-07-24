"""P3 — the LLM planner and its verifier bank.

Runs entirely offline: the physic candidates are cached in ``mock-response/`` and
replayed with ``use_mock=True``, so these tests need no key and no network. The
discriminating tests are that an ill-typed or temporally contradictory candidate
can never be selected however plausibly it reads, and that the planner's output
is a graph of symbols — no coordinate, frame or speed crosses the boundary.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from mpg import io as mio
from pgmpo import motion_graph, motion_planner, scene_graph
from pgmpo.config import PGConfig
from pgmpo.contracts import (
    FailureReport, CertificateBlock, MotionGraph, MotionNode, Schedule,
)
from pgmpo.types import (
    DetectorKind, EditOp, InteractionKind, Predicate, PrimitiveType, VerdictClass,
    VelocityProfile,
)

CAPTION = "A ball rolls down the ramp and hits the box, pushing it along the ground."


def _cfg(**kw) -> PGConfig:
    base = dict(sketch="physic", write=False, use_mock=True, k_candidates=3)
    base.update(kw)
    return PGConfig(**base)


@pytest.fixture(scope="module")
def scene():
    cfg = _cfg()
    asg = mio.parse_semantic(cfg.path("_semantic.txt").read_text())
    return scene_graph.build(cfg, asg, caption=CAPTION)


# --- scene description ----------------------------------------------------


def test_scene_description_is_qualitative_and_has_no_pixels(scene):
    text = motion_planner.describe_scene(scene)
    assert "ball" in text and "box" in text
    assert "px" not in text
    assert not any(tok.replace(".", "").isdigit() and len(tok) > 3 for tok in text.split())


def test_scene_description_is_deterministic(scene):
    assert motion_planner.describe_scene(scene) == motion_planner.describe_scene(scene)


def test_scene_description_names_a_concave_outline(scene):
    """The box is concave; the planner is told so, since it changes contact."""
    assert "concave" in motion_planner.describe_scene(scene)


# --- planning (offline, cached) -------------------------------------------


def test_planning_physic_offline_reproduces_a_committed_graph(scene):
    graph, report = motion_planner.plan(_cfg(), scene)
    assert report.source == "llm"
    assert graph.nodes
    assert motion_planner.plan(_cfg(), scene)[0].model_dump_json() == graph.model_dump_json()


def test_the_chosen_plan_is_executable(scene):
    graph, _ = motion_planner.plan(_cfg(), scene)
    assert motion_graph.wellformed(graph, scene) == []
    assert motion_graph.predicate_conflicts(graph) == []
    assert isinstance(motion_graph.solve_stn(graph, scene, _cfg()), Schedule)


def test_the_plan_carries_no_coordinate_or_frame(scene):
    """The whole point: the LLM emits symbols, never numbers with units."""
    graph, _ = motion_planner.plan(_cfg(), scene)
    for node in graph.nodes:
        assert isinstance(node.primitive, PrimitiveType)
        assert isinstance(node.velocity_profile, VelocityProfile)
        # the one scalar the planner may set is a unitless duration weight
        assert 0.0 < node.relative_duration <= 10.0


def test_the_plan_connects_the_ball_to_the_box(scene):
    """physic's caption implies a collision; the plan must realise it."""
    graph, _ = motion_planner.plan(_cfg(), scene)
    targeted = [n for n in graph.nodes if n.target == "box"]
    assert targeted, "no primitive acts on the box"
    causal = [e for e in graph.edges if e.kind.value == "causal"]
    assert causal, "no causal link couples the two objects"


def test_the_report_records_every_candidate(scene):
    _, report = motion_planner.plan(_cfg(), scene)
    assert len(report.candidates) == 3
    assert all(c.scores for c in report.candidates)


# --- the verifier bank: admissibility is a gate, not a score --------------


def _node(obj, i, prim, **kw):
    return MotionNode(id=MotionNode.make_id(obj, i), object=obj, index=i, primitive=prim, **kw)


def test_an_ill_typed_candidate_is_never_selected(scene):
    """A high-scoring but ill-typed graph must lose to a plainer admissible one."""
    good = MotionGraph(
        sketch="physic", sample_id=0,
        nodes=[_node("ball", 0, PrimitiveType.FALL, postcondition=[Predicate.MOVING]),
               _node("box", 0, PrimitiveType.REST)],
    )
    ill = MotionGraph(
        sketch="physic", sample_id=1,
        nodes=[_node("ball", 0, PrimitiveType.COLLIDE)],  # missing target
    )
    winner, report = motion_planner.verify_and_select(_cfg(), scene, [good, ill])
    assert winner.sample_id == 0
    assert not next(c for c in report.candidates if c.sample_id == 1).admissible


def test_a_temporally_contradictory_candidate_is_inadmissible(scene):
    from pgmpo.contracts import MotionEdge
    from pgmpo.types import EdgeKind

    graph = MotionGraph(
        sketch="physic", sample_id=0,
        nodes=[_node("ball", 0, PrimitiveType.ROLL, postcondition=[Predicate.MOVING]),
               _node("ball", 1, PrimitiveType.COLLIDE, target="box",
                     interaction=InteractionKind.COLLIDE),
               _node("box", 0, PrimitiveType.REST),
               _node("box", 1, PrimitiveType.SLIDE)],
        edges=[
            MotionEdge(id="e0", kind=EdgeKind.SEQUENCE, src="ball#0", dst="ball#1"),
            MotionEdge(id="e1", kind=EdgeKind.SEQUENCE, src="box#0", dst="box#1"),
            MotionEdge(id="e2", kind=EdgeKind.CAUSAL, src="ball#1", dst="box#1"),
            MotionEdge(id="e3", kind=EdgeKind.CAUSAL, src="box#1", dst="ball#1"),
        ],
    )
    _, report = motion_planner.verify_and_select(_cfg(), scene, [graph])
    assert not report.candidates[0].admissible
    assert report.source == "geometry"  # nothing admissible -> fallback


def test_selection_is_deterministic(scene):
    _, r1 = motion_planner.plan(_cfg(), scene)
    _, r2 = motion_planner.plan(_cfg(), scene)
    assert r1.chosen == r2.chosen


# --- the geometry fallback ------------------------------------------------


def test_geometry_plan_is_llm_free_and_deterministic(scene):
    a = motion_planner.geometry_plan(scene)
    b = motion_planner.geometry_plan(scene)
    assert a.model_dump_json() == b.model_dump_json()
    assert a.model == "geometry"


def test_geometry_plan_is_well_typed(scene):
    graph = motion_planner.geometry_plan(scene)
    assert motion_graph.wellformed(graph, scene) == []


def test_geometry_plan_rolls_what_rests_on_an_incline(scene):
    """The ball is on the ramp; geometry alone says it rolls."""
    graph = motion_planner.geometry_plan(scene)
    ball = graph.nodes_of("ball")[0]
    assert ball.primitive in (PrimitiveType.ROLL, PrimitiveType.FALL)


def test_every_scene_gets_a_geometry_plan():
    """The fallback must be total across all scenes, so a run always proceeds."""
    for sketch in ("physic", "physic4", "newton", "butterfly", "physic6"):
        cfg = _cfg(sketch=sketch)
        p = cfg.path("_semantic.txt")
        asg = mio.parse_semantic(p.read_text()) if p.exists() else None
        sg = scene_graph.build(cfg, asg)
        graph = motion_planner.geometry_plan(sg)
        assert motion_graph.wellformed(graph, sg) == []
        assert set(graph.objects) == set(sg.objects)


# --- surgical replanning (patch) ------------------------------------------


def _failure_report(editable, allowed) -> FailureReport:
    return FailureReport(
        failure_type=VerdictClass.SEMANTIC_CONFLICT,
        reason="collision occurs before contact",
        certificate=CertificateBlock(kind=DetectorKind.STN_NEGATIVE_CYCLE),
        allowed_edits=allowed,
        scope={"editable_nodes": editable},
    )


def test_patch_keeps_only_edits_within_the_certificate_scope(scene, monkeypatch):
    """A repair may not touch a primitive the certificate did not implicate."""
    class _FakeClient:
        def structured(self, *a, **k):
            from pgmpo.motion_planner import _LLMEdits
            return _LLMEdits(edits=[
                {"op": "set_field", "node": "box#1", "field": "velocity_profile", "value": "decelerate"},
                {"op": "set_field", "node": "ball#0", "field": "velocity_profile", "value": "constant"},
            ], rationale="fix")

    report = _failure_report(editable=["box#1"], allowed=[EditOp.SET_FIELD])
    batch = motion_planner.patch(_cfg(), scene, MotionGraph(), report, client=_FakeClient())
    touched = {e.node for e in batch.edits}
    assert touched == {"box#1"}, "an out-of-scope edit leaked through"


def test_patch_rejects_operations_not_in_the_allowed_set(scene):
    class _FakeClient:
        def structured(self, *a, **k):
            from pgmpo.motion_planner import _LLMEdits
            return _LLMEdits(edits=[{"op": "delete_node", "node": "box#1"}], rationale="")

    report = _failure_report(editable=["box#1"], allowed=[EditOp.SET_FIELD])
    batch = motion_planner.patch(_cfg(), scene, MotionGraph(), report, client=_FakeClient())
    assert batch.edits == []


def test_patch_returns_nothing_when_no_model_answers(scene):
    class _FakeClient:
        def structured(self, *a, **k):
            return None

    report = _failure_report(editable=["box#1"], allowed=[EditOp.SET_FIELD])
    batch = motion_planner.patch(_cfg(), scene, MotionGraph(), report, client=_FakeClient())
    assert batch.edits == []
