"""P9 — adaptive replanning: deterministic triage, semantics-only to the LLM.

The discriminating tests are the triage ones: a temporal contradiction, a
predicate conflict, and a failing semantic constraint must each be classified
SEMANTIC (and reach the LLM), while a failing physical constraint stays PHYSICAL
(and does not). A repair is surgical — scoped to the implicated primitives — and
is accepted only if it type-checks, so a patch can never make the plan worse.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from mpg import io as mio
from pgmpo import adaptive_replanner as ar, motion_graph, motion_planner, scene_graph
from pgmpo.config import PGConfig
from pgmpo.contracts import (
    ConstraintViolation, MotionEdge, MotionGraph, MotionNode, Provenance,
    Schedule, TemporalConflict, ViolationReport,
)
from pgmpo.types import (
    ConstraintKind, DetectorKind, EdgeKind, EditOp, Hardness, InteractionKind,
    Predicate, PrimitiveType, Status, VerdictClass,
)


def _cfg(**kw) -> PGConfig:
    base = dict(sketch="physic", write=False, use_mock=True, num_frames=30)
    base.update(kw)
    return PGConfig(**base)


@pytest.fixture(scope="module")
def scene():
    cfg = _cfg()
    asg = mio.parse_semantic(cfg.path("_semantic.txt").read_text())
    return scene_graph.build(cfg, asg, caption="A ball rolls into the box.")


def _node(obj, i, prim, **kw):
    return MotionNode(id=MotionNode.make_id(obj, i), object=obj, index=i, primitive=prim, **kw)


def _edge(kind, src, dst, **kw):
    return MotionEdge(id=f"{src}->{dst}:{kind.value}", kind=kind, src=src, dst=dst, **kw)


def _plan() -> MotionGraph:
    return MotionGraph(
        sketch="physic",
        nodes=[
            _node("ball", 0, PrimitiveType.ROLL, postcondition=[Predicate.MOVING]),
            _node("ball", 1, PrimitiveType.COLLIDE, target="box",
                  interaction=InteractionKind.COLLIDE),
            _node("box", 0, PrimitiveType.REST),
            _node("box", 1, PrimitiveType.SLIDE),
        ],
        edges=[
            _edge(EdgeKind.SEQUENCE, "ball#0", "ball#1"),
            _edge(EdgeKind.SEQUENCE, "box#0", "box#1"),
            _edge(EdgeKind.CAUSAL, "ball#1", "box#1"),
        ],
    )


def _viol(kind, severity, node="ball#1", hardness=Hardness.HARD, projectable=False):
    return ConstraintViolation(
        constraint_id=f"c_{kind.value}", constraint=kind, status=Status.FAIL,
        severity=severity, residual=severity, hardness=hardness, projectable=projectable,
        scope=["box"], provenance=Provenance(node=node),
    )


def _report(violations) -> ViolationReport:
    return ViolationReport(sketch="physic", violations=violations)


def _schedule() -> Schedule:
    return Schedule(sketch="physic", num_frames=30)


# --- triage: the deterministic routing ------------------------------------


def test_a_clean_report_is_clean(scene):
    v = ar.triage(_report([]), None, _plan(), _schedule())
    assert v.verdict is VerdictClass.CLEAN


def test_a_temporal_contradiction_is_semantic():
    conflict = TemporalConflict(cycle=["edge:e0", "edge:e1"], nodes=["ball#1", "box#1"],
                                explanation="negative cycle")
    v = ar.triage(_report([]), None, _plan(), conflict)
    assert v.verdict is VerdictClass.SEMANTIC_CONFLICT
    assert v.detector is DetectorKind.STN_NEGATIVE_CYCLE
    assert v.certificate == ["edge:e0", "edge:e1"]


def test_a_predicate_conflict_is_semantic():
    graph = MotionGraph(
        sketch="physic",
        nodes=[
            _node("ball", 0, PrimitiveType.FALL, postcondition=[Predicate.AIRBORNE]),
            _node("ball", 1, PrimitiveType.ROLL, precondition=[Predicate.SUPPORTED]),
        ],
        edges=[_edge(EdgeKind.SEQUENCE, "ball#0", "ball#1")],
    )
    v = ar.triage(_report([]), None, graph, _schedule())
    assert v.verdict is VerdictClass.SEMANTIC_CONFLICT
    assert v.detector is DetectorKind.PREDICATE_CONFLICT


def test_a_failing_semantic_constraint_is_semantic_not_physical():
    """The brief's own example: a pre-contact-rest break is a semantic conflict."""
    report = _report([_viol(ConstraintKind.PRE_CONTACT_REST, 0.88, node="box#1")])
    v = ar.triage(report, None, _plan(), _schedule())
    assert v.verdict is VerdictClass.SEMANTIC_CONFLICT
    assert v.detector is DetectorKind.IIS
    assert "box#1" in v.affected_primitives


def test_a_failing_physical_constraint_is_physical_not_semantic():
    """A non-sliding (rolling) break is physical — the optimizer, not the LLM."""
    report = _report([_viol(ConstraintKind.NON_SLIDING, 0.7, hardness=Hardness.SOFT)])
    v = ar.triage(report, None, _plan(), _schedule())
    assert v.verdict is VerdictClass.PHYSICAL


def test_only_projectable_geometry_is_geometric():
    report = _report([
        _viol(ConstraintKind.CONTINUOUS_SUPPORT, 0.6, projectable=True),
        _viol(ConstraintKind.STAY_ON_SEGMENT, 0.55, projectable=True),
    ])
    v = ar.triage(report, None, _plan(), _schedule())
    assert v.verdict is VerdictClass.GEOMETRIC


def test_semantics_outranks_geometry():
    """A mixed report with a semantic failure routes to the LLM, not projection."""
    report = _report([
        _viol(ConstraintKind.CONTINUOUS_SUPPORT, 0.6, projectable=True),
        _viol(ConstraintKind.PRE_CONTACT_REST, 0.9, node="box#1"),
    ])
    assert ar.triage(report, None, _plan(), _schedule()).verdict is VerdictClass.SEMANTIC_CONFLICT


def test_triage_is_deterministic():
    report = _report([_viol(ConstraintKind.PRE_CONTACT_REST, 0.88, node="box#1")])
    a = ar.triage(report, None, _plan(), _schedule())
    b = ar.triage(report, None, _plan(), _schedule())
    assert a.model_dump_json() == b.model_dump_json()


# --- the failure report: surgical scope -----------------------------------


def test_failure_report_freezes_everything_outside_the_certificate():
    report = _report([_viol(ConstraintKind.PRE_CONTACT_REST, 0.9, node="box#1")])
    verdict = ar.triage(report, None, _plan(), _schedule())
    fr = ar.failure_report(verdict, report, _plan(), attempt=1, max_attempts=2)

    assert "box#1" in fr.scope["editable_nodes"]
    assert "ball#0" in fr.scope["frozen_nodes"]
    assert set(fr.scope["editable_nodes"]).isdisjoint(fr.scope["frozen_nodes"])


def test_failure_report_carries_a_certificate_and_evidence():
    report = _report([_viol(ConstraintKind.PRE_CONTACT_REST, 0.9, node="box#1")])
    verdict = ar.triage(report, None, _plan(), _schedule())
    fr = ar.failure_report(verdict, report, _plan(), attempt=1, max_attempts=2)
    assert fr.certificate.constraints
    assert fr.evidence.get("severity") == pytest.approx(0.9)
    assert fr.suggestion


# --- the replanning loop: accept only a type-checked patch ----------------


class _EditingClient:
    def __init__(self, edits):
        self._edits = edits

    def structured(self, *a, **k):
        from pgmpo.motion_planner import _LLMEdits
        return _LLMEdits(edits=self._edits, rationale="patch")


def test_a_valid_patch_is_applied(scene):
    graph = _plan()
    report = _report([_viol(ConstraintKind.PRE_CONTACT_REST, 0.9, node="box#1")])
    verdict = ar.triage(report, None, graph, _schedule())
    client = _EditingClient([
        {"op": "set_field", "node": "box#1", "field": "velocity_profile", "value": "decelerate"}
    ])
    patched, fr, changed = ar.replan(_cfg(), scene, graph, report, verdict, client=client)
    assert changed
    assert patched.node("box#1").velocity_profile.value == "decelerate"


def test_an_ill_typed_patch_is_rejected(scene):
    graph = _plan()
    report = _report([_viol(ConstraintKind.PRE_CONTACT_REST, 0.9, node="box#1")])
    verdict = ar.triage(report, None, graph, _schedule())
    # retarget box#1 at a non-existent object — must be rejected on re-typecheck
    client = _EditingClient([
        {"op": "set_field", "node": "box#1", "field": "target", "value": "dragon"}
    ])
    patched, fr, changed = ar.replan(_cfg(), scene, graph, report, verdict, client=client)
    assert not changed
    assert patched.model_dump_json() == graph.model_dump_json()


def test_no_edits_leaves_the_plan_unchanged(scene):
    graph = _plan()
    report = _report([_viol(ConstraintKind.PRE_CONTACT_REST, 0.9, node="box#1")])
    verdict = ar.triage(report, None, graph, _schedule())
    patched, fr, changed = ar.replan(_cfg(), scene, graph, report, verdict,
                                     client=_EditingClient([]))
    assert not changed
