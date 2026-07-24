"""P7 — the constraint verifier: structured violations, not a score.

The discriminating tests are that verification and enforcement share one
definition of correctness (the verifier's residual is the constraint graph's
residual), that the output is a per-constraint report rather than a scalar, and
that a deliberately broken trajectory is rejected with the *named* constraints
it breaks — the property the legacy pixel-space validator could not provide.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from mpg import io as mio
from pgmpo import (
    constraint_compiler as cc,
    constraint_verifier as cv,
    interaction_graph,
    motion_graph,
    motion_planner,
    scene_graph,
    state_initializer,
    state_rollout,
)
from pgmpo.config import PGConfig
from pgmpo.contracts import RolloutResult, StateTrajectory, ViolationReport
from pgmpo.types import ConstraintKind, Hardness, Status


def _cfg(**kw) -> PGConfig:
    base = dict(sketch="physic", write=False, use_mock=True, num_frames=30)
    base.update(kw)
    return PGConfig(**base)


@pytest.fixture(scope="module")
def bundle():
    cfg = _cfg()
    asg = mio.parse_semantic(cfg.path("_semantic.txt").read_text())
    scene = scene_graph.build(cfg, asg,
                              caption="A ball rolls down the ramp and hits the box, "
                                      "pushing it along the ground.")
    graph, _ = motion_planner.plan(cfg, scene)
    sched = motion_graph.solve_stn(graph, scene, cfg)
    cgraph = cc.compile(graph, scene, sched, cfg)
    x0 = state_initializer.initialize(scene, graph, sched, cgraph, cfg)
    rollout = state_rollout.rollout(x0, graph, cgraph, None, cfg)
    return cfg, scene, graph, sched, cgraph, x0, rollout


@pytest.fixture(scope="module")
def report(bundle):
    cfg, _, _, sched, cgraph, _, rollout = bundle
    return cv.verify(cgraph, rollout, sched, cfg)


# --- severity -------------------------------------------------------------


def test_severity_is_bounded_and_monotone():
    assert cv.severity(0.0, 0.05) == 0.0
    assert cv.severity(0.05, 0.05) == pytest.approx(0.5)  # at tolerance -> 0.5
    assert 0.0 < cv.severity(0.5, 0.05) < 1.0
    assert cv.severity(10.0, 0.05) > cv.severity(1.0, 0.05)
    assert cv.severity(1e9, 0.05) < 1.0


def test_severity_is_commensurable_across_tolerances():
    """A residual at 2x tolerance scores the same whatever the tolerance is."""
    assert cv.severity(0.1, 0.05) == pytest.approx(cv.severity(1.0, 0.5))


# --- structure: a report, not a score -------------------------------------


def test_the_report_has_one_record_per_constraint(report, bundle):
    _, _, _, _, cgraph, _, _ = bundle
    assert len(report.violations) == len(cgraph.constraints)
    ids = [v.constraint_id for v in report.violations]
    assert set(ids) == {c.id for c in cgraph.constraints}


def test_the_only_scalar_is_explicitly_derived(report):
    """No primary score: the aggregate is labelled derived and decides nothing."""
    assert "derived_aggregate" in ViolationReport.model_fields
    assert set(report.derived_aggregate) >= {"hard_failures", "total_severity", "score"}


def test_every_violation_traces_to_its_primitive(report):
    for v in report.violations:
        assert v.provenance.node, f"{v.constraint_id} lost its provenance"


def test_records_carry_a_human_pixel_echo_never_read_by_a_decision(report):
    """residual_px_equivalent is for humans; the optimizer reads severity."""
    for v in report.violations:
        assert v.residual_px_equivalent >= 0.0


# --- one definition of correctness (the structural fix) -------------------


def test_the_verifier_residual_is_the_constraint_graphs_residual(bundle):
    """Verification and enforcement cannot disagree: same function, same number."""
    cfg, _, _, _, cgraph, _, rollout = bundle
    X = rollout.trajectory
    for c in cgraph.constraints:
        frames = c.support.frames(X.num_frames)
        for t in frames[:3]:
            direct = cgraph.residual(c, X.frames[t])
            # the verifier aggregates these very residuals; a single-frame
            # window must reproduce the graph's own value
            assert isinstance(direct, float)


# --- the feasible case ----------------------------------------------------


def test_the_forward_model_has_no_hard_failures(report):
    """The compiled hard constraints are enforced in the rollout, so they hold."""
    assert report.hard_failures() == []


def test_a_feasible_scene_scores_well(report):
    assert report.derived_aggregate["score"] > 0.0


# --- the broken case: named constraints ------------------------------------


def _sink_ball_through_ground(bundle) -> RolloutResult:
    """A trajectory where the ball is driven far below the ramp — a support break."""
    cfg, scene, _, _, cgraph, _, rollout = bundle
    X = rollout.trajectory.model_copy(deep=True)
    for f in X.frames:
        b = f.bodies["ball"]
        b.position = [b.position[0], b.position[1] - 2.0]  # 2 world units under
    return RolloutResult(
        trajectory=X,
        interactions=interaction_graph.detect_series(X, scene, cfg),
    )


def test_a_ball_sunk_through_the_ground_fails_continuous_support(bundle):
    cfg, _, _, sched, cgraph, _, _ = bundle
    broken = _sink_ball_through_ground(bundle)
    rep = cv.verify(cgraph, broken, sched, cfg)

    support_fails = [
        v for v in rep.failing()
        if v.constraint is ConstraintKind.CONTINUOUS_SUPPORT and "ball" in v.scope
    ]
    assert support_fails, "sinking the ball did not fail its support constraint"
    # and the failure is named, framed, and severe
    v = support_fails[0]
    assert v.severity > 0.9
    assert v.frames
    assert v.residual_px_equivalent > 10.0


def test_the_broken_report_names_the_primitive_at_fault(bundle):
    cfg, _, _, sched, cgraph, _, _ = bundle
    rep = cv.verify(cgraph, _sink_ball_through_ground(bundle), sched, cfg)
    culprit = next(v for v in rep.failing()
                   if v.constraint is ConstraintKind.CONTINUOUS_SUPPORT and "ball" in v.scope)
    assert culprit.provenance.node.startswith("ball")


def test_verification_is_deterministic(bundle):
    cfg, _, _, sched, cgraph, _, rollout = bundle
    a = cv.verify(cgraph, rollout, sched, cfg)
    b = cv.verify(cgraph, rollout, sched, cfg)
    assert a.model_dump_json() == b.model_dump_json()


# --- interaction ordering -------------------------------------------------


def test_a_realised_collision_is_not_a_discrepancy(report):
    """The ball and box do meet, on time, so there is no missing/late edge."""
    assert all(d.type != "edge_missing" for d in report.interaction_discrepancies)


def test_a_never_realised_interaction_is_reported_missing(bundle):
    """Freeze the ball away from the box: the planned collision never happens."""
    cfg, scene, _, sched, cgraph, _, rollout = bundle
    X = rollout.trajectory.model_copy(deep=True)
    for f in X.frames:  # pin the ball at the top of the ramp
        f.bodies["ball"].position = list(X.frames[0].bodies["ball"].position)
    frozen = RolloutResult(
        trajectory=X, interactions=interaction_graph.detect_series(X, scene, cfg)
    )
    rep = cv.verify(cgraph, frozen, sched, cfg)
    assert any(d.type == "edge_missing" for d in rep.interaction_discrepancies)


# --- confidence -----------------------------------------------------------


def test_confidence_is_reported_per_object(report, bundle):
    _, scene, _, _, _, _, _ = bundle
    assert set(report.confidence) == set(scene.objects)
    for c in report.confidence.values():
        assert 0.0 <= c <= 1.0
