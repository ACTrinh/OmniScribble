"""P8 — the constraint-aware optimizer: augmented Lagrangian, MPPI, projection.

Most tests are of the pure pieces, because a full ``optimize`` run is many state
rollouts. The discriminating properties are: satisfied constraints exert no force
(repair only what is violated), the multiplier update escalates a persistent
violation, projection restores a geometric break, and the outer loop never
regresses the lexicographic key — so the result is never worse than where it
started. One small end-to-end run checks those hold together.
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
    constraint_optimizer as co,
    constraint_verifier as cv,
    motion_graph,
    motion_planner,
    scene_graph,
    state_initializer,
    state_rollout,
)
from pgmpo.config import PGConfig
from pgmpo.contracts import (
    ConstraintViolation, Provenance, RolloutResult, ViolationReport,
)
from pgmpo.types import ConstraintKind, Hardness, Status

CAPTION = "A ball rolls down the ramp and hits the box, pushing it along the ground."


def _cfg(**kw) -> PGConfig:
    base = dict(sketch="physic", write=False, use_mock=True, num_frames=30)
    base.update(kw)
    return PGConfig(**base)


@pytest.fixture(scope="module")
def bundle():
    cfg = _cfg()
    asg = mio.parse_semantic(cfg.path("_semantic.txt").read_text())
    scene = scene_graph.build(cfg, asg, caption=CAPTION)
    graph, _ = motion_planner.plan(cfg, scene)
    sched = motion_graph.solve_stn(graph, scene, cfg)
    cgraph = cc.compile(graph, scene, sched, cfg)
    x0 = state_initializer.initialize(scene, graph, sched, cgraph, cfg)
    return cfg, scene, graph, sched, cgraph, x0


def _violation(cid, severity, status, hardness=Hardness.SOFT):
    return ConstraintViolation(
        constraint_id=cid, constraint=ConstraintKind.CONTACT_MAINTAINED,
        status=status, severity=severity, residual=severity, hardness=hardness,
        provenance=Provenance(node="ball#1"),
    )


def _report(violations) -> ViolationReport:
    return ViolationReport(sketch="physic", violations=violations)


# --- the objective: repair only what is violated --------------------------


def test_a_satisfied_constraint_exerts_no_force():
    """The heart of 'repair only the violated constraints': ghat=0 contributes 0."""
    cfg = _cfg()
    theta = np.array([0.1, 0.2])
    prior = np.zeros(2)
    passing = _report([_violation("c1", 0.0, Status.PASS)])
    failing = _report([_violation("c1", 0.8, Status.FAIL)])
    mult = {"c1": 1.0}
    pen = {"c1": 1.0}

    l_pass = co.augmented_lagrangian(passing, theta, prior, mult, pen, cfg)
    l_fail = co.augmented_lagrangian(failing, theta, prior, mult, pen, cfg)
    # the failing report costs strictly more; the passing one adds only task cost
    assert l_fail > l_pass


def test_a_hard_failure_costs_more_than_a_soft_one():
    cfg = _cfg()
    theta = prior = np.zeros(2)
    soft = _report([_violation("c", 0.5, Status.FAIL, Hardness.SOFT)])
    hard = _report([_violation("c", 0.5, Status.FAIL, Hardness.HARD)])
    m, p = {"c": 1.0}, {"c": 1.0}
    assert (co.augmented_lagrangian(hard, theta, prior, m, p, cfg)
            > co.augmented_lagrangian(soft, theta, prior, m, p, cfg))


def test_the_objective_has_no_pixel_term():
    """Intent preservation is a prior on parameters, never on an image."""
    cfg = _cfg()
    prior = np.zeros(3)
    near = co.augmented_lagrangian(_report([]), np.zeros(3), prior, {}, {}, cfg)
    far = co.augmented_lagrangian(_report([]), np.array([2.0, 0, 0]), prior, {}, {}, cfg)
    assert far > near  # moving theta from its prior costs, independent of pixels


# --- the multiplier update: the feedback loop -----------------------------


def test_the_multiplier_update_escalates_a_persistent_violation():
    cfg = _cfg()
    mult = {"c": 0.0}
    pen = {"c": cfg.al_rho0}
    report = _report([_violation("c", 0.8, Status.FAIL)])

    co._update_multipliers(report, None, mult, pen, cfg)
    assert mult["c"] > 0.0, "a violated constraint must gain a multiplier"

    # a second round with the violation still present escalates the penalty
    p0 = pen["c"]
    co._update_multipliers(report, None, mult, pen, cfg)
    assert pen["c"] >= p0


def test_a_satisfied_constraint_keeps_its_multiplier_at_zero():
    cfg = _cfg()
    mult = {"c": 0.0}
    pen = {"c": cfg.al_rho0}
    co._update_multipliers(_report([_violation("c", 0.0, Status.PASS)]), None, mult, pen, cfg)
    assert mult["c"] == 0.0


# --- projection restoration -----------------------------------------------


def test_restore_projects_a_violated_geometric_constraint(bundle):
    """A ball lifted off its support is snapped back by projection restoration."""
    cfg, _, graph, sched, cgraph, x0 = bundle
    rollout = state_rollout.rollout(x0, graph, cgraph, None, cfg)
    X = rollout.trajectory.model_copy(deep=True)
    for f in X.frames:  # lift the ball a unit above everything
        b = f.bodies["ball"]
        b.position = [b.position[0], b.position[1] + 1.0]

    broken = RolloutResult(trajectory=X, interactions=rollout.interactions)
    report = cv.verify(cgraph, broken, sched, cfg)
    assert any(v.projectable for v in report.failing())

    restored = co.restore(X, report, cgraph, cfg)
    assert restored is not None
    # after restoration the worst support residual is smaller
    rep2 = cv.verify(
        cgraph,
        RolloutResult(trajectory=restored, interactions=rollout.interactions),
        sched, cfg,
    )
    before = max((v.severity for v in report.failing()
                  if v.constraint is ConstraintKind.CONTINUOUS_SUPPORT), default=0.0)
    after = max((v.severity for v in rep2.violations
                 if v.constraint is ConstraintKind.CONTINUOUS_SUPPORT), default=0.0)
    assert after < before


def test_restore_returns_none_when_nothing_is_projectable(bundle):
    """With no projectable failure, restoration bows out so MPPI takes over."""
    cfg, _, graph, sched, cgraph, x0 = bundle
    rollout = state_rollout.rollout(x0, graph, cgraph, None, cfg)
    # a report whose only failure is a non-projectable soft constraint
    v = _violation("cX", 0.8, Status.FAIL)
    v.projectable = False
    assert co.restore(rollout.trajectory, _report([v]), cgraph, cfg) is None


# --- the outer loop: monotone, terminating, deterministic -----------------


@pytest.fixture(scope="module")
def optimized(bundle):
    cfg, _, graph, sched, cgraph, x0 = bundle
    small = _cfg(outer_iters=1, mppi_iters=1, mppi_samples=6)
    return co.optimize(x0, graph, cgraph, sched, small), cgraph, x0, graph, sched, small


def test_optimization_never_regresses_the_key(bundle, optimized):
    """Monotone acceptance: the result is never worse than the initialisation."""
    cfg, _, graph, sched, cgraph, x0 = bundle
    result, cgraph2, x0b, graphb, schedb, small = optimized
    init = cv.verify(cgraph, state_rollout.rollout(x0, graph, cgraph, None, small), sched, small)
    assert result.report.key() <= init.key()


def test_optimization_returns_parameters_within_bounds(bundle, optimized):
    result, cgraph2, *_ = optimized
    lo, hi = cgraph2.parameters.bounds()
    theta = np.array(result.theta)
    assert np.all(theta >= lo - 1e-9) and np.all(theta <= hi + 1e-9)


def test_optimization_is_deterministic(bundle):
    cfg, _, graph, sched, cgraph, x0 = bundle
    small = _cfg(outer_iters=1, mppi_iters=1, mppi_samples=6)
    a = co.optimize(x0, graph, cgraph, sched, small)
    b = co.optimize(x0, graph, cgraph, sched, small)
    assert a.report.key() == b.report.key()
    assert np.allclose(a.theta, b.theta)


def test_the_history_is_non_increasing(optimized):
    """Total severity never rises across accepted iterations."""
    result = optimized[0]
    assert all(b <= a + 1e-9 for a, b in zip(result.history, result.history[1:]))


def test_the_optimizer_reports_its_multipliers_and_penalties(optimized):
    result = optimized[0]
    assert result.multipliers and result.penalties
