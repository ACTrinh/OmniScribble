"""Stage 6 — verification as a structured constraint-violation functional.

The verifier evaluates the compiled :class:`~pgmpo.constraint_graph.ConstraintGraph`
against a :class:`~pgmpo.contracts.StateTrajectory` and emits, per constraint, a
:class:`~pgmpo.contracts.ConstraintViolation`: status, the frames it fails on, a
severity in ``[0, 1]``, the world-unit residual, and provenance back to the
primitive that produced it. It replaces the legacy validator, which squashed
seven aggregate scores over *pixel boxes* into one ``final_score``.

Two properties matter.

**There is no primary scalar.** The output is a list of records, one per
constraint. An aggregate is computed for reporting tables only and is explicitly
named ``derived`` so that nothing in the system makes a decision from it. The
optimizer consumes the per-constraint severities directly as its
augmented-Lagrangian residuals.

**Verification and optimization share one definition of correctness.** Every
residual comes from :mod:`pgmpo.constraint_graph` — the *same* function the
dynamics use to enforce and the optimizer uses to penalise. They can no longer
disagree, which is the structural fix for the disconnected-validation criticism
and the class of bug that produced the legacy ``physic4`` regression.

The interaction-graph comparison (planned vs realised) is folded in as typed
edge discrepancies, so "the collision happened four frames late" is reported as
a graph fact rather than inferred from a numeric coincidence.
"""

from __future__ import annotations

import numpy as np

from . import interaction_graph
from .config import PGConfig
from .constraint_graph import ConstraintGraph
from .contracts import (
    Constraint,
    ConstraintViolation,
    RolloutResult,
    Schedule,
    StateTrajectory,
    ViolationReport,
    WorldState,
)
from .types import Relation, Status

__all__ = ["verify", "severity", "constraint_violation"]


def severity(residual: float, tolerance: float) -> float:
    """Map a residual to a bounded severity in ``[0, 1]``.

    A smooth saturating function of ``|residual| / tolerance`` so that severities
    from constraints with different tolerances are commensurable and a single
    gross violation cannot dominate the aggregate without bound. At the tolerance
    the severity is ``0.5``; it approaches ``1`` as the residual grows.

    Args:
        residual: The signed constraint residual, world units.
        tolerance: The constraint's own tolerance, world units.

    Returns:
        ``psi(|residual| / tolerance)`` in ``[0, 1]``.
    """
    ratio = abs(residual) / max(tolerance, 1e-9)
    return float(ratio / (1.0 + ratio))


def constraint_violation(
    c: Constraint, cg: ConstraintGraph, X: StateTrajectory, cfg: PGConfig
) -> ConstraintViolation:
    """Evaluate one constraint over its temporal support and record the verdict.

    The residual is measured at every frame in the constraint's support; the
    aggregate residual is the root-mean-square for equalities (drift over the
    window) and the worst violation for inequalities (a single frame that breaks
    a bound is a break). The worst frame is reported so a reader can look at it.

    Args:
        c: The compiled constraint.
        cg: The graph, used for its shared evaluation context.
        X: The state trajectory to judge.
        cfg: Supplies the warn/fail severity thresholds.

    Returns:
        A fully populated :class:`~pgmpo.contracts.ConstraintViolation`.
    """
    frames = c.support.frames(X.num_frames)
    ctx = cg.context()
    residuals: list[float] = []
    for t in frames:
        if t < len(X.frames):
            residuals.append(_signed(c, cg.residual(c, X.frames[t])))

    if not residuals:
        return _clean(c)

    arr = np.array(residuals, dtype=np.float64)
    if c.relation is Relation.EQ:
        agg = float(np.sqrt(np.mean(arr**2)))
        worst_local = int(np.argmax(np.abs(arr)))
    else:  # geq: a violation is negative residual; measure the deepest
        deficit = np.maximum(0.0, -arr)
        agg = float(deficit.max())
        worst_local = int(np.argmax(deficit))

    sev = severity(agg, c.tolerance)
    worst_frame = frames[worst_local]
    failing = [
        frames[i]
        for i, r in enumerate(arr)
        if severity(_violation_amount(c, float(r)), c.tolerance) >= cfg.warn_fraction
    ]

    status = (
        Status.FAIL if sev >= _fail_threshold(cfg)
        else Status.WARN if sev >= cfg.warn_fraction
        else Status.PASS
    )

    return ConstraintViolation(
        constraint_id=c.id,
        constraint=c.kind,
        status=status,
        scope=list(c.scope),
        reference=c.reference,
        frames=failing or [worst_frame],
        worst_frame=worst_frame,
        severity=sev,
        residual=agg,
        residual_px_equivalent=cg.scene.camera.len_to_pixels(agg),
        hardness=c.hardness,
        projectable=c.projectable,
        provenance=c.provenance,
    )


def verify(
    cg: ConstraintGraph,
    rollout: RolloutResult,
    schedule: Schedule | None = None,
    cfg: PGConfig | None = None,
    iteration: int = 0,
) -> ViolationReport:
    """Produce the machine-readable violation report for a rollout.

    Args:
        cg: The compiled constraint graph.
        rollout: The forward-model result (trajectory + realised interactions).
        schedule: The plan's schedule; when given, the planned interaction graph
            is compared against the realised one and the discrepancies are
            included.
        cfg: Run configuration; defaults are used when omitted.
        iteration: The outer-loop iteration index, echoed into the report.

    Returns:
        A :class:`~pgmpo.contracts.ViolationReport`: one record per constraint,
        the interaction discrepancies, per-object confidence, and a clearly
        labelled derived aggregate that no decision depends on.
    """
    cfg = cfg or PGConfig()
    X = rollout.trajectory

    violations = [constraint_violation(c, cg, X, cfg) for c in cg.constraints]

    discrepancies = []
    if schedule is not None:
        planned = interaction_graph.planned(schedule)
        discrepancies = interaction_graph.compare(planned, rollout.interactions)

    confidence = _confidence(X)
    report = ViolationReport(
        sketch=X.sketch,
        iteration=iteration,
        violations=violations,
        interaction_discrepancies=discrepancies,
        confidence=confidence,
    )
    report.derived_aggregate = {
        "hard_failures": float(len(report.hard_failures())),
        "total_severity": report.total_severity(),
        "score": _score(report),
    }
    return report


# ==========================================================================
# helpers
# ==========================================================================


def _signed(c: Constraint, g: float) -> float:
    """The residual as the verifier reads it: 0 when satisfied for either sense."""
    if c.relation is Relation.EQ:
        return g
    # geq: satisfied at g >= 0; report the signed value so >=0 means slack
    return g


def _violation_amount(c: Constraint, g: float) -> float:
    """How far a single-frame residual is into violation (0 when satisfied)."""
    if c.relation is Relation.EQ:
        return abs(g)
    return max(0.0, -g)


def _fail_threshold(cfg: PGConfig) -> float:
    """Severity at or above which a constraint is a FAIL.

    Placed midway above the warn fraction, so WARN is the band between "worth
    noting" and "broken". At the tolerance itself severity is 0.5, which lands in
    WARN; a residual well past tolerance FAILs.
    """
    return 0.5 * (cfg.warn_fraction + 1.0)


def _clean(c: Constraint) -> ConstraintViolation:
    """A vacuously satisfied verdict for a constraint with no frames to judge."""
    return ConstraintViolation(
        constraint_id=c.id,
        constraint=c.kind,
        status=Status.PASS,
        scope=list(c.scope),
        reference=c.reference,
        frames=[],
        worst_frame=0,
        severity=0.0,
        residual=0.0,
        hardness=c.hardness,
        projectable=c.projectable,
        provenance=c.provenance,
    )


def _confidence(X: StateTrajectory) -> dict[str, float]:
    """Per-object confidence: the minimum over the clip of how much was measured.

    A trajectory whose object was repeatedly snapped into place by projection
    reports a low confidence, and the report says so per object. The minimum over
    frames is taken because a single heavily-projected frame is enough to doubt
    the answer there.
    """
    out: dict[str, float] = {}
    for name in X.objects:
        vals = [
            f.bodies[name].confidence for f in X.frames if name in f.bodies
        ]
        out[name] = float(min(vals)) if vals else 1.0
    return out


def _score(report: ViolationReport) -> float:
    """A single reporting number in ``[0, 1]``. Derived, never a decision input.

    One minus the mean severity of the failing constraints, so a report with no
    failures scores 1. Provided only to fill comparison tables; the optimizer and
    the triage read the structured violations, not this.
    """
    failing = report.failing()
    if not failing:
        return 1.0
    return float(max(0.0, 1.0 - np.mean([v.severity for v in failing])))
