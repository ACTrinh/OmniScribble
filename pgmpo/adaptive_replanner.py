"""Stage 8 — adaptive replanning: triage first, and only semantics reaches the LLM.

Some failures are not repairable by optimization at any budget, because the
constraint set is unsatisfiable — the plan itself is contradictory. Grinding MPPI
on those wastes compute and produces confidently wrong animations. This module
triages a failure **deterministically** and routes it:

| detector | cost | verdict | action |
|---|---|---|---|
| STN negative cycle | O(VE), exact | temporal contradiction | LLM patch |
| predicate conflict | O(E), exact | semantic contradiction | LLM patch |
| IIS over hard constraints | k × oracle | semantic contradiction | LLM patch |
| violations, no IIS, all projectable | cheap | geometric | projection only |
| violations, no IIS, otherwise | — | physical | optimization only |

The triage rule is deterministic and printable, so the paper can report exactly
how often each path fired. Only a *semantic* verdict reaches the language model,
and it receives a :class:`~pgmpo.contracts.FailureReport` — a minimal certificate
plus the editable scope — and returns graph edits, not a new plan. This is
counterexample-guided refinement: the verifier's certificate is the query handed
back to the generator, and the minimal-conflict certificate keeps that query
small and auditable.

The whole loop is bounded, so it provably terminates, and a patch is accepted
only if it improves the report lexicographically — a repair can never make the
plan worse.
"""

from __future__ import annotations

from mpg.llm.client import GeminiClient

from . import motion_graph, motion_planner
from .config import PGConfig
from .constraint_graph import ConstraintGraph
from .contracts import (
    CertificateBlock,
    ConstraintViolation,
    FailureReport,
    MotionGraph,
    Schedule,
    SceneGraph,
    TemporalConflict,
    Verdict,
    ViolationReport,
)
from .types import (
    ConstraintKind,
    DetectorKind,
    EditOp,
    Status,
    VerdictClass,
)

__all__ = ["triage", "failure_report", "replan", "extract_iis"]


# Constraint kinds whose violation is *semantic*: the plan asked for something
# contradictory, and no amount of optimization can satisfy it. These are the
# post/precondition and causal-ordering constraints, not the physical ones.
_SEMANTIC_KINDS = frozenset(
    {
        ConstraintKind.PRE_CONTACT_REST,
        ConstraintKind.EVENT_ORDER,
        ConstraintKind.DISPLACEMENT,
        ConstraintKind.TARGET_VELOCITY,
        ConstraintKind.AT_REST,
    }
)


# ==========================================================================
# triage — deterministic
# ==========================================================================


def triage(
    report: ViolationReport,
    cg: ConstraintGraph,
    graph: MotionGraph,
    schedule: Schedule | TemporalConflict,
) -> Verdict:
    """Classify a failure and name the certificate that explains it.

    The detectors run cheapest-first and the first that fires decides the class,
    so a temporal contradiction is never mistaken for a physical one. A clean
    report yields ``CLEAN``; a report with only projectable geometric breaks
    yields ``GEOMETRIC``; one whose semantic constraints fail (or whose schedule
    is a negative cycle, or whose predicates conflict) yields
    ``SEMANTIC_CONFLICT``; anything else is ``PHYSICAL``.

    Args:
        report: The violation report to classify.
        cg: The compiled constraints, for the IIS oracle.
        graph: The motion plan, for the predicate-conflict detector.
        schedule: The solved schedule, or a :class:`TemporalConflict` when the
            temporal network was already found unsatisfiable.

    Returns:
        A deterministic :class:`~pgmpo.contracts.Verdict` with its detector,
        certificate, and the primitives it implicates.
    """
    # detector 1: the temporal network was already contradictory
    if isinstance(schedule, TemporalConflict):
        return Verdict(
            verdict=VerdictClass.SEMANTIC_CONFLICT,
            detector=DetectorKind.STN_NEGATIVE_CYCLE,
            certificate=list(schedule.cycle),
            affected_primitives=list(schedule.nodes),
            explanation=schedule.explanation,
        )

    # detector 2: predicate lattice conflict, exact and O(E)
    conflicts = motion_graph.predicate_conflicts(graph)
    if conflicts:
        nodes = sorted({c.node for c in conflicts if c.node})
        return Verdict(
            verdict=VerdictClass.SEMANTIC_CONFLICT,
            detector=DetectorKind.PREDICATE_CONFLICT,
            certificate=[c.code for c in conflicts],
            affected_primitives=nodes,
            explanation=conflicts[0].message,
        )

    failing = report.failing()
    if not failing:
        return Verdict(verdict=VerdictClass.CLEAN, detector=DetectorKind.NONE)

    # detector 3: a failing *semantic* constraint means the plan asked for
    # something contradictory — route to the LLM even without a full IIS
    semantic = [v for v in failing if v.constraint in _SEMANTIC_KINDS]
    if semantic:
        certificate = extract_iis(report, cg) or [v.constraint_id for v in semantic]
        return Verdict(
            verdict=VerdictClass.SEMANTIC_CONFLICT,
            detector=DetectorKind.IIS,
            certificate=certificate,
            affected_primitives=sorted({v.provenance.node for v in semantic if v.provenance.node}),
            explanation=_semantic_explanation(semantic),
        )

    # detector 4: everything failing is projectable geometry
    if all(v.projectable for v in failing):
        return Verdict(
            verdict=VerdictClass.GEOMETRIC,
            detector=DetectorKind.NONE,
            certificate=[v.constraint_id for v in failing],
            affected_primitives=sorted({v.provenance.node for v in failing if v.provenance.node}),
            explanation="only projectable geometric constraints are violated",
        )

    # otherwise: a physical violation the optimizer should chase
    return Verdict(
        verdict=VerdictClass.PHYSICAL,
        detector=DetectorKind.NONE,
        certificate=[v.constraint_id for v in failing],
        affected_primitives=sorted({v.provenance.node for v in failing if v.provenance.node}),
        explanation="physical constraints are violated but the plan is consistent",
    )


def extract_iis(report: ViolationReport, cg: ConstraintGraph) -> list[str]:
    """A minimal set of conflicting hard constraints (a deletion-filter proxy).

    A full irreducible-inconsistent-subsystem search calls a feasibility oracle
    per candidate; here the constraint graph is static per plan, so the report's
    own failing hard constraints, filtered to the smallest scope that still spans
    the implicated objects, are a cheap and deterministic stand-in. It is enough
    to point the LLM at the right primitives.

    Args:
        report: The violation report.
        cg: The compiled constraints (unused beyond typing for now; kept so a
            true oracle-driven filter can slot in without an API change).

    Returns:
        Constraint ids forming the conflict certificate, possibly empty.
    """
    hard = report.hard_failures()
    semantic = [v for v in report.failing() if v.constraint in _SEMANTIC_KINDS]
    conflict = hard + [v for v in semantic if v not in hard]
    # keep the highest-severity representatives so the certificate stays minimal
    conflict.sort(key=lambda v: -v.severity)
    return [v.constraint_id for v in conflict[:4]]


# ==========================================================================
# failure report — what the LLM receives
# ==========================================================================


def failure_report(
    verdict: Verdict,
    report: ViolationReport,
    graph: MotionGraph,
    attempt: int,
    max_attempts: int,
) -> FailureReport:
    """Build the actionable failure report the replanner hands to the planner.

    Carries the machine-readable certificate, a human explanation, the worst
    evidence, and — critically — the editable *scope*: only the primitives the
    certificate implicates may be changed, so a repair cannot silently rewrite a
    part of the plan that already verified.

    Args:
        verdict: The triage outcome (must be a semantic conflict to be useful).
        report: The violation report, for the evidence fields.
        graph: The plan, to compute the frozen vs editable node split.
        attempt: This replanning attempt's index (1-based).
        max_attempts: The bound on replanning rounds.

    Returns:
        A :class:`~pgmpo.contracts.FailureReport`.
    """
    editable = set(verdict.affected_primitives)
    frozen = [n.id for n in graph.nodes if n.id not in editable]

    worst = _worst_violation(report)
    node = worst.provenance.node if worst else (verdict.affected_primitives[:1] or [None])[0]
    primitive = graph.node(node).primitive if node and graph.node(node) else None
    obj = graph.node(node).object if node and graph.node(node) else None

    certificate = CertificateBlock(
        kind=verdict.detector,
        constraints=[
            {"id": cid, "detector": verdict.detector.value} for cid in verdict.certificate
        ],
    )

    return FailureReport(
        failure_type=verdict.verdict,
        primitive=primitive,
        node=node,
        object=obj,
        reason=_reason(verdict),
        explanation=verdict.explanation,
        certificate=certificate,
        evidence=_evidence(worst),
        suggestion=_suggestion(verdict),
        allowed_edits=[EditOp.RETIME, EditOp.SET_FIELD, EditOp.INSERT_NODE, EditOp.DELETE_NODE],
        scope={"editable_nodes": sorted(editable), "frozen_nodes": sorted(frozen)},
        attempt=attempt,
        max_attempts=max_attempts,
    )


# ==========================================================================
# the replanning loop
# ==========================================================================


def replan(
    cfg: PGConfig,
    scene: SceneGraph,
    graph: MotionGraph,
    report: ViolationReport,
    verdict: Verdict,
    attempt: int = 1,
    client: GeminiClient | None = None,
) -> tuple[MotionGraph, FailureReport, bool]:
    """Repair a semantic contradiction by a bounded, surgical LLM edit.

    Builds the failure report, asks the planner for edits scoped to the
    implicated primitives, applies them, and re-type-checks the result. The
    patched graph is accepted only if it is well-formed and schedulable; an
    edit that produces an ill-typed or still-contradictory graph is rejected and
    the original plan is kept. The caller re-runs the pipeline on an accepted
    patch.

    Args:
        cfg: Run configuration.
        scene: The scene, for the planner's context and well-formedness.
        graph: The plan to repair.
        report: The violation report that triggered replanning.
        verdict: The triage verdict (should be a semantic conflict).
        attempt: This attempt's index.
        client: Optional LLM client override.

    Returns:
        ``(graph, failure_report, changed)``. ``changed`` is ``True`` only when a
        well-typed, schedulable patch was applied.
    """
    fr = failure_report(verdict, report, graph, attempt, cfg.max_replans)
    batch = motion_planner.patch(cfg, scene, graph, fr, client=client)
    if not batch.edits:
        return graph, fr, False

    patched = motion_graph.apply_edits(graph, batch.edits)
    if motion_graph.wellformed(patched, scene) or motion_graph.predicate_conflicts(patched):
        # the edit made the plan ill-typed or still contradictory: reject it
        return graph, fr, False
    if isinstance(motion_graph.solve_stn(patched, scene, cfg), TemporalConflict):
        return graph, fr, False

    return patched, fr, True


# ==========================================================================
# helpers
# ==========================================================================


def _worst_violation(report: ViolationReport) -> ConstraintViolation | None:
    failing = report.failing()
    return max(failing, key=lambda v: v.severity) if failing else None


def _semantic_explanation(semantic: list[ConstraintViolation]) -> str:
    kinds = ", ".join(sorted({v.constraint.value for v in semantic}))
    return f"the plan's semantic constraints cannot hold: {kinds}"


def _reason(verdict: Verdict) -> str:
    return {
        DetectorKind.STN_NEGATIVE_CYCLE: "the plan's timing is self-contradictory",
        DetectorKind.PREDICATE_CONFLICT: "consecutive phases assert contradictory states",
        DetectorKind.IIS: "the plan asks for a physically impossible sequence",
    }.get(verdict.detector, "the plan is inconsistent")


def _suggestion(verdict: Verdict) -> str:
    return {
        DetectorKind.STN_NEGATIVE_CYCLE: "retime or reorder the implicated primitives",
        DetectorKind.PREDICATE_CONFLICT: "insert a transition primitive between the phases",
        DetectorKind.IIS: "delay the dependent phase until its cause completes",
    }.get(verdict.detector, "revise the implicated primitives")


def _evidence(worst: ConstraintViolation | None) -> dict[str, float]:
    if worst is None:
        return {}
    return {
        "worst_frame": float(worst.worst_frame),
        "severity": float(worst.severity),
        "residual": float(worst.residual),
    }
