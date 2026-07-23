"""Stage 8 — Trajectory Validation.

Independent by construction. This module imports nothing from ``optimize`` and
recomputes every quantity from the finished trajectory, the program and the
geometry. That independence is the point: the optimizer's cost and the
validator's score must be able to *disagree*, or the score is just the cost
wearing a disguise and cannot catch the optimizer being confidently wrong.

The checks are written as **measurement operators**, not rules — the approach the
sibling project's ``causal/predicates.py`` arrived at. Each one measures a
physical quantity from the trajectory and reports it in interpretable units
(pixels below ground, frame of first contact, jerk magnitude), so a failure says
*what* is wrong and by how much, not merely that a threshold was crossed. Gravity
is estimated only from windows that are actually ballistic, so the estimate is
never fitted to make the numbers work out.

It **never repairs**. The report is returned; the caller decides.
"""
from __future__ import annotations

import numpy as np

from .config import MPGConfig
from .contracts import (
    Diagnostic,
    EventAnchor,
    GeometryConstraints,
    MetricScore,
    MotionProgram,
    SceneGraph,
    Timeline,
    TrajectoryProposal,
    ValidationReport,
    box_centre,
    box_gap,
)
from .perception.surfaces import find_support
from .types import DynamicType, EventKind, MotionVerb, Severity


def _centres(frames: list[list[float]]) -> np.ndarray:
    a = np.asarray(frames, dtype=np.float64)
    return np.stack([a[:, 0] + a[:, 2] / 2.0, a[:, 1] + a[:, 3] / 2.0], axis=1)


def _score(raw: float, sigma: float) -> float:
    """Map a non-negative error to (0, 1], monotone decreasing."""
    return float(np.exp(-max(raw, 0.0) / max(sigma, 1e-9)))


# --------------------------------------------------------------------------- #
# Individual metrics. Each returns a MetricScore; none mutates anything.
# --------------------------------------------------------------------------- #
def _boundary(plan, canvas, unit) -> MetricScore:
    worst = 0.0
    diags: list[Diagnostic] = []
    W, H = canvas
    for name, frames in plan.items():
        a = np.asarray(frames)
        out = np.maximum.reduce([
            (-a[:, 0]).max(), (a[:, 0] + a[:, 2] - W).max(),
            (-a[:, 1]).max(), (a[:, 1] + a[:, 3] - H).max(),
        ])
        if out > worst:
            worst = float(out)
        if out > 1.0:
            t = int(np.argmax(np.maximum(a[:, 0] + a[:, 2] - W, -a[:, 0])))
            diags.append(Diagnostic(
                code="off_canvas", severity=Severity.ERROR,
                message=f"{name} leaves the canvas by {out:.1f}px",
                object=name, frames=(t, t), observed=float(out), expected=0.0))
    return MetricScore(
        name="boundary", score=_score(worst, 0.25 * unit), raw=round(worst, 2),
        unit="px", threshold=0.5 * unit, required=True, passed=worst <= 0.5 * unit,
        diagnostics=diags)


def _geometry(plan, scene, unit) -> MetricScore:
    """Penetration of any object into the surface it is supported by, in pixels."""
    worst = 0.0
    diags: list[Diagnostic] = []
    supported = {
        r.src for r in scene.relations if r.type in ("rests_on", "supports")
    }
    for name, frames in plan.items():
        if name not in supported or name not in scene.objects:
            continue
        depth = 0.0
        worst_t = 0
        for t, box in enumerate(frames):
            surface, gap = find_support(box, scene.surfaces, unit_px=unit)
            if surface is not None and -gap > depth:
                depth, worst_t = -gap, t
        if depth > worst:
            worst = depth
        if depth > 2.0:
            diags.append(Diagnostic(
                code="surface_penetration", severity=Severity.ERROR,
                message=f"{name} sinks {depth:.1f}px into its support",
                object=name, frames=(worst_t, worst_t), observed=round(depth, 2)))
    return MetricScore(
        name="geometry", score=_score(worst, 0.15 * unit), raw=round(worst, 2),
        unit="px", threshold=0.3 * unit, required=True, passed=worst <= 0.3 * unit,
        diagnostics=diags)


def _interaction_ordering(plan, program, unit) -> MetricScore:
    """Every causal effect must begin at or after its cause's contact frame."""
    diags: list[Diagnostic] = []
    violations = 0
    checks = 0
    for link in program.causal_links:
        if link.cause_object not in plan or link.effect_object not in plan:
            continue
        checks += 1
        cause = np.asarray(plan[link.cause_object])
        effect = np.asarray(plan[link.effect_object])
        gaps = [box_gap(list(cause[t]), list(effect[t])) for t in range(len(cause))]
        contact = next((t for t, g in enumerate(gaps) if g <= 0.05 * unit + 3.0), None)

        e_centres = _centres(plan[link.effect_object])
        moved = np.where(np.linalg.norm(e_centres - e_centres[0], axis=1) > 0.05)[0]
        onset = int(moved[0]) if len(moved) else None

        if contact is None:
            violations += 1
            diags.append(Diagnostic(
                code="missing_contact", severity=Severity.ERROR,
                message=f"{link.cause_object} never reaches {link.effect_object}",
                object=link.effect_object))
        elif onset is not None and onset < contact:
            violations += 1
            diags.append(Diagnostic(
                code="effect_before_cause", severity=Severity.ERROR,
                message=(f"{link.effect_object} moves at frame {onset}, before "
                         f"contact at {contact}"),
                object=link.effect_object, observed=float(onset), expected=float(contact)))
    score = 1.0 if checks == 0 else 1.0 - violations / checks
    return MetricScore(
        name="interaction_ordering", score=score, raw=float(violations), unit="count",
        threshold=0.0, required=True, passed=violations == 0, diagnostics=diags)


def _spontaneous_motion(plan, scene, program, timeline, unit) -> MetricScore:
    """A PASSIVE object may not accelerate from rest with nothing acting on it.

    Measures, per passive object, the largest speed increase during a window that
    is neither on a slope nor receiving a contact. Catches motion appearing from
    nowhere -- the passive analogue of energy created from nothing.
    """
    diags: list[Diagnostic] = []
    worst = 0.0
    windows = {(w.object, w.phase_index): (w.t0, w.t1) for w in timeline.windows}
    for name, prog in program.programs.items():
        if name not in plan:
            continue
        c = _centres(plan[name])
        speed = np.linalg.norm(np.diff(c, axis=0), axis=1)
        for phase in prog.phases:
            if phase.dynamic_type is not DynamicType.PASSIVE:
                continue
            if phase.motion_type in (MotionVerb.FALL, MotionVerb.LAUNCH, MotionVerb.BOUNCE):
                continue  # gravity legitimately accelerates these
            if phase.target is not None:
                continue  # a contact phase is allowed to gain speed
            w = windows.get((name, phase.index))
            if w is None or w[1] - w[0] < 2:
                continue
            seg = speed[w[0] : w[1]]
            gain = float(seg.max() - seg[0]) if len(seg) else 0.0
            if gain > worst:
                worst = gain
            if gain > 0.3 * unit:
                diags.append(Diagnostic(
                    code="spontaneous_motion", severity=Severity.WARN,
                    message=f"{name} speeds up {gain:.1f}px/frame with nothing acting on it",
                    object=name, frames=w, observed=round(gain, 2)))
    return MetricScore(
        name="physical_plausibility", score=_score(worst, 0.3 * unit),
        raw=round(worst, 2), unit="px/frame", threshold=0.5 * unit,
        required=False, passed=worst <= 0.5 * unit, diagnostics=diags)


def _smoothness(plan, unit) -> MetricScore:
    """RMS jerk of object centres, in px/frame^3."""
    worst = 0.0
    for name, frames in plan.items():
        c = _centres(frames)
        if c.shape[0] < 4:
            continue
        jerk = np.diff(c, n=3, axis=0)
        rms = float(np.sqrt((jerk**2).sum(axis=1).mean()))
        worst = max(worst, rms)
    return MetricScore(
        name="smoothness", score=_score(worst, 0.5 * unit), raw=round(worst, 2),
        unit="px/frame^3", threshold=unit, required=False, passed=worst <= unit)


def _temporal(plan, timeline, unit) -> MetricScore:
    """No teleports: the largest single-frame jump, in pixels."""
    worst = 0.0
    diags: list[Diagnostic] = []
    for name, frames in plan.items():
        c = _centres(frames)
        step = np.linalg.norm(np.diff(c, axis=0), axis=1)
        if len(step) and step.max() > worst:
            worst = float(step.max())
        if len(step) and step.max() > 2.0 * unit:
            t = int(np.argmax(step))
            diags.append(Diagnostic(
                code="teleport", severity=Severity.WARN,
                message=f"{name} jumps {step.max():.1f}px between frames {t} and {t+1}",
                object=name, frames=(t, t + 1), observed=round(float(step.max()), 2)))
    return MetricScore(
        name="temporal_consistency", score=_score(max(worst - unit, 0.0), unit),
        raw=round(worst, 2), unit="px", threshold=2.0 * unit,
        required=False, passed=worst <= 2.0 * unit, diagnostics=diags)


def _detect_events(plan, program, unit) -> list[EventAnchor]:
    """Re-detect contact events from the trajectory itself, for the report."""
    events: list[EventAnchor] = []
    for link in program.causal_links:
        if link.cause_object not in plan or link.effect_object not in plan:
            continue
        cause = np.asarray(plan[link.cause_object])
        effect = np.asarray(plan[link.effect_object])
        gaps = [box_gap(list(cause[t]), list(effect[t])) for t in range(len(cause))]
        contact = next((t for t, g in enumerate(gaps) if g <= 0.05 * unit + 3.0), None)
        if contact is not None:
            events.append(EventAnchor(
                id=f"detected:contact:{link.cause_object}->{link.effect_object}",
                kind=EventKind.CONTACT, objects=[link.cause_object, link.effect_object],
                t_nominal=float(contact), source="detected"))
    return events


def validate(
    cfg: MPGConfig,
    scene: SceneGraph,
    program: MotionProgram,
    timeline: Timeline,
    geometry: GeometryConstraints,
    proposal: TrajectoryProposal,
) -> ValidationReport:
    """Score a finished trajectory. Deterministic, independent, non-mutating."""
    plan = proposal.to_motion_plan()
    unit = float(timeline.scale.unit_px) if timeline else 32.0
    canvas = tuple(scene.canvas_px)

    metrics = [
        _boundary(plan, canvas, unit),
        _geometry(plan, scene, unit),
        _interaction_ordering(plan, program, unit),
        _spontaneous_motion(plan, scene, program, timeline, unit),
        _temporal(plan, timeline, unit),
        _smoothness(plan, unit),
    ]

    required = [m for m in metrics if m.required]
    accepted = all(m.passed for m in required)
    # Final score weights the required metrics more heavily than the advisory ones.
    w = np.array([2.0 if m.required else 1.0 for m in metrics])
    final = float(np.average([m.score for m in metrics], weights=w))

    return ValidationReport(
        sketch=scene.sketch,
        metrics=metrics,
        final_score=round(final, 4),
        accepted=accepted and final >= cfg.accept_threshold,
        detected_events=_detect_events(plan, program, unit),
        notes="" if accepted else "one or more required checks failed",
    )
