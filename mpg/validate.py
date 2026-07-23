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

    return float(np.exp(-max(raw, 0.0) / max(sigma, 1e-9)))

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

    worst = 0.0
    diags: list[Diagnostic] = []
    supported = {
        r.src for r in scene.relations if r.type in ("rests_on", "supports")
    }
    for name, frames in plan.items():
        if name not in supported or name not in scene.objects:
            continue

        ref_surface, ref_gap = find_support(
            scene.objects[name].bbox_px, scene.surfaces, unit_px=unit)
        if ref_surface is None:
            continue

        depth = 0.0
        worst_t = 0
        for t, box in enumerate(frames):
            surface, gap = find_support(box, scene.surfaces, unit_px=unit)
            if surface is None:
                continue
            sank = ref_gap - gap
            if sank > depth:
                depth, worst_t = sank, t
        if depth > worst:
            worst = depth
        if depth > 2.0:
            diags.append(Diagnostic(
                code="surface_penetration", severity=Severity.ERROR,
                message=f"{name} sinks {depth:.1f}px below where it was drawn resting",
                object=name, frames=(worst_t, worst_t), observed=round(depth, 2)))
    return MetricScore(
        name="geometry", score=_score(worst, 0.15 * unit), raw=round(worst, 2),
        unit="px", threshold=0.3 * unit, required=True, passed=worst <= 0.3 * unit,
        diagnostics=diags)

def _interaction_ordering(plan, program, unit) -> MetricScore:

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

    diags: list[Diagnostic] = []
    worst = 0.0
    windows = {(w.object, w.phase_index): (w.t0, w.t1) for w in timeline.windows}
    ramp_ids = {s.id for s in scene.surfaces if s.incline_deg >= 8.0}
    on_slope = {r.src for r in scene.relations if r.type == "rests_on" and r.dst in ramp_ids}
    incoming = {l.effect_object for l in program.causal_links}
    for name, prog in program.programs.items():
        if name not in plan:
            continue
        c = _centres(plan[name])
        speed = np.linalg.norm(np.diff(c, axis=0), axis=1)
        for phase in prog.phases:
            if phase.dynamic_type is not DynamicType.PASSIVE:
                continue
            if phase.motion_type in (MotionVerb.FALL, MotionVerb.LAUNCH, MotionVerb.BOUNCE):
                continue
            if phase.target is not None:
                continue
            if name in on_slope or name in incoming:
                continue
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

def _event_frames(plan, program, unit) -> set[int]:
    frames: set[int] = set()
    for link in program.causal_links:
        if link.cause_object not in plan or link.effect_object not in plan:
            continue
        a = np.asarray(plan[link.cause_object])
        b = np.asarray(plan[link.effect_object])
        gaps = [box_gap(list(a[t]), list(b[t])) for t in range(len(a))]
        hit = next((t for t, g in enumerate(gaps) if g <= 0.05 * unit + 3.0), None)
        if hit is not None:
            frames.update({hit - 1, hit, hit + 1})
    return frames

def _smoothness(plan, program, unit) -> MetricScore:
    skip = _event_frames(plan, program, unit)
    worst = 0.0
    for name, frames in plan.items():
        c = _centres(frames)
        if c.shape[0] < 4:
            continue
        jerk = np.diff(c, n=3, axis=0)
        mag = (jerk ** 2).sum(axis=1)
        keep = [i for i in range(len(mag)) if not any(t in skip for t in (i, i + 1, i + 2, i + 3))]
        if not keep:
            continue
        rms = float(np.sqrt(mag[keep].mean()))
        worst = max(worst, rms)
    return MetricScore(
        name="smoothness", score=_score(worst, 0.5 * unit), raw=round(worst, 2),
        unit="px/frame^3", threshold=unit, required=False, passed=worst <= unit)

def _temporal(plan, timeline, unit) -> MetricScore:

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

def _describe_trajectory(plan, unit) -> str:
    lines = []
    for name, frames in plan.items():
        c = _centres(frames)
        net = c[-1] - c[0]
        dist = float(np.linalg.norm(net))
        if dist < 0.3 * unit:
            lines.append(f"{name} stays essentially still.")
            continue
        hor = "right" if net[0] > 0.3 * unit else "left" if net[0] < -0.3 * unit else ""
        ver = "down" if net[1] > 0.3 * unit else "up" if net[1] < -0.3 * unit else ""
        direction = "-".join(d for d in (ver, hor) if d) or "a short distance"
        speed = np.linalg.norm(np.diff(c, axis=0), axis=1)
        moved = np.where(speed > 0.1 * unit)[0]
        onset = int(moved[0]) if len(moved) else 0
        when = f" starting around frame {onset}" if onset > 2 else ""
        lines.append(f"{name} moves {direction} about {dist:.0f}px{when}.")
    return " ".join(lines)

def _caption_consistency(plan, scene, program, unit, cfg, client) -> MetricScore:
    if client is None or cfg.use_mock or not scene.caption:
        return MetricScore(name="caption_consistency", score=1.0, raw=1.0, unit="",
                           threshold=0.5, required=False, passed=True)
    from .program import _CaptionConsistency

    system = (
        "You judge whether an animation matches its caption. You are given the caption and "
        "a plain description of how the objects actually moved. Score 0 to 1 for how well "
        "the movement realizes the caption, and list any mismatch."
    )
    user = f'Caption: "{scene.caption}"\n\nWhat actually happens:\n{_describe_trajectory(plan, unit)}'
    verdict = client.structured("caption_consistency", system, user, _CaptionConsistency,
                                temperature=0.0, seed=19, fallback=None)
    if verdict is None:
        return MetricScore(name="caption_consistency", score=1.0, raw=1.0, unit="",
                           threshold=0.5, required=False, passed=True)
    diags = [Diagnostic(code="caption_mismatch", severity=Severity.WARN, message=m)
             for m in list(verdict.mismatches)[:5]]
    score = float(min(max(verdict.score, 0.0), 1.0))
    return MetricScore(name="caption_consistency", score=score, raw=round(score, 3),
                       unit="", threshold=0.5, required=False, passed=score >= 0.5,
                       diagnostics=diags)

def validate(
    cfg: MPGConfig,
    scene: SceneGraph,
    program: MotionProgram,
    timeline: Timeline,
    geometry: GeometryConstraints,
    proposal: TrajectoryProposal,
    client: object | None = None,
) -> ValidationReport:

    plan = proposal.to_motion_plan()
    unit = float(timeline.scale.unit_px) if timeline else 32.0
    canvas = tuple(scene.canvas_px)

    metrics = [
        _boundary(plan, canvas, unit),
        _geometry(plan, scene, unit),
        _interaction_ordering(plan, program, unit),
        _spontaneous_motion(plan, scene, program, timeline, unit),
        _temporal(plan, timeline, unit),
        _smoothness(plan, program, unit),
        _caption_consistency(plan, scene, program, unit, cfg, client),
    ]

    required = [m for m in metrics if m.required]
    accepted = all(m.passed for m in required)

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
