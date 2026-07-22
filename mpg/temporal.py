"""Stage 4 — Temporal Calibration.

Turns a Motion Program's semantics into an executable timeline. It emits no
coordinates: its outputs are frame windows, a scene scale, and soft event
anchors saying roughly when things should happen.

Scene scale is **normalization, not measurement**. Pixel space has no metre and
no second, so a hard-coded gravity constant would be meaningless. Instead
gravity is solved from the drop the program actually has to cover in the frames
allotted to it, which makes every downstream weight scale-free.

Anchors are soft on purpose -- the optimizer may move a contact by a frame if
the geometry demands it. The single exception is causal ordering: an effect must
not precede its cause, and that is enforced later as a projection rather than a
penalty, because as a penalty it simply loses to the smoothness term and the
pushed object creeps forward before it is struck.
"""
from __future__ import annotations

import numpy as np

from .config import MPGConfig
from .contracts import (
    EventAnchor,
    GeometryConstraints,
    MotionProgram,
    PhaseWindow,
    SceneGraph,
    SceneScale,
    Timeline,
    box_centre,
)
from .scene import scene_unit_px
from .types import (
    INSTANTANEOUS_VERBS,
    SECOND_ORDER_VERBS,
    ConstraintKind,
    DynamicType,
    EventKind,
    ExpectedOutcome,
    MotionVerb,
)

_OUTCOME_TO_EVENT = {
    ExpectedOutcome.CONTACT: EventKind.CONTACT,
    ExpectedOutcome.LANDING: EventKind.LANDING,
    ExpectedOutcome.APEX: EventKind.PEAK,
    ExpectedOutcome.REST: EventKind.REST,
    ExpectedOutcome.SEPARATION: EventKind.SEPARATION,
    ExpectedOutcome.CYCLE_COMPLETE: EventKind.ORBIT_COMPLETION,
    ExpectedOutcome.ATTACHMENT: EventKind.GRASP,
    ExpectedOutcome.DETACHMENT: EventKind.RELEASE,
}


def _min_frames(verb: MotionVerb) -> int:
    if verb in INSTANTANEOUS_VERBS:
        return 1
    if verb in SECOND_ORDER_VERBS:
        return 3  # an acceleration needs a second difference to exist
    return 2


def allocate_windows(
    phases: list, num_frames: int, obj: str
) -> list[PhaseWindow]:
    """Split ``num_frames - 1`` transitions among phases by relative duration.

    Largest-remainder apportionment, so the frames sum exactly and no phase is
    starved below the minimum its motion needs to be expressible at all.
    """
    total = float(sum(p.relative_duration for p in phases)) or 1.0
    budget = max(num_frames - 1, len(phases))

    mins = [_min_frames(p.motion_type) for p in phases]
    if sum(mins) > budget:  # more phases than frames: shrink proportionally
        mins = [max(1, int(m * budget / sum(mins))) for m in mins]

    exact = [p.relative_duration / total * budget for p in phases]
    counts = [max(m, int(np.floor(e))) for m, e in zip(mins, exact)]

    # Largest-remainder correction so the windows tile the clip exactly.
    while sum(counts) != budget:
        if sum(counts) < budget:
            rema = [e - c for e, c in zip(exact, counts)]
            counts[int(np.argmax(rema))] += 1
        else:
            slack = [c - m for c, m in zip(counts, mins)]
            if max(slack) <= 0:
                break
            over = [(c - e) if s > 0 else -np.inf for c, e, s in zip(counts, exact, slack)]
            counts[int(np.argmax(over))] -= 1

    windows: list[PhaseWindow] = []
    t = 0
    for phase, count, m in zip(phases, counts, mins):
        t0, t1 = t, min(t + count, num_frames - 1)
        windows.append(
            PhaseWindow(
                object=obj,
                phase_index=phase.index,
                t_start=float(t0),
                t_end=float(t1),
                t0=int(t0),
                t1=int(t1),
                min_frames=int(m),
            )
        )
        t = t1
    if windows:
        windows[-1].t1 = num_frames - 1
        windows[-1].t_end = float(num_frames - 1)
    return windows


def _solve_gravity(
    cfg: MPGConfig,
    scene: SceneGraph,
    program: MotionProgram,
    windows: dict[str, list[PhaseWindow]],
) -> float:
    """Gravity in px/frame^2, from the largest fall the program has to perform.

    If the program contains no gravity-driven phase this returns a benign default
    that nothing consumes -- better than asserting a constant the scene would not
    corroborate.
    """
    candidates: list[float] = []
    for name, prog in program.programs.items():
        obj = scene.objects.get(name)
        if obj is None:
            continue
        wins = {w.phase_index: w for w in windows.get(name, [])}

        for phase in prog.phases:
            window = wins.get(phase.index)
            if window is None:
                continue
            span = max(window.t1 - window.t0, 1)

            # A free fall must cover the drop beneath it: d = g t^2 / 2.
            if phase.dynamic_type is DynamicType.PASSIVE and phase.motion_type in (
                MotionVerb.FALL,
                MotionVerb.LAUNCH,
                MotionVerb.BOUNCE,
            ):
                drop = _drop_distance(scene, obj)
                if drop > 0:
                    candidates.append(2.0 * drop / float(span * span))

            # Motion down a slope must cover the distance to wherever the
            # program says it ends up: d = g sin(t) n^2 / 2. Solving for g here
            # is what keeps the scene self-consistent -- an assumed constant
            # would leave the object stranded halfway to the contact it is
            # supposed to make.
            if phase.motion_type in (MotionVerb.ROLL, MotionVerb.SLIDE):
                reach = _reach_distance(scene, program, windows, name, phase, wins)
                if reach is not None:
                    distance, frames, incline = reach
                    sin_t = float(np.sin(np.radians(incline)))
                    if distance > 0 and sin_t > 1e-3 and frames > 0:
                        candidates.append(2.0 * distance / (sin_t * float(frames * frames)))

    if candidates:
        # The largest requirement wins: a smaller g would leave that motion
        # short of its target, which is a worse failure than arriving early.
        return float(max(candidates))
    # Nothing falls: derive a scale-consistent default so any later use is sane.
    return 2.0 * (cfg.fall_fraction * cfg.canvas[1]) / max((cfg.num_frames - 1) ** 2, 1)


def _reach_distance(
    scene: SceneGraph, program: MotionProgram, windows, name: str, phase, wins
) -> tuple[float, int, float] | None:
    """How far a sliding phase must travel, over how many frames, on what slope.

    Looks ahead to the next phase of the same object that has a positional
    destination -- typically the contact it is rolling toward. Returns
    ``(distance_px, frames, incline_deg)``, or ``None`` when nothing downstream
    pins a destination and the motion is therefore unconstrained.
    """
    obj = scene.objects.get(name)
    if obj is None:
        return None

    surface = _supporting_surface(scene, name)
    if surface is None:
        return None

    start = np.array(box_centre(obj.bbox_px), dtype=np.float64)
    phases = program.programs[name].phases

    for later in phases:
        if later.index < phase.index:
            continue
        target = later.target
        if not target or target not in scene.objects:
            continue

        other = scene.objects[target]
        goal = np.array(box_centre(other.bbox_px), dtype=np.float64)
        v = goal - start
        dist = float(np.linalg.norm(v))
        if dist < 1e-6:
            continue

        u = v / dist
        # Stop where the two footprints touch, not at the target's centre.
        ra = 0.5 * (abs(u[0]) * obj.bbox_px[2] + abs(u[1]) * obj.bbox_px[3])
        rb = 0.5 * (abs(u[0]) * other.bbox_px[2] + abs(u[1]) * other.bbox_px[3])
        travel = max(dist - (ra + rb), 0.0)

        window_end = wins.get(later.index)
        start_window = wins.get(phase.index)
        if window_end is None or start_window is None:
            continue
        frames = max(window_end.t1 - start_window.t0, 1)
        return travel, frames, float(surface.incline_deg)
    return None


def _supporting_surface(scene: SceneGraph, name: str):
    for rel in scene.relations:
        if rel.type == "rests_on" and rel.src == name:
            for s in scene.surfaces:
                if s.id == rel.dst:
                    return s
    return None


def _drop_distance(scene: SceneGraph, obj) -> float:
    """Vertical distance from an object's bottom to the surface beneath it."""
    x, y, w, h = obj.bbox_px
    bottom_x, bottom_y = x + w / 2.0, y + h
    best = 0.0
    for s in scene.surfaces:
        a, b = np.asarray(s.p0_px), np.asarray(s.p1_px)
        if abs(b[0] - a[0]) < 1e-9:
            continue
        t = (bottom_x - a[0]) / (b[0] - a[0])
        if 0.0 <= t <= 1.0:
            y_hit = a[1] + t * (b[1] - a[1])
            best = max(best, float(y_hit - bottom_y))
    return best


def calibrate(
    cfg: MPGConfig,
    scene: SceneGraph,
    program: MotionProgram,
    geometry: GeometryConstraints | None = None,
) -> Timeline:
    """Build the timeline for one scene."""
    windows: dict[str, list[PhaseWindow]] = {}
    for name, prog in program.programs.items():
        if prog.phases:
            windows[name] = allocate_windows(prog.phases, cfg.num_frames, name)

    unit_px = scene_unit_px(scene.objects, cfg.canvas)
    scale = SceneScale(
        unit_px=float(unit_px),
        basis="median_object_extent",
        gravity_px_per_frame2=float(_solve_gravity(cfg, scene, program, windows)),
        confidence=1.0 if scene.objects else 0.3,
    )

    anchors: list[EventAnchor] = []
    dynamics: dict[str, DynamicType] = {}
    breakpoints: dict[str, list[int]] = {}

    for name, prog in program.programs.items():
        wins = {w.phase_index: w for w in windows.get(name, [])}
        for phase in prog.phases:
            window = wins.get(phase.index)
            if window is None:
                continue
            dynamics[f"{name}#{phase.index}"] = phase.dynamic_type

            kind = _OUTCOME_TO_EVENT.get(phase.expected_outcome)
            if kind is None:
                continue
            anchors.append(
                EventAnchor(
                    id=f"{name}#{phase.index}:{kind.value}",
                    kind=kind,
                    objects=[name] + ([phase.target] if phase.target else []),
                    t_nominal=float(window.t1),
                    t_sigma=1.5,
                    position_px=_anchor_position(scene, name, phase, kind),
                    position_sigma_px=0.25 * unit_px,
                    hardness="soft",
                    source="program",
                )
            )
        bps = sorted({w.t1 for w in windows.get(name, [])} - {cfg.num_frames - 1})
        breakpoints[name] = _sanitize_breakpoints(bps, cfg.num_frames)

    # Causal links get a hard anchor: the projection that enforces "no effect
    # before its cause" needs a definite frame to key on.
    for link in program.causal_links:
        wins = {w.phase_index: w for w in windows.get(link.cause_object, [])}
        window = wins.get(link.cause_phase)
        if window is None:
            continue
        anchors.append(
            EventAnchor(
                id=f"causal:{link.cause_object}#{link.cause_phase}->{link.effect_object}",
                kind=EventKind.CONTACT,
                objects=[link.cause_object, link.effect_object],
                t_nominal=float(window.t1),
                t_sigma=1.0,
                hardness="hard",
                source="program",
            )
        )

    return Timeline(
        sketch=scene.sketch,
        num_frames=cfg.num_frames,
        scale=scale,
        windows=[w for ws in windows.values() for w in ws],
        anchors=anchors,
        dynamics_class=dynamics,
        breakpoints=breakpoints,
    )


def _anchor_position(scene: SceneGraph, name: str, phase, kind: EventKind) -> list[float] | None:
    """Where an event should happen, when geometry determines it."""
    obj = scene.objects.get(name)
    if obj is None:
        return None

    if kind is EventKind.CONTACT and phase.target in scene.objects:
        target = scene.objects[phase.target]
        ca = np.array(box_centre(obj.bbox_px))
        cb = np.array(box_centre(target.bbox_px))
        v = cb - ca
        dist = float(np.linalg.norm(v)) or 1.0
        u = v / dist
        # Stop where the boxes just touch along the approach axis.
        ra = 0.5 * abs(u[0]) * obj.bbox_px[2] + 0.5 * abs(u[1]) * obj.bbox_px[3]
        rb = 0.5 * abs(u[0]) * target.bbox_px[2] + 0.5 * abs(u[1]) * target.bbox_px[3]
        p = cb - u * (ra + rb)
        return [float(p[0]), float(p[1])]

    if kind is EventKind.LANDING:
        drop = _drop_distance(scene, obj)
        if drop > 0:
            cx, cy = box_centre(obj.bbox_px)
            return [float(cx), float(cy + drop)]
    return None


def _sanitize_breakpoints(bps: list[int], num_frames: int, min_gap: int = 2) -> list[int]:
    """Drop breakpoints too close together to carry a distinct segment."""
    out: list[int] = []
    for b in sorted(bps):
        if b <= 0 or b >= num_frames - 1:
            continue
        if out and b - out[-1] < min_gap:
            continue
        out.append(int(b))
    return out
