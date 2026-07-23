
from __future__ import annotations

from typing import Callable

import numpy as np

from .config import MPGConfig
from .contracts import (
    GeometryConstraints,
    MotionProgram,
    SceneGraph,
    SegmentSpec,
    Timeline,
    TrajectoryProposal,
    box_centre,
    box_from_centre,
)
from .types import ConstraintKind, DynamicType, MotionVerb

class _Ctx:

    def __init__(self, cfg, scene, program, timeline, geometry, name, phase, window, state, solved):
        self.cfg = cfg
        self.scene = scene
        self.program = program
        self.timeline = timeline
        self.geometry = geometry
        self.name = name
        self.phase = phase
        self.window = window
        self.centre = state["centre"]
        self.velocity = state["velocity"]
        self.solved = solved
        self.unit = timeline.scale.unit_px
        self.g = timeline.scale.gravity_px_per_frame2

    @property
    def span(self) -> int:
        return max(self.window.t1 - self.window.t0, 1)

    def constraint(self, kind: ConstraintKind):
        for c in self.geometry.constraints:
            if c.kind is kind and self.name in c.objects:
                if c.source_phase in (None, f"{self.name}#{self.phase.index}"):
                    return c
        return None

    def current_surface(self):

        from .perception.surfaces import find_support

        w0, h0 = self.geometry.footprints_px.get(
            self.name, [self.unit, self.unit]
        )
        box = box_from_centre(float(self.centre[0]), float(self.centre[1]), w0, h0)
        surface, _ = find_support(
            box, self.scene.surfaces, canvas_h=self.cfg.canvas[1], unit_px=self.unit
        )
        return surface

    def target_centre(self) -> np.ndarray | None:
        t = self.phase.target
        if t and t in self.scene.objects:
            return np.array(box_centre(self.scene.objects[t].bbox_px), dtype=np.float64)
        return None

    def anchor_position(self) -> np.ndarray | None:
        key = f"{self.name}#{self.phase.index}:"
        for a in self.timeline.anchors:
            if a.id.startswith(key) and a.position_px is not None:
                return np.array(a.position_px, dtype=np.float64)
        return None

    def goal_position(self) -> np.ndarray | None:

        own = self.anchor_position()
        if own is not None:
            return own

        prog = self.program.programs.get(self.name)
        if prog is None:
            return None
        for later in prog.phases:
            if later.index <= self.phase.index:
                continue
            key = f"{self.name}#{later.index}:"
            for a in self.timeline.anchors:
                if a.id.startswith(key) and a.position_px is not None:
                    return np.array(a.position_px, dtype=np.float64)
        return None

    def causal_drive(self) -> np.ndarray | None:

        for link in self.program.causal_links:
            if link.effect_object != self.name:
                continue
            cause = self.scene.objects.get(link.cause_object)
            here = self.scene.objects.get(self.name)
            if cause is None or here is None:
                continue

            v = np.array(box_centre(here.bbox_px)) - np.array(box_centre(cause.bbox_px))
            norm = float(np.linalg.norm(v))
            if norm < 1e-6:
                continue
            axis = v / norm

            speed = self._impact_speed(link.cause_object, axis)
            if speed is None:
                return None

            mass = self.geometry.mass_proxy
            _, vb = _collision_split(
                mass.get(link.cause_object, 1.0),
                mass.get(self.name, 1.0),
                speed,
                self.cfg.restitution,
            )
            return axis * vb
        return None

    def _impact_speed(self, cause: str, axis: np.ndarray) -> float | None:

        path = self.solved.get(cause)
        if path is None or path.shape[0] < 2:
            return None
        t = int(np.clip(self.window.t0, 1, path.shape[0] - 1))
        return float((path[t] - path[t - 1]) @ axis)

def _t(span: int) -> np.ndarray:
    return np.arange(span + 1, dtype=np.float64).reshape(-1, 1)

def _hold(ctx: _Ctx) -> np.ndarray:
    return np.repeat(ctx.centre.reshape(1, 2), ctx.span + 1, axis=0)

def _ballistic(ctx: _Ctx) -> np.ndarray:

    t = _t(ctx.span)
    g = np.array([0.0, ctx.g])
    return ctx.centre + ctx.velocity * t + 0.5 * g * (t**2)

LEVEL_INCLINE_DEG = 5.0

def _along_surface(ctx: _Ctx) -> np.ndarray:

    if ctx.current_surface() is None:
        return _drift(ctx)

    drive = ctx.velocity.copy()
    if float(np.linalg.norm(drive)) < 1e-6:
        received = ctx.causal_drive()
        if received is not None:
            drive = received

    goal = ctx.goal_position()
    path = _integrate_on_surface(ctx, drive, ctx.span)

    if goal is not None:
        travelled = path[-1] - ctx.centre
        wanted = goal - ctx.centre
        dist = float(np.linalg.norm(travelled))
        want = float(np.linalg.norm(wanted))
        if dist > 1e-6 and want > 1e-6 and float(travelled @ wanted) > 0:

            path = ctx.centre + (path - ctx.centre) * (want / dist)
    return path

def _integrate_on_surface(ctx: _Ctx, velocity: np.ndarray, span: int) -> np.ndarray:

    from .perception.surfaces import find_support, surface_gap

    w0, h0 = ctx.geometry.footprints_px.get(ctx.name, [ctx.unit, ctx.unit])
    pos = ctx.centre.copy()
    vel = velocity.copy()
    out = [pos.copy()]

    for _ in range(span):
        box = box_from_centre(float(pos[0]), float(pos[1]), w0, h0)
        surface, gap = find_support(
            box, ctx.scene.surfaces, canvas_h=ctx.cfg.canvas[1], unit_px=ctx.unit
        )

        if surface is None:
            vel = vel + np.array([0.0, ctx.g])
        else:
            axis = np.array(surface.downhill_px, dtype=np.float64)
            normal = np.array(surface.normal_px, dtype=np.float64)
            incline = float(surface.incline_deg)

            if incline >= LEVEL_INCLINE_DEG:
                vel = vel + ctx.g * np.sin(np.radians(incline)) * axis
            else:

                vel = vel * ctx.cfg.friction

            into = float(vel @ normal)
            if into < 0:
                vel = vel - into * normal
            pos = pos - gap * normal

        pos = pos + vel
        out.append(pos.copy())

    return np.stack(out)

def _decel_profile(distance: float, span: int) -> np.ndarray:

    u = np.linspace(0.0, 1.0, span + 1).reshape(-1, 1)
    return distance * (1.0 - (1.0 - u) ** 2)

def _coast_profile(speed: float, span: int, friction: float) -> np.ndarray:

    out = [0.0]
    v = speed
    for _ in range(span):
        out.append(out[-1] + v)
        v *= friction
    return np.array(out, dtype=np.float64).reshape(-1, 1)

def _ease(start: np.ndarray, goal: np.ndarray, span: int) -> np.ndarray:

    u = np.linspace(0.0, 1.0, span + 1).reshape(-1, 1)
    smooth = 10 * u**3 - 15 * u**4 + 6 * u**5
    return start + (goal - start) * smooth

def _drift(ctx: _Ctx) -> np.ndarray:

    out = [ctx.centre.copy()]
    v = ctx.velocity.copy()
    for _ in range(ctx.span):
        out.append(out[-1] + v)
        v = v * ctx.cfg.friction
    return np.stack(out)

def _collision_split(ma: float, mb: float, va: float, e: float) -> tuple[float, float]:

    total = ma + mb
    if total <= 1e-9:
        return va, 0.0
    return va * (ma - e * mb) / total, va * (1.0 + e) * ma / total

def _collide(ctx: _Ctx) -> np.ndarray:

    target = ctx.phase.target
    if target is None or target not in ctx.scene.objects:
        return _drift(ctx)

    goal = ctx.target_centre()
    axis = goal - ctx.centre
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        return _drift(ctx)
    axis = axis / norm

    mass = ctx.geometry.mass_proxy
    ma = mass.get(ctx.name, 1.0)
    mb = mass.get(target, 1.0)
    va = float(ctx.velocity @ axis)

    va_post, _ = _collision_split(ma, mb, va, ctx.cfg.restitution)
    tangent = ctx.velocity - va * axis
    v_post = va_post * axis + tangent

    t = _t(ctx.span)
    return ctx.centre + v_post * t

def _stop(ctx: _Ctx) -> np.ndarray:

    out = [ctx.centre.copy()]
    v = ctx.velocity.copy()
    for k in range(ctx.span):
        v = v * (1.0 - (k + 1) / (ctx.span + 1))
        out.append(out[-1] + v)
    return np.stack(out)

def _steer(ctx: _Ctx) -> np.ndarray:

    goal = ctx.anchor_position()
    if goal is None:
        goal = ctx.target_centre()
    if goal is None:
        return _drift(ctx) if np.linalg.norm(ctx.velocity) > 1e-6 else _hold(ctx)

    target = ctx.phase.target
    if target and target in ctx.scene.objects:
        v = goal - ctx.centre
        d = float(np.linalg.norm(v)) or 1.0
        u = v / d
        fp = ctx.geometry.footprints_px
        ra = 0.5 * (abs(u[0]) * fp[ctx.name][0] + abs(u[1]) * fp[ctx.name][1])
        rb = 0.5 * (abs(u[0]) * fp[target][0] + abs(u[1]) * fp[target][1])
        goal = goal - u * min(ra + rb, d)
    return _ease(ctx.centre, goal, ctx.span)

def _hover(ctx: _Ctx) -> np.ndarray:

    base = _steer(ctx) if ctx.target_centre() is not None else _hold(ctx)
    u = np.linspace(0.0, 1.0, ctx.span + 1).reshape(-1, 1)
    amp = 0.15 * ctx.unit
    wobble = np.hstack([amp * np.sin(2 * np.pi * u), amp * np.sin(4 * np.pi * u) * 0.5])
    return base + wobble

def _swing(ctx: _Ctx) -> np.ndarray:
    c = ctx.constraint(ConstraintKind.PIVOT)
    if c is None:
        return _hold(ctx)
    pivot = np.array(c.params["pivot"], dtype=np.float64)
    length = float(c.params["length_px"])
    rel = ctx.centre - pivot
    theta0 = float(np.arctan2(rel[0], rel[1]))
    u = np.linspace(0.0, 1.0, ctx.span + 1)
    theta = theta0 * np.cos(np.pi * u)
    return pivot + length * np.stack([np.sin(theta), np.cos(theta)], axis=1)

def _orbit(ctx: _Ctx) -> np.ndarray:
    c = ctx.constraint(ConstraintKind.ORBIT)
    if c is None:
        return _hover(ctx)
    centre = np.array(c.params["center"], dtype=np.float64)
    radius = float(c.params["radius_px"])
    rel = ctx.centre - centre
    a0 = float(np.arctan2(rel[1], rel[0]))
    a = a0 + np.linspace(0.0, 2 * np.pi, ctx.span + 1)
    return centre + radius * np.stack([np.cos(a), np.sin(a)], axis=1)

GENERATORS: dict[MotionVerb, Callable[[_Ctx], np.ndarray]] = {
    MotionVerb.REST: _hold,
    MotionVerb.STOP: _stop,
    MotionVerb.FALL: _ballistic,
    MotionVerb.LAUNCH: _ballistic,
    MotionVerb.BOUNCE: _ballistic,
    MotionVerb.ROLL: _along_surface,
    MotionVerb.SLIDE: _along_surface,
    MotionVerb.RIDE: _along_surface,
    MotionVerb.PUSH: _along_surface,
    MotionVerb.CARRY: _along_surface,
    MotionVerb.COLLIDE: _collide,
    MotionVerb.LAND: _ballistic,
    MotionVerb.FLY: _steer,
    MotionVerb.APPROACH: _steer,
    MotionVerb.RETREAT: _steer,
    MotionVerb.HOVER: _hover,
    MotionVerb.SWING: _swing,
    MotionVerb.ROTATE: _swing,
    MotionVerb.ORBIT: _orbit,
    MotionVerb.GRASP: _hold,
    MotionVerb.RELEASE: _drift,
    MotionVerb.DEFORM: _hold,
}

FALLBACK: dict[DynamicType, Callable[[_Ctx], np.ndarray]] = {
    DynamicType.PASSIVE: _ballistic,
    DynamicType.ACTIVE: _steer,
    DynamicType.CONSTRAINED: _along_surface,
}

def _fit_control_points(path: np.ndarray, degree: int) -> np.ndarray:

    n = path.shape[0]
    u = np.linspace(0.0, 1.0, n)
    from math import comb

    basis = np.stack(
        [comb(degree, k) * (u**k) * ((1 - u) ** (degree - k)) for k in range(degree + 1)],
        axis=1,
    )
    ctrl, *_ = np.linalg.lstsq(basis, path, rcond=None)

    ctrl[0], ctrl[-1] = path[0], path[-1]
    return ctrl

def initialize(
    cfg: MPGConfig,
    scene: SceneGraph,
    program: MotionProgram,
    timeline: Timeline,
    geometry: GeometryConstraints,
) -> TrajectoryProposal:

    windows: dict[str, dict[int, object]] = {}
    for w in timeline.windows:
        windows.setdefault(w.object, {})[w.phase_index] = w

    boxes: dict[str, list[list[float]]] = {}
    segments: list[SegmentSpec] = []
    solved: dict[str, np.ndarray] = {}

    for name in _resolution_order(program, geometry):
        obj = scene.objects.get(name)
        if obj is None:
            continue
        prog = program.programs.get(name)
        w0, h0 = geometry.footprints_px.get(name, [obj.bbox_px[2], obj.bbox_px[3]])

        centres = np.repeat(
            np.array(box_centre(obj.bbox_px), dtype=np.float64).reshape(1, 2),
            cfg.num_frames,
            axis=0,
        )

        if prog and prog.phases:
            state = {
                "centre": np.array(box_centre(obj.bbox_px), dtype=np.float64),
                "velocity": np.zeros(2),
            }
            for phase in prog.phases:
                window = windows.get(name, {}).get(phase.index)
                if window is None:
                    continue
                ctx = _Ctx(
                    cfg, scene, program, timeline, geometry, name, phase, window, state, solved
                )
                gen = GENERATORS.get(phase.motion_type) or FALLBACK[phase.dynamic_type]
                path = np.asarray(gen(ctx), dtype=np.float64)

                if path.shape[0] != ctx.span + 1:
                    path = _ease(ctx.centre, path[-1], ctx.span)

                centres[window.t0 : window.t1 + 1] = path
                state["centre"] = path[-1].copy()
                state["velocity"] = (
                    path[-1] - path[-2] if path.shape[0] >= 2 else np.zeros(2)
                )

                degree = int(np.clip(ctx.span, 1, cfg.max_segment_degree))
                ctrl = _fit_control_points(path, degree)
                segments.append(
                    SegmentSpec(
                        object=name,
                        phase_index=phase.index,
                        t0=window.t0,
                        t1=window.t1,
                        degree=degree,
                        ctrl_px=[[float(p[0]), float(p[1])] for p in ctrl],
                        ctrl_logscale=[float(np.log(np.sqrt(w0 * h0)))] * (degree + 1),
                        ctrl_logaspect=[float(np.log(w0 / h0))] * (degree + 1),
                    )
                )
            centres[window.t1 :] = state["centre"]

        solved[name] = centres.copy()
        boxes[name] = [box_from_centre(float(c[0]), float(c[1]), w0, h0) for c in centres]

    for name, obj in scene.objects.items():
        if name in boxes:
            continue
        w0, h0 = geometry.footprints_px.get(name, [obj.bbox_px[2], obj.bbox_px[3]])
        cx, cy = box_centre(obj.bbox_px)
        boxes[name] = [box_from_centre(cx, cy, w0, h0)] * cfg.num_frames

    return TrajectoryProposal(
        sketch=cfg.sketch,
        num_frames=cfg.num_frames,
        segments=segments,
        boxes_px=boxes,
        breakpoints=timeline.breakpoints,
        stage="init",
    )

def _resolution_order(program: MotionProgram, geometry: GeometryConstraints) -> list[str]:

    names = list(program.programs)
    parent: dict[str, str] = {}
    for c in geometry.constraints:
        if c.kind is ConstraintKind.ATTACH and len(c.objects) == 2:
            child, host = c.objects
            parent[child] = host
    for link in program.causal_links:
        parent.setdefault(link.effect_object, link.cause_object)

    ordered: list[str] = []
    seen: set[str] = set()

    def visit(n: str, guard: set[str]) -> None:
        if n in seen or n in guard:
            return
        guard.add(n)
        if n in parent:
            visit(parent[n], guard)
        seen.add(n)
        ordered.append(n)

    for n in names:
        visit(n, set())
    return ordered
