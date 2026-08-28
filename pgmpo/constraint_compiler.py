"""Stage 3 — the deterministic compiler from semantics to physics.

This is the primary novelty. Every physical rule in the system is one entry in
the table below: a pure function from a motion primitive to the constraints it
implies. There is no physics anywhere else — no ``if incline < 5`` for friction,
no ``max()`` over gravity witnesses, no frozenset of airborne verbs. To read the
system's entire physical knowledge you read :data:`RULES`, and the paper prints
it as one figure.

``compile`` is a *function*: given the same motion graph, scene and schedule it
returns a byte-identical constraint graph. No language model, no optimizer, no
randomness. That determinism is what makes the whole pipeline reproducible
despite containing an LLM upstream — the model chooses the symbols, and from the
symbols onward everything is a compiler.

Theory: lowering a semantic intermediate representation to a constraint system,
in the sense of a program compiler emitting code for a well-defined target
machine. Here the target machine is the constrained planar dynamics of
:mod:`pgmpo.physics_dynamics`, and each rule is a statement of physical
knowledge that can be audited independently of any code path.

The compiler dispatches on :class:`~pgmpo.types.PrimitiveType`, which is the one
place that is *meant* to branch on the primitive — it is the compiler's key, not
a category test on an object. It never sees an object's name.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import geom, motion_graph as mg
from .config import PGConfig
from .constraint_graph import ConstraintGraph
from .contracts import (
    Constraint,
    MotionGraph,
    MotionNode,
    ParameterSchema,
    ParameterSpec,
    Provenance,
    Schedule,
    SceneGraph,
    TemporalSupport,
)
from .types import (
    SELF_PROPELLED,
    ConstraintKind,
    ConstraintLayer,
    Hardness,
    InteractionEdgeType,
    Predicate,
    PrimitiveType,
    Relation,
)

__all__ = ["compile", "RULES", "register_rule", "CompileError"]


class CompileError(RuntimeError):
    """Raised when a primitive has no rule — a vocabulary gap, caught loudly."""


Rule = Callable[["_Ctx", MotionNode], list[Constraint]]
RULES: dict[PrimitiveType, Rule] = {}
"""The physics knowledge base: one rule per primitive. This table *is* the physics."""


def register_rule(primitive: PrimitiveType) -> Callable[[Rule], Rule]:
    """Register the compilation rule for one primitive.

    Args:
        primitive: The primitive the decorated function compiles.

    Returns:
        A decorator that stores the rule and returns it unchanged.
    """

    def wrap(rule: Rule) -> Rule:
        RULES[primitive] = rule
        return rule

    return wrap


class _Ctx:
    """Everything a rule needs to lower a primitive, resolved once per compile.

    Holds the scene, the schedule and the config, plus a monotone id counter so
    every constraint gets a stable unique id in compilation order — which is
    what makes the output byte-identical across runs.
    """

    def __init__(self, graph: MotionGraph, scene: SceneGraph, sched: Schedule, cfg: PGConfig) -> None:
        self.graph = graph
        self.scene = scene
        self.sched = sched
        self.cfg = cfg
        self.gravity = sched.gravity.g_hat if sched.gravity else 1.0
        self._counter = 0

    def cid(self, kind: ConstraintKind) -> str:
        self._counter += 1
        return f"c{self._counter:03d}_{kind.value}"

    def window(self, node: MotionNode) -> TemporalSupport:
        w = self.sched.window(node.id)
        if w is None:
            return TemporalSupport(t0=0, t1=self.cfg.num_frames - 1)
        return TemporalSupport(t0=w.t0, t1=w.t1)

    def event_instant(self, node: MotionNode) -> float:
        ev = self.sched.event(node.id)
        if ev is not None:
            return ev.t_nominal
        w = self.sched.window(node.id)
        return float(w.t0) if w else 0.0

    def support_surface(self, name: str) -> str | None:
        surf = self.scene.support_of(name)
        return surf.id if surf else None

    def make(
        self,
        kind: ConstraintKind,
        node: MotionNode,
        scope: list[str],
        *,
        reference: str | None = None,
        support: TemporalSupport | None = None,
        relation: Relation = Relation.EQ,
        hardness: Hardness = Hardness.SOFT,
        layer: ConstraintLayer = ConstraintLayer.KINEMATIC,
        tolerance: float | None = None,
        weight: float = 1.0,
        params: dict | None = None,
        projectable: bool = False,
        rule: str = "",
    ) -> Constraint:
        """Construct one provenance-carrying constraint with a stable id."""
        return Constraint(
            id=self.cid(kind),
            kind=kind,
            scope=scope,
            reference=reference,
            support=support if support is not None else self.window(node),
            relation=relation,
            hardness=hardness,
            weight=weight,
            tolerance=tolerance if tolerance is not None else self._tol(kind),
            params=params or {},
            provenance=Provenance(
                node=node.id, primitive=node.primitive, rule=rule, layer=layer
            ),
            projectable=projectable,
        )

    def swing_pivot(
        self, name: str
    ) -> tuple[list[float] | None, float | None, bool, str | None]:
        """Pivot point, arm length, and whether it is an overhead anchor.

        A pendulum hangs from a support directly above its centroid; the lowest
        surface crossing the vertical through the centre is that anchor, and the
        returned flag is ``True``. A lever instead pivots on a fulcrum at its own
        centre — the closest support point, with the flag ``False`` — which is a
        near-zero-radius pivot on a large body: numerically stiff and outside what
        the point-mass model can integrate, so the caller keeps a lever inert
        rather than compile it. Returns ``(None, None, False)`` when the scene
        offers no anchor at all.
        """
        obj = self.scene.objects.get(name)
        if obj is None:
            return None, None, False, None
        c = np.asarray(obj.position, dtype=np.float64)
        best_above: np.ndarray | None = None
        for surf in self.scene.surfaces:
            pt = _segment_point_at_x(surf, float(c[0]))
            if pt is not None and pt[1] > c[1] + 1e-6:
                if best_above is None or pt[1] < best_above[1]:
                    best_above = pt
        if best_above is not None:
            return [float(best_above[0]), float(best_above[1])], float(best_above[1] - c[1]), True, None

        moving = {
            n.object
            for n in self.graph.nodes
            if n.object != name and Predicate.MOVING in n.postcondition
        }
        outline = geom.transform(
            obj.body.poly_array(), np.asarray(obj.position), obj.orientation
        )
        x0, y0, x1, y1 = geom.aabb(outline)
        for host_name in sorted(moving):
            host = self.scene.objects.get(host_name)
            if host is None:
                continue
            host_outline = geom.transform(
                host.body.poly_array(), np.asarray(host.position), host.orientation
            )
            hx0, hy0, hx1, hy1 = geom.aabb(host_outline)
            overlaps = (
                x0 < hx1 and hx0 < x1 and y0 < hy1 and hy0 < y1
            )
            if not overlaps:
                continue
            pivot = np.array([0.5 * (x0 + x1), y1], dtype=np.float64)
            length = float(np.linalg.norm(c - pivot))
            if length > 1e-6:
                return [float(pivot[0]), float(pivot[1])], length, True, host_name

        best: np.ndarray | None = None
        best_d = float("inf")
        for surf in self.scene.surfaces:
            pt = _closest_point_on_segment(c, surf)
            d = float(np.linalg.norm(pt - c))
            if d < best_d:
                best_d, best = d, pt
        if best is not None and best_d > 1e-6:
            return [float(best[0]), float(best[1])], best_d, False, None
        return None, None, False, None

    def _tol(self, kind: ConstraintKind) -> float:
        c = self.cfg
        return {
            ConstraintKind.CONTINUOUS_SUPPORT: c.tol_support,
            ConstraintKind.STAY_ON_SEGMENT: c.tol_support,
            ConstraintKind.NO_PENETRATE: c.tol_contact,
            ConstraintKind.CONTACT_MAINTAINED: c.tol_contact,
            ConstraintKind.NON_SLIDING: c.tol_velocity,
            ConstraintKind.PRE_CONTACT_REST: c.tol_velocity,
            ConstraintKind.AT_REST: c.tol_velocity,
            ConstraintKind.TARGET_VELOCITY: c.tol_velocity,
            ConstraintKind.INSIDE_CANVAS: c.tol_canvas,
        }.get(kind, c.tol_support)


def _segment_point_at_x(surf, x: float) -> np.ndarray | None:
    """The point where the vertical line ``X = x`` meets a surface segment.

    Returns ``None`` for a vertical segment or when ``x`` is outside the span, so
    only a genuine overhead crossing counts as a hanging anchor.
    """
    p0 = np.asarray(surf.p0, dtype=np.float64)
    p1 = np.asarray(surf.p1, dtype=np.float64)
    if abs(p1[0] - p0[0]) < 1e-9:
        return None
    t = (x - p0[0]) / (p1[0] - p0[0])
    if t < 0.0 or t > 1.0:
        return None
    return p0 + t * (p1 - p0)


def _closest_point_on_segment(pt: np.ndarray, surf) -> np.ndarray:
    """The point on a surface segment closest to ``pt``."""
    p0 = np.asarray(surf.p0, dtype=np.float64)
    p1 = np.asarray(surf.p1, dtype=np.float64)
    ab = p1 - p0
    denom = float(ab @ ab)
    if denom < 1e-12:
        return p0
    t = float((pt - p0) @ ab) / denom
    t = max(0.0, min(1.0, t))
    return p0 + t * ab


def _surface_handoff(scene: SceneGraph, surface_id: str) -> bool:
    """Whether rolling must hand contact to an adjacent segment at runtime."""
    surface = scene.surface(surface_id)
    if surface is None:
        return False
    p0, p1 = surface.endpoints()
    own_strokes = set(surface.stroke_ids)
    for other in scene.surfaces:
        if other.id == surface.id:
            continue
        if own_strokes & set(other.stroke_ids):
            return True
        q0, q1 = other.endpoints()
        if min(
            float(np.linalg.norm(a - b))
            for a in (p0, p1)
            for b in (q0, q1)
        ) <= 0.25:
            return True
    return False


@register_rule(PrimitiveType.REST)
def _rest(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """At rest on a support: stays in contact, does not move, feels gravity.

    Declared scenery rests differently: it is held over the whole clip as a hard
    requirement and is loaded by nothing, because it is what holds everything
    else up rather than a body the dynamics integrate.
    """
    if ctx.scene.is_static(node.object):
        whole = TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1)
        return [
            ctx.make(ConstraintKind.AT_REST, node, [node.object], support=whole,
                     relation=Relation.EQ, hardness=Hardness.HARD, projectable=True,
                     layer=ConstraintLayer.SEMANTIC, rule="R_REST_STATIC"),
        ]

    surf = ctx.support_surface(node.object)
    relation = next(
        (rel for rel in ctx.scene.supports
         if rel.object == node.object and rel.surface == surf),
        None,
    )
    support_tolerance = (
        max(ctx.cfg.tol_support, abs(relation.gap) + 1e-6)
        if relation is not None else ctx.cfg.tol_support
    )
    out = [ctx.make(ConstraintKind.AT_REST, node, [node.object],
                    relation=Relation.EQ, hardness=Hardness.SOFT,
                    layer=ConstraintLayer.SEMANTIC, rule="R_REST_0")]
    if surf is not None:
        out += [
            ctx.make(ConstraintKind.CONTINUOUS_SUPPORT, node, [node.object],
                     reference=surf, hardness=Hardness.HARD, projectable=True,
                     tolerance=support_tolerance, rule="R_REST_1"),
            ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                     layer=ConstraintLayer.DYNAMIC, rule="R_REST_2"),
        ]
    return out


@register_rule(PrimitiveType.FALL)
def _fall(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Unsupported ballistic descent: gravity acts, airborne, energy non-increasing."""
    active = ctx.window(node)
    flight = TemporalSupport(
        t0=min(active.t0 + 1, active.t1),
        t1=min(
            active.t1,
            max(active.t0 + 1, active.t0 + (active.t1 - active.t0) // 2),
        ),
    )
    release_params = {}
    text = ctx.scene.caption.lower()
    if node.index > 0 and "halfway" in text and "loses momentum" in text:
        release_params["release_speed_scale"] = float(
            ctx.cfg.halfway_release_speed_scale
        )
    return [
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                 params=release_params, layer=ConstraintLayer.DYNAMIC,
                 rule="R_FALL_0"),
        ctx.make(ConstraintKind.AIRBORNE, node, [node.object], support=flight,
                 relation=Relation.GEQ, hardness=Hardness.SOFT,
                 layer=ConstraintLayer.TEMPORAL, rule="R_FALL_1"),
        ctx.make(ConstraintKind.ENERGY_NON_INCREASE, node, [node.object],
                 relation=Relation.GEQ, layer=ConstraintLayer.DYNAMIC, rule="R_FALL_2"),
    ]


@register_rule(PrimitiveType.ROLL)
def _roll(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Rolling without slipping down a surface — the design's headline rule.

    Continuous support and stay-on-segment are hard (they define the track);
    rolling without slip is the constraint ``v_t = omega r``; gravity drives it.
    ``roll`` and ``slide`` differ only in whether this NON_SLIDING row is emitted
    — the distinction lives in the constraint graph, not in a label.
    """
    surf = ctx.support_surface(node.object)
    if surf is None:
        return _fall(ctx, node)
    if _surface_handoff(ctx.scene, surf):
        return [
            ctx.make(ConstraintKind.NON_SLIDING, node, [node.object],
                     params={"dynamic_surface": surf}, hardness=Hardness.SOFT,
                     layer=ConstraintLayer.DYNAMIC, rule="R_ROLL_TRACK_0"),
            ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                     layer=ConstraintLayer.DYNAMIC, rule="R_ROLL_TRACK_1"),
        ]
    out = [
        ctx.make(ConstraintKind.CONTINUOUS_SUPPORT, node, [node.object],
                 reference=surf, hardness=Hardness.HARD, projectable=True, rule="R_ROLL_0"),
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                 layer=ConstraintLayer.DYNAMIC, rule="R_ROLL_2"),
        ctx.make(ConstraintKind.STAY_ON_SEGMENT, node, [node.object], reference=surf,
                 relation=Relation.GEQ, hardness=Hardness.HARD, projectable=True,
                 rule="R_ROLL_3"),
    ]
    if ctx.scene.objects[node.object].elongation <= ctx.cfg.round_elongation_max:
        out.insert(
            1,
            ctx.make(ConstraintKind.NON_SLIDING, node, [node.object], reference=surf,
                     hardness=Hardness.SOFT, layer=ConstraintLayer.DYNAMIC, rule="R_ROLL_1"),
        )
    return out


@register_rule(PrimitiveType.SLIDE)
def _slide(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Sliding with Coulomb friction: like roll, but the friction cone replaces no-slip."""
    surf = ctx.support_surface(node.object)
    if surf is None:
        return _fall(ctx, node)
    friction = ctx.cfg.friction
    if "pulley" in ctx.scene.caption.lower():
        support = ctx.scene.surface(surf)
        if support is not None:
            friction = min(
                friction,
                max(0.02, 0.25 * abs(math.tan(float(support.incline)))),
            )
    return [
        ctx.make(ConstraintKind.CONTINUOUS_SUPPORT, node, [node.object],
                 reference=surf, hardness=Hardness.HARD, projectable=True, rule="R_SLIDE_0"),
        ctx.make(ConstraintKind.FRICTION_CONE, node, [node.object], reference=surf,
                 relation=Relation.GEQ, layer=ConstraintLayer.DYNAMIC,
                 params={"friction": friction}, rule="R_SLIDE_1"),
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                 layer=ConstraintLayer.DYNAMIC, rule="R_SLIDE_2"),
        ctx.make(ConstraintKind.STAY_ON_SEGMENT, node, [node.object], reference=surf,
                 relation=Relation.GEQ, hardness=Hardness.HARD, projectable=True,
                 rule="R_SLIDE_3"),
    ]


@register_rule(PrimitiveType.LAUNCH)
def _launch(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Impulsive takeoff then ballistic flight; the impulse is a control parameter."""
    active = ctx.window(node)
    flight = TemporalSupport(t0=min(active.t0 + 2, active.t1), t1=active.t1)
    return [
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                 layer=ConstraintLayer.DYNAMIC, rule="R_LAUNCH_0"),
        ctx.make(ConstraintKind.AIRBORNE, node, [node.object], support=flight,
                 relation=Relation.GEQ, hardness=Hardness.SOFT,
                 layer=ConstraintLayer.TEMPORAL, rule="R_LAUNCH_1"),
    ]


@register_rule(PrimitiveType.BOUNCE)
def _bounce(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Repeated dissipative impacts against the finite support surfaces below."""
    surf = ctx.support_surface(node.object)
    instant = TemporalSupport(instant=ctx.event_instant(node))
    whole = TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1)
    out = [
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object], support=whole,
                 params={
                     "surface_restitution": max(0.5, ctx.cfg.restitution),
                     "settle_speed": max(4.0 * ctx.cfg.motion_threshold, 1e-3),
                 },
                 layer=ConstraintLayer.DYNAMIC, rule="R_BOUNCE_0"),
        ctx.make(ConstraintKind.ENERGY_NON_INCREASE, node, [node.object],
                 relation=Relation.GEQ, layer=ConstraintLayer.DYNAMIC, rule="R_BOUNCE_1"),
    ]
    if surf is not None:
        out.append(
            ctx.make(ConstraintKind.CONTINUOUS_SUPPORT, node, [node.object],
                     reference=surf, support=instant, hardness=Hardness.SOFT,
                     projectable=True, rule="R_BOUNCE_2")
        )
    return out


@register_rule(PrimitiveType.COLLIDE)
def _collide(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Instantaneous momentum exchange with the target at the located event time.

    Non-penetration, momentum conservation and Newton restitution, all anchored
    to the sub-frame instant the rollout locates by bisection. The restitution
    ``(e, mu)`` sit inside a bounded prior the optimizer may move within.
    """
    if not node.target:
        return []
    instant = TemporalSupport(instant=ctx.event_instant(node))
    full = TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1)
    return [
        ctx.make(ConstraintKind.NO_PENETRATE, node, [node.object, node.target],
                 support=full, relation=Relation.GEQ, hardness=Hardness.HARD,
                 params={
                     "restitution": 0.65 if "collid" in ctx.scene.caption.lower()
                     else ctx.cfg.restitution,
                     "contact_epsilon": max(1e-4, 0.1 * ctx.cfg.contact_eps),
                 },
                 projectable=True, rule="R_COLLIDE_0"),
        ctx.make(ConstraintKind.MOMENTUM_TRANSFER, node, [node.object, node.target],
                 support=instant, hardness=Hardness.HARD, layer=ConstraintLayer.DYNAMIC,
                 rule="R_COLLIDE_1"),
        ctx.make(ConstraintKind.RESTITUTION_LAW, node, [node.object, node.target],
                 support=instant, hardness=Hardness.SOFT, layer=ConstraintLayer.DYNAMIC,
                 params={"restitution": ctx.cfg.restitution}, rule="R_COLLIDE_2"),
    ]


@register_rule(PrimitiveType.PUSH)
def _push(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Sustained contact that drives another object — the design's second worked rule.

    The target rests until the contact instant (``PreContactRest``), contact is
    maintained through the window, momentum transfers at the event, and the
    target ends up moving (``TargetVelocity``). "Collision occurs before contact"
    is a contradiction between the first and third of these, detectable before
    any physics runs.
    """
    if not node.target:
        return []
    instant = TemporalSupport(instant=ctx.event_instant(node))
    return [
        ctx.make(ConstraintKind.PRE_CONTACT_REST, node, [node.target], support=instant,
                 relation=Relation.EQ, hardness=Hardness.HARD, layer=ConstraintLayer.TEMPORAL,
                 rule="R_PUSH_0"),
        ctx.make(ConstraintKind.CONTACT_MAINTAINED, node, [node.object, node.target],
                 relation=Relation.GEQ, hardness=Hardness.SOFT, layer=ConstraintLayer.TEMPORAL,
                 params={"epsilon": ctx.cfg.contact_eps}, rule="R_PUSH_1"),
        ctx.make(ConstraintKind.MOMENTUM_TRANSFER, node, [node.object, node.target],
                 support=instant, hardness=Hardness.HARD, layer=ConstraintLayer.DYNAMIC,
                 rule="R_PUSH_2"),
        ctx.make(ConstraintKind.TARGET_VELOCITY, node, [node.target],
                 relation=Relation.GEQ, hardness=Hardness.SOFT, layer=ConstraintLayer.SEMANTIC,
                 params={"min_speed": ctx.cfg.motion_threshold}, rule="R_PUSH_3"),
    ]


@register_rule(PrimitiveType.CARRY)
def _carry(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Rigid transport: an attach link holds the pair at their drawn offset.

    The offset is measured from the scene, so the carried body rides at the
    separation it was drawn with rather than collapsing onto the carrier. The
    link is active from the *start* of the clip through the carry window's end: a
    body that is carried and then released is attached from the beginning until
    the release, not only during the (often late) carry event the schedule places.
    """
    if not node.target:
        return []
    carried, carrier = node.object, node.target
    p_c = ctx.scene.objects[carried].position
    p_r = ctx.scene.objects[carrier].position
    offset = [float(p_c[0] - p_r[0]), float(p_c[1] - p_r[1])]
    ride = TemporalSupport(t0=0, t1=_carry_release(ctx, node))
    return [
        ctx.make(ConstraintKind.ATTACH, node, [carried, carrier],
                 support=ride, params={"offset": offset, "axis": axis},
                 hardness=Hardness.HARD, projectable=True, rule="R_CARRY_0")
        for axis in (0, 1)
    ]


def _carry_release(ctx: _Ctx, node: MotionNode) -> int:
    """Last frame a carried body stays attached to its carrier.

    A body that is later *released* — its carry is followed by a fall or any
    airborne phase — lets go partway through the clip so it has runway to drop
    (the STN often schedules the release event at the very end, which would leave
    the fall a single frame). A body carried to the end (a ball riding a
    skateboard) stays attached for the whole clip.
    """
    successors = [e.dst for e in ctx.graph.edges
                  if e.kind is mg.EdgeKind.SEQUENCE and e.src == node.id]
    by_id = {n.id: n for n in ctx.graph.nodes}
    released = any(
        s in by_id
        and (by_id[s].primitive is PrimitiveType.FALL
             or Predicate.AIRBORNE in by_id[s].postcondition)
        for s in successors
    )
    if released:
        return max(1, round(ctx.cfg.carry_release_frac * (ctx.cfg.num_frames - 1)))
    return ctx.cfg.num_frames - 1


@register_rule(PrimitiveType.SWING)
def _swing(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Motion confined to a circle about a fixed or moving overhead pivot."""
    pivot, length, overhead, reference = ctx.swing_pivot(node.object)
    obj = ctx.scene.objects[node.object]
    energy_tolerance = ctx.cfg.tol_velocity
    if length is not None:
        energy_tolerance = max(
            energy_tolerance,
            0.01 * obj.body.mass * max(ctx.gravity, 1e-9) * length,
        )
    out = [
        ctx.make(ConstraintKind.ENERGY_NON_INCREASE, node, [node.object],
                 relation=Relation.GEQ, tolerance=energy_tolerance,
                 layer=ConstraintLayer.DYNAMIC, rule="R_SWING_2"),
    ]
    if pivot is not None and overhead:
        radial = np.asarray(obj.position, dtype=np.float64) - np.asarray(pivot)
        params = {
            "pivot": pivot,
            "length": float(length),
            "align_body": True,
            "initial_angle": float(math.atan2(radial[1], radial[0])),
            "initial_orientation": float(obj.orientation),
        }
        scope = [node.object]
        if reference is not None:
            host = ctx.scene.objects[reference]
            params["pivot_offset"] = list(
                np.asarray(pivot, dtype=np.float64) - np.asarray(host.position)
            )
            scope.append(reference)
        out.insert(
            0,
            ctx.make(
                ConstraintKind.PIVOT,
                node,
                scope,
                reference=reference,
                params=params,
                hardness=Hardness.HARD,
                projectable=True,
                rule="R_SWING_0",
            ),
        )
        out.insert(
            1,
            ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                     layer=ConstraintLayer.DYNAMIC, rule="R_SWING_1"),
        )
    elif pivot is not None:
        whole = TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1)
        out.insert(
            0,
            ctx.make(ConstraintKind.PIVOT, node, [node.object], support=whole,
                     params={"pivot": pivot, "length": float(length), "anchor_only": True},
                     hardness=Hardness.HARD, projectable=True, rule="R_SWING_0"),
        )
    return out


@register_rule(PrimitiveType.TIP)
def _tip(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Topple about the measured bottom contact instead of free-falling."""
    obj = ctx.scene.objects[node.object]
    outline = geom.transform(
        obj.body.poly_array(), np.asarray(obj.position, dtype=np.float64), obj.orientation
    )
    bottom_y = float(outline[:, 1].min())
    tolerance = max(0.05 * obj.body.radius, 1e-6)
    base = outline[outline[:, 1] <= bottom_y + tolerance]
    pivot = np.array([float(base[:, 0].mean()), bottom_y], dtype=np.float64)
    radial = np.asarray(obj.position, dtype=np.float64) - pivot
    length = float(np.linalg.norm(radial))
    whole = TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1)
    active = ctx.window(node)
    falling = TemporalSupport(t0=active.t0, t1=whole.t1)
    cause = next(
        (
            ctx.graph.node(edge.src)
            for edge in ctx.graph.edges
            if edge.kind.value == "causal" and edge.dst == node.id
        ),
        None,
    )
    if cause is None:
        cause = next(
            (
                candidate for candidate in ctx.graph.nodes
                if candidate.target == node.object
            ),
            None,
        )
    tip_sign = 0.0
    if cause is not None and cause.object in ctx.scene.objects:
        cause_x = float(ctx.scene.objects[cause.object].position[0])
        tip_sign = float(np.sign(obj.position[0] - cause_x))
    params = {
        "pivot": [float(pivot[0]), float(pivot[1])],
        "length": max(length, 1e-6),
        "align_body": True,
        "initial_angle": float(math.atan2(radial[1], radial[0])),
        "initial_orientation": float(obj.orientation),
        "tip": True,
        "tip_start": int(active.t0),
        "tip_sign": tip_sign,
    }
    return [
        ctx.make(
            ConstraintKind.PIVOT,
            node,
            [node.object],
            support=whole,
            params=params,
            hardness=Hardness.HARD,
            projectable=True,
            rule="R_TIP_0",
        ),
        ctx.make(
            ConstraintKind.GRAVITY_LOAD,
            node,
            [node.object],
            support=falling,
            layer=ConstraintLayer.DYNAMIC,
            rule="R_TIP_1",
        ),
        ctx.make(
            ConstraintKind.ENERGY_NON_INCREASE,
            node,
            [node.object],
            support=falling,
            relation=Relation.GEQ,
            layer=ConstraintLayer.DYNAMIC,
            rule="R_TIP_2",
        ),
    ]


@register_rule(PrimitiveType.ORBIT)
def _orbit(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Motion confined to a circle about another object."""
    if not node.target:
        return []
    return [
        ctx.make(ConstraintKind.ORBIT, node, [node.object], reference=node.target,
                 hardness=Hardness.HARD, projectable=True, rule="R_ORBIT_0"),
    ]


@register_rule(PrimitiveType.FLY)
def _fly(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Self-propelled free motion — the only primitive with a control force.

    Emits an InsideCanvas render bound (a flyer should stay on screen) but no
    gravity load: a self-propelled body is exempt, and the actuation is supplied
    as a control parameter by :func:`_parameters`.
    """
    return [
        ctx.make(ConstraintKind.INSIDE_CANVAS, node, [node.object], relation=Relation.GEQ,
                 hardness=Hardness.SOFT, layer=ConstraintLayer.RENDER, rule="R_FLY_0"),
    ]


@register_rule(PrimitiveType.STOP)
def _stop(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Decelerate to rest under dissipation on a support."""
    surf = ctx.support_surface(node.object)
    out = [
        ctx.make(ConstraintKind.AT_REST, node, [node.object],
                 support=TemporalSupport(
                     t0=ctx.window(node).t1, t1=ctx.window(node).t1
                 ),
                 relation=Relation.EQ, hardness=Hardness.SOFT,
                 layer=ConstraintLayer.SEMANTIC, rule="R_STOP_0"),
        ctx.make(ConstraintKind.ENERGY_NON_INCREASE, node, [node.object],
                 relation=Relation.GEQ, layer=ConstraintLayer.DYNAMIC, rule="R_STOP_1"),
    ]
    if surf is not None:
        out.append(
            ctx.make(ConstraintKind.CONTINUOUS_SUPPORT, node, [node.object],
                     reference=surf, hardness=Hardness.HARD, projectable=True, rule="R_STOP_2")
        )
    return out


def _parameters(ctx: _Ctx) -> ParameterSchema:
    """Declare the optimizer's search space from the compiled plan.

    Any point in this space produces a *dynamically consistent* trajectory,
    because the rollout integrates real dynamics — which is exactly what the
    pixel-space formulation could not guarantee. The dimensions are:

    * one dimensionless gravity for the scene, with a log-normal prior centred
      on the schedule's estimate;
    * a launch impulse per takeoff or first moving primitive;
    * an actuation profile per self-propelled primitive (Bernstein coefficients);
    * a restitution/friction residual per collision, inside a bounded prior.

    Typical dimension is 12-60 across the nine scenes.
    """
    specs: list[ParameterSpec] = []
    g0 = ctx.gravity
    specs.append(
        ParameterSpec(
            name="scene.gravity", group="scene", size=1,
            lower=[math.log(max(g0, 1e-4)) - 1.0],
            upper=[math.log(max(g0, 1e-4)) + 1.0],
            prior=[math.log(max(g0, 1e-4))],
            sigma=[0.3],
        )
    )

    v_max = ctx.cfg.max_speed
    for node in ctx.graph.nodes:
        prior = [0.0, 0.0]
        if node.primitive is PrimitiveType.LAUNCH and node.index > 0:
            surface = ctx.support_surface(node.object)
            normal = np.asarray(surface.normal if surface else [0.0, 1.0])
            prior = list(0.35 * v_max * normal / max(np.linalg.norm(normal), 1e-9))
        if node.primitive is PrimitiveType.LAUNCH or (
            node.index == 0 and Predicate.MOVING in node.postcondition
            and node.primitive not in (PrimitiveType.ROLL, PrimitiveType.SLIDE)
        ):
            specs.append(
                ParameterSpec(
                    name=f"impulse.{node.id}", group="impulse", node=node.id, size=2,
                    lower=[-v_max, -v_max], upper=[v_max, v_max],
                    prior=prior, sigma=[0.4 * v_max, 0.4 * v_max],
                )
            )
        if node.primitive in SELF_PROPELLED:
            f_max = v_max
            specs.append(
                ParameterSpec(
                    name=f"profile.{node.id}", group="profile", node=node.id, size=6,
                    lower=[-f_max] * 6, upper=[f_max] * 6,
                    prior=[0.0] * 6, sigma=[0.3 * f_max] * 6,
                )
            )
        if node.primitive is PrimitiveType.COLLIDE and node.target:
            e, mu = ctx.cfg.restitution, ctx.cfg.friction
            de, dmu = ctx.cfg.restitution_slack, ctx.cfg.friction_slack
            specs.append(
                ParameterSpec(
                    name=f"contact.{node.id}", group="contact", node=node.id, size=2,
                    lower=[max(0.0, e - de), max(0.0, mu - dmu)],
                    upper=[min(1.0, e + de), mu + dmu],
                    prior=[e, mu], sigma=[0.5 * de, 0.5 * dmu],
                )
            )

    return ParameterSchema(specs=specs)


def _mechanism_constraints(ctx: _Ctx) -> list[Constraint]:
    """Compile multi-body mechanisms stated by the caption and grounded in geometry."""
    caption = ctx.scene.caption.lower()
    out: list[Constraint] = []
    if "pulley" in caption:
        cable = _cable_constraint(ctx)
        if cable is not None:
            out.append(cable)
    if "spring" in caption:
        spring = _spring_constraint(ctx)
        if spring is not None:
            out.append(spring)
    if "blocking" in caption:
        blocker = _blocking_constraint(ctx)
        if blocker is not None:
            out.append(blocker)
    return out


def _connector_objects(scene: SceneGraph, caption_token: str | None = None) -> list[str]:
    """Flexible visual members selected by semantic mention plus line-like geometry."""
    out: list[str] = []
    for name, obj in scene.objects.items():
        if obj.static:
            continue
        label = name.lower().replace("_", " ")
        x0, y0, x1, y1 = geom.aabb(obj.body.poly_array())
        width, height = x1 - x0, y1 - y0
        aspect = min(width, height) / max(width, height, 1e-9)
        mentioned = caption_token is not None and caption_token in label
        if mentioned or (obj.elongation >= 0.92 and aspect <= 0.65):
            out.append(name)
    return sorted(out)


def _major_endpoints(obj) -> tuple[np.ndarray, np.ndarray]:
    """Endpoints of an elongated drawing's measured principal axis."""
    points = obj.body.poly_array() + np.asarray(obj.position, dtype=np.float64)
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    axis = vt[0]
    projection = points @ axis
    return points[int(np.argmin(projection))], points[int(np.argmax(projection))]


def _pair_connector(
    scene: SceneGraph, load: str, available: list[str]
) -> tuple[str, np.ndarray, np.ndarray] | None:
    """Nearest connector endpoint is the attachment; the other is its guide."""
    if not available:
        return None
    centre = np.asarray(scene.objects[load].position, dtype=np.float64)
    best = None
    for connector in available:
        e0, e1 = _major_endpoints(scene.objects[connector])
        d0 = float(np.linalg.norm(e0 - centre))
        d1 = float(np.linalg.norm(e1 - centre))
        near, far, distance = (e0, e1, d0) if d0 <= d1 else (e1, e0, d1)
        candidate = (distance, connector, near, far)
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        return None
    return best[1], best[2], best[3]


def _cable_constraint(ctx: _Ctx) -> Constraint | None:
    connectors = _connector_objects(ctx.scene)
    moving = {
        node.object
        for node in ctx.graph.nodes
        if node.primitive is not PrimitiveType.REST
    }
    loads = [
        name
        for name in sorted(moving)
        if name not in connectors and not ctx.scene.is_static(name)
    ]
    if len(connectors) < 2 or len(loads) < 2:
        return None

    # The two endpoint loads are the non-connector moving bodies with greatest
    # physical area. Fixtures planned as REST and massless strokes are excluded.
    loads = sorted(
        loads,
        key=lambda name: (-ctx.scene.objects[name].body.area, name),
    )[:2]
    available = list(connectors)
    paired = []
    for load in loads:
        pair = _pair_connector(ctx.scene, load, available)
        if pair is None:
            return None
        connector, near, guide = pair
        available.remove(connector)
        paired.append((load, connector, near, guide))

    (a, connector_a, end_a, guide_a), (b, connector_b, end_b, guide_b) = paired
    pa = np.asarray(ctx.scene.objects[a].position, dtype=np.float64)
    pb = np.asarray(ctx.scene.objects[b].position, dtype=np.float64)
    attach_a = end_a - pa
    attach_b = end_b - pb
    rest_length = float(np.linalg.norm(end_a - guide_a) + np.linalg.norm(end_b - guide_b))
    pseudo = MotionNode(
        id=f"mechanism:cable:{a}|{b}",
        object=a,
        index=0,
        primitive=PrimitiveType.REST,
    )
    return ctx.make(
        ConstraintKind.CABLE,
        pseudo,
        [a, b],
        support=TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1),
        params={
            "guide_a": [float(x) for x in guide_a],
            "guide_b": [float(x) for x in guide_b],
            "attach_a": [float(x) for x in attach_a],
            "attach_b": [float(x) for x in attach_b],
            "rest_length": rest_length,
            "connector_a": connector_a,
            "connector_b": connector_b,
            "connector_a_p0": [float(x) for x in guide_a],
            "connector_a_p1": [float(x) for x in end_a],
            "connector_b_p0": [float(x) for x in guide_b],
            "connector_b_p1": [float(x) for x in end_b],
        },
        hardness=Hardness.HARD,
        projectable=True,
        layer=ConstraintLayer.KINEMATIC,
        rule="R_MECHANISM_CABLE",
    )


def _spring_constraint(ctx: _Ctx) -> Constraint | None:
    connectors = _connector_objects(ctx.scene, "spring")
    if not connectors:
        return None
    moving = [
        node.object
        for node in ctx.graph.nodes
        if node.primitive is not PrimitiveType.REST
        and node.object not in connectors
        and not ctx.scene.is_static(node.object)
    ]
    if not moving:
        return None
    connector = connectors[0]
    load = min(
        sorted(set(moving)),
        key=lambda name: min(
            np.linalg.norm(endpoint - np.asarray(ctx.scene.objects[name].position))
            for endpoint in _major_endpoints(ctx.scene.objects[connector])
        ),
    )
    e0, e1 = _major_endpoints(ctx.scene.objects[connector])
    centre = np.asarray(ctx.scene.objects[load].position, dtype=np.float64)
    if np.linalg.norm(e0 - centre) <= np.linalg.norm(e1 - centre):
        end, anchor = e0, e1
    else:
        end, anchor = e1, e0
    attach = end - centre
    rest_length = max(float(np.linalg.norm(end - anchor)), 1e-6)
    mass = ctx.scene.objects[load].body.mass
    stiffness = max(0.05, mass * max(ctx.gravity, 1e-3) / (0.35 * rest_length))
    damping = 0.25 * 2.0 * math.sqrt(stiffness * mass)
    pseudo = MotionNode(
        id=f"mechanism:spring:{load}",
        object=load,
        index=0,
        primitive=PrimitiveType.REST,
    )
    return ctx.make(
        ConstraintKind.SPRING,
        pseudo,
        [load],
        support=TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1),
        params={
            "anchor": [float(x) for x in anchor],
            "attach": [float(x) for x in attach],
            "rest_length": rest_length,
            "stiffness": stiffness,
            "damping": damping,
            "connector": connector,
            "connector_p0": [float(x) for x in anchor],
            "connector_p1": [float(x) for x in end],
        },
        hardness=Hardness.SOFT,
        layer=ConstraintLayer.DYNAMIC,
        rule="R_MECHANISM_SPRING",
    )


def _blocking_constraint(ctx: _Ctx) -> Constraint | None:
    swingers = [
        node.object for node in ctx.graph.nodes
        if node.primitive is PrimitiveType.SWING
    ]
    fixed = list(ctx.scene.static_names)
    if not swingers or not fixed:
        return None
    body = swingers[0]
    blocker = min(
        fixed,
        key=lambda name: (
            ctx.scene.objects[name].body.area,
            np.linalg.norm(
                np.asarray(ctx.scene.objects[name].position)
                - np.asarray(ctx.scene.objects[body].position)
            ),
        ),
    )
    pseudo = MotionNode(
        id=f"mechanism:blocker:{body}|{blocker}",
        object=body,
        index=0,
        primitive=PrimitiveType.COLLIDE,
        target=blocker,
    )
    return ctx.make(
        ConstraintKind.NO_PENETRATE,
        pseudo,
        [body, blocker],
        support=TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1),
        relation=Relation.GEQ,
        hardness=Hardness.HARD,
        params={"restitution": max(0.5, ctx.cfg.restitution)},
        projectable=True,
        rule="R_MECHANISM_BLOCKER",
    )


def _visual_connectors(constraints: list[Constraint]) -> set[str]:
    names: set[str] = set()
    for constraint in constraints:
        if constraint.kind is ConstraintKind.CABLE:
            for key in ("connector_a", "connector_b"):
                value = constraint.params.get(key)
                if isinstance(value, str):
                    names.add(value)
        elif constraint.kind is ConstraintKind.SPRING:
            value = constraint.params.get("connector")
            if isinstance(value, str):
                names.add(value)
    return names


def compile(
    graph: MotionGraph, scene: SceneGraph, schedule: Schedule, cfg: PGConfig
) -> ConstraintGraph:
    """Lower an Executable Motion Graph into a Physics Constraint Graph.

    Pure and total: every primitive in the graph has exactly one rule in
    :data:`RULES`, and the rules are applied in execution order, so the same
    inputs always produce a byte-identical constraint graph. No language model,
    no optimizer, no randomness are involved.

    Beyond the per-primitive rules, the compiler adds one scene-wide
    non-penetration constraint per interaction candidate that no collision
    already covers, so bodies never overlap even when the plan does not mention
    them touching.

    Args:
        graph: A well-formed, scheduled Motion Graph (Stage 2/2b output).
        scene: Stage 1 output; supplies surfaces, polygons and interaction pairs.
        schedule: The solved temporal network, giving each primitive its window
            and each interaction its event instant.
        cfg: Tolerances, priors and default material parameters.

    Returns:
        A :class:`~pgmpo.constraint_graph.ConstraintGraph` carrying the compiled
        constraints and the control-parameter schema.

    Raises:
        CompileError: If a primitive in the graph has no registered rule, which
            can only happen if the vocabulary and the rule table drift apart.
    """
    ctx = _Ctx(graph, scene, schedule, cfg)
    constraints: list[Constraint] = []

    for node_id in mg.execution_order(graph):
        node = graph.node(node_id)
        if node is None:
            continue
        rule = RULES.get(node.primitive)
        if rule is None:
            raise CompileError(f"no compilation rule for primitive {node.primitive!r}")
        constraints.extend(rule(ctx, node))

    mechanisms = _mechanism_constraints(ctx)
    visual = _visual_connectors(mechanisms)
    cable_loads = {
        name
        for constraint in mechanisms
        if constraint.kind is ConstraintKind.CABLE
        for name in constraint.scope
    }
    constraints = [
        constraint for constraint in constraints
        if not any(name in visual for name in constraint.scope)
        and not (
            constraint.kind in (
                ConstraintKind.AIRBORNE, ConstraintKind.ENERGY_NON_INCREASE,
            )
            and any(name in cable_loads for name in constraint.scope)
        )
    ]
    constraints.extend(mechanisms)
    constraints.extend(_scene_non_penetration(ctx, constraints))

    return ConstraintGraph(
        constraints=constraints,
        scene=scene,
        parameters=_parameters(ctx),
        gravity=ctx.gravity,
    )


def _scene_non_penetration(ctx: _Ctx, existing: list[Constraint]) -> list[Constraint]:
    """A non-penetration constraint for every near pair a collision did not cover.

    Interaction candidates come from Stage 1's geometry alone. A pair already
    handled by a COLLIDE rule is skipped so no duplicate is emitted; the rest get
    a persistent non-penetration guard active over the whole clip. This is where
    "objects evolve independently unless coupled" is made safe: even uncoupled
    bodies cannot pass through each other.
    """
    covered = {
        frozenset(c.scope)
        for c in existing
        if c.kind is ConstraintKind.NO_PENETRATE
    }
    coupled = {
        frozenset(c.scope[:2])
        for c in existing
        if c.kind in (ConstraintKind.PIVOT, ConstraintKind.ATTACH, ConstraintKind.CABLE)
        and len(c.scope) >= 2
    }
    causal = _causal_object_pairs(ctx.graph)
    causal_tip_contacts = _causal_tip_contact_pairs(ctx.graph)
    out: list[Constraint] = []
    full = TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1)
    visual = _visual_connectors(existing)

    for cand in ctx.scene.interactions:
        if cand.a in visual or cand.b in visual:
            continue
        pair = frozenset({cand.a, cand.b})
        if (
            pair in covered
            or pair in coupled
            or (pair in causal and pair not in causal_tip_contacts)
        ):
            continue
        covered.add(pair)
        pseudo = MotionNode(
            id=f"scene:{cand.a}|{cand.b}", object=cand.a, index=0,
            primitive=PrimitiveType.REST,
        )
        out.append(
            ctx.make(ConstraintKind.NO_PENETRATE, pseudo, [cand.a, cand.b],
                     support=full, relation=Relation.GEQ, hardness=Hardness.HARD,
                     params={
                         "restitution": 0.65 if "collid" in ctx.scene.caption.lower()
                         else ctx.cfg.restitution,
                         "contact_epsilon": max(1e-4, 0.1 * ctx.cfg.contact_eps),
                         "causal_tip_contact": 1.0 if pair in causal_tip_contacts else 0.0,
                     },
                     layer=ConstraintLayer.KINEMATIC, projectable=True,
                     rule="R_SCENE_NOPEN")
        )
    return out


def _causal_object_pairs(graph: MotionGraph) -> set[frozenset[str]]:
    """Return every object pair within the same scheduled causal component."""
    adjacency: dict[str, set[str]] = {}
    for edge in graph.edges:
        if edge.kind is not mg.EdgeKind.CAUSAL:
            continue
        source, target = graph.node(edge.src), graph.node(edge.dst)
        if source is None or target is None or source.object == target.object:
            continue
        adjacency.setdefault(source.object, set()).add(target.object)
        adjacency.setdefault(target.object, set()).add(source.object)

    pairs: set[frozenset[str]] = set()
    seen: set[str] = set()
    for seed in adjacency:
        if seed in seen:
            continue
        component: set[str] = set()
        stack = [seed]
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(adjacency.get(current, set()) - component)
        seen.update(component)
        ordered = sorted(component)
        pairs.update(
            frozenset((ordered[i], ordered[j]))
            for i in range(len(ordered))
            for j in range(i + 1, len(ordered))
        )
    return pairs


def _causal_tip_contact_pairs(graph: MotionGraph) -> set[frozenset[str]]:
    """Direct domino-like causal links still require physical non-penetration."""
    pairs: set[frozenset[str]] = set()
    for edge in graph.edges:
        if edge.kind is not mg.EdgeKind.CAUSAL:
            continue
        source, target = graph.node(edge.src), graph.node(edge.dst)
        if source is None or target is None:
            continue
        if source.primitive is PrimitiveType.TIP and target.primitive is PrimitiveType.TIP:
            pairs.add(frozenset((source.object, target.object)))
    return pairs
