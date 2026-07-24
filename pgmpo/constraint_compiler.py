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

from . import motion_graph as mg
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


# ==========================================================================
# compilation context
# ==========================================================================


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
    ) -> tuple[list[float] | None, float | None, bool]:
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
            return None, None, False
        c = np.asarray(obj.position, dtype=np.float64)
        best_above: np.ndarray | None = None
        for surf in self.scene.surfaces:
            pt = _segment_point_at_x(surf, float(c[0]))
            if pt is not None and pt[1] > c[1] + 1e-6:
                if best_above is None or pt[1] < best_above[1]:
                    best_above = pt
        if best_above is not None:
            return [float(best_above[0]), float(best_above[1])], float(best_above[1] - c[1]), True
        best: np.ndarray | None = None
        best_d = float("inf")
        for surf in self.scene.surfaces:
            pt = _closest_point_on_segment(c, surf)
            d = float(np.linalg.norm(pt - c))
            if d < best_d:
                best_d, best = d, pt
        if best is not None and best_d > 1e-6:
            return [float(best[0]), float(best[1])], best_d, False
        return None, None, False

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


# ==========================================================================
# the rule table — the physics of the system, in one place
# ==========================================================================


@register_rule(PrimitiveType.REST)
def _rest(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """At rest on a support: stays in contact, does not move, feels gravity."""
    surf = ctx.support_surface(node.object)
    out = [ctx.make(ConstraintKind.AT_REST, node, [node.object],
                    relation=Relation.EQ, hardness=Hardness.SOFT,
                    layer=ConstraintLayer.SEMANTIC, rule="R_REST_0")]
    if surf is not None:
        out += [
            ctx.make(ConstraintKind.CONTINUOUS_SUPPORT, node, [node.object],
                     reference=surf, hardness=Hardness.HARD, projectable=True,
                     rule="R_REST_1"),
            ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                     layer=ConstraintLayer.DYNAMIC, rule="R_REST_2"),
        ]
    return out


@register_rule(PrimitiveType.FALL)
def _fall(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Unsupported ballistic descent: gravity acts, airborne, energy non-increasing."""
    return [
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                 layer=ConstraintLayer.DYNAMIC, rule="R_FALL_0"),
        ctx.make(ConstraintKind.AIRBORNE, node, [node.object],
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
        return _fall(ctx, node)  # nothing to roll on; degrade to a fall
    out = [
        ctx.make(ConstraintKind.CONTINUOUS_SUPPORT, node, [node.object],
                 reference=surf, hardness=Hardness.HARD, projectable=True, rule="R_ROLL_0"),
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                 layer=ConstraintLayer.DYNAMIC, rule="R_ROLL_2"),
        ctx.make(ConstraintKind.STAY_ON_SEGMENT, node, [node.object], reference=surf,
                 relation=Relation.GEQ, hardness=Hardness.HARD, projectable=True,
                 rule="R_ROLL_3"),
    ]
    # Rolling-without-slip ties body spin to speed — a *round* body's law. An
    # elongated body (a car, a skateboard) has wheels that roll while the body
    # translates level; coupling its whole body to spin would cartwheel it. So the
    # NON_SLIDING row is emitted only for a round body; the distinction is the
    # measured shape, never the object's name.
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
    return [
        ctx.make(ConstraintKind.CONTINUOUS_SUPPORT, node, [node.object],
                 reference=surf, hardness=Hardness.HARD, projectable=True, rule="R_SLIDE_0"),
        ctx.make(ConstraintKind.FRICTION_CONE, node, [node.object], reference=surf,
                 relation=Relation.GEQ, layer=ConstraintLayer.DYNAMIC,
                 params={"friction": ctx.cfg.friction}, rule="R_SLIDE_1"),
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                 layer=ConstraintLayer.DYNAMIC, rule="R_SLIDE_2"),
        ctx.make(ConstraintKind.STAY_ON_SEGMENT, node, [node.object], reference=surf,
                 relation=Relation.GEQ, hardness=Hardness.HARD, projectable=True,
                 rule="R_SLIDE_3"),
    ]


@register_rule(PrimitiveType.LAUNCH)
def _launch(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Impulsive takeoff then ballistic flight; the impulse is a control parameter."""
    return [
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                 layer=ConstraintLayer.DYNAMIC, rule="R_LAUNCH_0"),
        ctx.make(ConstraintKind.AIRBORNE, node, [node.object], relation=Relation.GEQ,
                 hardness=Hardness.SOFT, layer=ConstraintLayer.TEMPORAL, rule="R_LAUNCH_1"),
    ]


@register_rule(PrimitiveType.BOUNCE)
def _bounce(ctx: _Ctx, node: MotionNode) -> list[Constraint]:
    """Impact against a surface with restitution, then flight."""
    surf = ctx.support_surface(node.object)
    instant = TemporalSupport(instant=ctx.event_instant(node))
    out = [
        ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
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
        # non-penetration is a *persistent* guard over the whole clip: the bodies
        # must never overlap, whichever frame they actually meet on. Only the
        # momentum and restitution are anchored to the located event instant.
        ctx.make(ConstraintKind.NO_PENETRATE, node, [node.object, node.target],
                 support=full, relation=Relation.GEQ, hardness=Hardness.HARD,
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
                 support=ride, params={"offset": offset},
                 hardness=Hardness.HARD, projectable=True, rule="R_CARRY_0"),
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
    """Motion confined to a circle about a fixed pivot, driven by gravity.

    The pivot is derived from scene geometry — the anchor a pendulum hangs from or
    the fulcrum a lever pivots on — so the constraint is a real circle, not the
    degenerate zero-radius one a missing pivot would give. When the scene offers no
    anchor the swing degrades to a free fall rather than compile an unstable pivot.
    """
    pivot, length, overhead = ctx.swing_pivot(node.object)
    out = [
        ctx.make(ConstraintKind.ENERGY_NON_INCREASE, node, [node.object],
                 relation=Relation.GEQ, layer=ConstraintLayer.DYNAMIC, rule="R_SWING_2"),
    ]
    if pivot is not None and overhead:
        # a genuine pendulum: circle constraint plus the gravity that drives it
        out.insert(
            0,
            ctx.make(ConstraintKind.PIVOT, node, [node.object],
                     params={"pivot": pivot, "length": float(length)},
                     hardness=Hardness.HARD, projectable=True, rule="R_SWING_0"),
        )
        out.insert(
            1,
            ctx.make(ConstraintKind.GRAVITY_LOAD, node, [node.object],
                     layer=ConstraintLayer.DYNAMIC, rule="R_SWING_1"),
        )
    elif pivot is not None:
        # a lever on a fulcrum (not overhead): the point-mass model cannot tip it,
        # so it is held as an immovable anchor rather than simulated. The
        # ``anchor_only`` pivot keeps it fixed by projection and lets a struck body
        # rebound off it, but is kept out of the stiff KKT dynamics a near-zero
        # radius would destabilise, and out of the initializer's swing kick.
        whole = TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1)
        out.insert(
            0,
            ctx.make(ConstraintKind.PIVOT, node, [node.object], support=whole,
                     params={"pivot": pivot, "length": float(length), "anchor_only": True},
                     hardness=Hardness.HARD, projectable=True, rule="R_SWING_0"),
        )
    return out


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


# ==========================================================================
# control-parameter schema
# ==========================================================================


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
        if node.primitive is PrimitiveType.LAUNCH or (
            node.index == 0 and Predicate.MOVING in node.postcondition
            and node.primitive not in (PrimitiveType.ROLL, PrimitiveType.SLIDE)
        ):
            specs.append(
                ParameterSpec(
                    name=f"impulse.{node.id}", group="impulse", node=node.id, size=2,
                    lower=[-v_max, -v_max], upper=[v_max, v_max],
                    prior=[0.0, 0.0], sigma=[0.4 * v_max, 0.4 * v_max],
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


# ==========================================================================
# the compiler
# ==========================================================================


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
    out: list[Constraint] = []
    full = TemporalSupport(t0=0, t1=ctx.cfg.num_frames - 1)

    for cand in ctx.scene.interactions:
        pair = frozenset({cand.a, cand.b})
        if pair in covered:
            continue
        covered.add(pair)
        # A synthetic provenance node id; these constraints belong to the scene,
        # not to a primitive, so they carry the pair rather than a node.
        pseudo = MotionNode(
            id=f"scene:{cand.a}|{cand.b}", object=cand.a, index=0,
            primitive=PrimitiveType.REST,
        )
        out.append(
            ctx.make(ConstraintKind.NO_PENETRATE, pseudo, [cand.a, cand.b],
                     support=full, relation=Relation.GEQ, hardness=Hardness.HARD,
                     layer=ConstraintLayer.KINEMATIC, projectable=True,
                     rule="R_SCENE_NOPEN")
        )
    return out
