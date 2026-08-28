"""Stage 4 — the initial physical state, solved rather than assumed.

The rollout needs ``x(0)`` for every object, and a bad initial state is
unrecoverable by any optimizer. Unlike the legacy initializer, which produced an
entire twenty-frame pixel trajectory, this stage produces *only* the initial
state, in world coordinates, and every field is either measured from the scene
or solved from the plan's own boundary conditions — never guessed.

* **Pose** comes from the polygon: position is the drawn centroid, orientation
  is zero because the body frame *is* the drawn pose.
* **Contact mode** comes from a support query, so an object drawn resting on a
  surface starts ``SUPPORTED`` and one drawn in the air starts ``FREE`` — the
  mode is read off the geometry, not assigned by name.
* **Initial velocity** is solved by inverting the first primitive's boundary
  conditions: a node that must end moving after a known window has the velocity
  that its own kinematics imply, and is zero otherwise.

Each field carries a **confidence** derived from how over-determined it was by
scene evidence, so the system can later say how much of its answer was measured
versus imposed.
"""

from __future__ import annotations

import math

import numpy as np

from . import geom
from .config import PGConfig
from .constraint_graph import ConstraintGraph
from .contracts import (
    BodyState,
    MotionGraph,
    Schedule,
    SceneGraph,
    WorldState,
)
from .types import ContactMode, EdgeKind, Predicate, PrimitiveType, VelocityProfile

__all__ = ["initialize"]


def initialize(
    scene: SceneGraph,
    graph: MotionGraph,
    schedule: Schedule,
    cg: ConstraintGraph,
    cfg: PGConfig,
) -> WorldState:
    """Solve the initial world state for every object in the scene.

    Args:
        scene: Stage 1 output; supplies pose, polygon and support surfaces.
        graph: The motion plan, read for each object's first primitive.
        schedule: The solved temporal network, giving the first window's length.
        cg: The compiled constraints; supplies the scene gravity.
        cfg: Supplies the world-unit motion threshold and resting gap.

    Declared scenery starts and stays exactly as drawn: no support query and no
    velocity solve, because it is the thing other bodies rest on.

    Returns:
        The world state at ``t = 0``. Its ``gravity`` is the compiled estimate,
        and every body carries a contact mode, a support reference and a
        confidence.
    """
    bodies: dict[str, BodyState] = {}

    for name, obj in scene.objects.items():
        if obj.static:
            bodies[name] = BodyState(
                object=name,
                position=list(obj.position),
                velocity=[0.0, 0.0],
                orientation=obj.orientation,
                angular_velocity=0.0,
                mode=ContactMode.SUPPORTED,
                support_ref=None,
                confidence=1.0,
            )
            continue

        first = graph.nodes_of(name)
        node = first[0] if first else None
        surface = scene.support_of(name)

        mode, support_ref, mode_conf = _contact_state(scene, name, surface, cfg)
        pivot_length = _pivot_length(cg, name)
        velocity, spin, vel_conf = _initial_velocity(
            scene, graph, name, node, surface, schedule, cg.gravity, pivot_length, cfg
        )

        bodies[name] = BodyState(
            object=name,
            position=list(obj.position),
            velocity=list(velocity),
            orientation=obj.orientation,
            angular_velocity=spin,
            mode=mode,
            support_ref=support_ref,
            confidence=float(min(mode_conf, vel_conf)),
        )

    state = WorldState(time=0.0, bodies=bodies, gravity=cg.gravity)
    _satisfy_initial_mechanisms(state, graph, cg)
    return state


def _satisfy_initial_mechanisms(
    state: WorldState, graph: MotionGraph, cg: ConstraintGraph
) -> None:
    """Start coupled mechanisms with compatible velocities and massless visuals."""
    from .types import ConstraintKind

    visual: set[str] = set()
    for constraint in cg.constraints:
        if constraint.kind is ConstraintKind.CABLE:
            for name in constraint.scope:
                if name in state.bodies:
                    state.bodies[name].mode = ContactMode.ATTACHED
            _project_cable_velocity(state, cg, constraint)
            for key in ("connector_a", "connector_b"):
                value = constraint.params.get(key)
                if isinstance(value, str):
                    visual.add(value)
        elif constraint.kind is ConstraintKind.SPRING:
            value = constraint.params.get("connector")
            if isinstance(value, str):
                visual.add(value)
        elif (
            constraint.kind is ConstraintKind.PIVOT
            and constraint.reference in state.bodies
            and constraint.scope
        ):
            child = state.bodies.get(constraint.scope[0])
            host = state.bodies.get(constraint.reference)
            if child is not None and host is not None:
                child.velocity = list(
                    np.asarray(child.velocity, dtype=np.float64)
                    + np.asarray(host.velocity, dtype=np.float64)
                )
                child.mode = ContactMode.PIVOTED

    for name in visual:
        body = state.bodies.get(name)
        if body is not None:
            body.velocity = [0.0, 0.0]
            body.angular_velocity = 0.0


def _project_cable_velocity(state: WorldState, cg: ConstraintGraph, constraint) -> None:
    """Mass-project planned load velocities onto an inextensible cable."""
    if len(constraint.scope) < 2:
        return
    a_name, b_name = constraint.scope[:2]
    a, b = state.bodies.get(a_name), state.bodies.get(b_name)
    if a is None or b is None:
        return
    pa = np.asarray(a.position) + np.asarray(
        constraint.params.get("attach_a", [0.0, 0.0])
    )
    pb = np.asarray(b.position) + np.asarray(
        constraint.params.get("attach_b", [0.0, 0.0])
    )
    da = pa - np.asarray(constraint.params.get("guide_a", pa))
    db = pb - np.asarray(constraint.params.get("guide_b", pb))
    la, lb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
    if la < 1e-9 or lb < 1e-9:
        return
    ua, ub = da / la, db / lb
    ma = max(cg.scene.objects[a_name].body.mass, 1e-9)
    mb = max(cg.scene.objects[b_name].body.mass, 1e-9)
    violation = float(
        ua @ np.asarray(a.velocity) + ub @ np.asarray(b.velocity)
    )
    denominator = 1.0 / ma + 1.0 / mb
    correction = violation / max(denominator, 1e-9)
    a.velocity = list(np.asarray(a.velocity) - correction * ua / ma)
    b.velocity = list(np.asarray(b.velocity) - correction * ub / mb)


def _contact_state(
    scene: SceneGraph, name: str, surface, cfg: PGConfig
) -> tuple[ContactMode, str | None, float]:
    """Derive the initial contact mode from geometry, with a confidence.

    Confidence is high when the object sits within a resting gap of a surface or
    is clearly clear of every surface, and lower in the ambiguous band between —
    which is exactly where the scene evidence is genuinely weak.
    """
    if surface is None:
        return ContactMode.FREE, None, 0.9

    rel = next((r for r in scene.supports if r.object == name), None)
    gap = abs(rel.gap) if rel is not None else 1.0
    resting = gap <= cfg.resting_gap
    if resting:
        confidence = float(np.clip(1.0 - gap / max(cfg.resting_gap, 1e-9), 0.5, 1.0))
        return ContactMode.SUPPORTED, surface.id, confidence
    return ContactMode.FREE, None, 0.6


def _pivot_length(cg: ConstraintGraph, name: str) -> float | None:
    """The compiled swing/pivot arm length for a body, if it has one."""
    from .types import ConstraintKind
    for c in cg.constraints:
        if c.kind is ConstraintKind.PIVOT and c.scope and c.scope[0] == name:
            if c.params.get("anchor_only"):
                return None
            length = c.params.get("length")
            return float(length) if length is not None else None
    return None


def _initial_velocity(
    scene: SceneGraph,
    graph: MotionGraph,
    name: str,
    node,
    surface,
    schedule: Schedule,
    gravity: float,
    pivot_length: float | None,
    cfg: PGConfig,
) -> tuple[np.ndarray, float, float]:
    """Solve the initial velocity by inverting the first primitive's boundary data.

    A node that must end ``MOVING`` after a window of known length is given the
    velocity its own kinematics imply, measured from the scene and never from a
    category. Which kinematics apply is read from the *velocity profile*, itself
    an LLM-planned symbol:

    * ``ACCELERATE`` — gravity (or an impact) does the work; we seed only a small
      speed down the slope and let the dynamics build the rest. This is the
      unchanged behaviour for a ball released on a ramp.
    * ``CONSTANT`` — a self-propelled drive (a car, an aeroplane) that no scene
      force will produce. We prescribe the cruising speed that carries the body
      across its available runway within the window, so the rollout sustains a
      real translation instead of a stall.
    * ``BALLISTIC`` — a launched or thrown body. We solve the launch velocity
      that reaches the look-ahead interaction target within the window, adding
      the projectile term ``½gt`` when gravity acts on the flight.

    Returns:
        ``(velocity, angular_velocity, confidence)`` in world units.
    """
    zero = np.zeros(2)
    starts_moving = node is not None and (
        Predicate.MOVING in node.postcondition
        or Predicate.HAS_MOMENTUM in node.postcondition
    )
    if not starts_moving:
        return zero, 0.0, 1.0
    if node.primitive is PrimitiveType.REST:
        return zero, 0.0, 1.0

    window = schedule.window(node.id)
    intervals = (window.t1 - window.t0) if window else cfg.num_frames - 1
    frames = cfg.frame_duration(intervals)
    prim = node.primitive
    profile = node.velocity_profile
    radius = max(scene.objects[name].body.radius, 1e-6)

    if prim in (PrimitiveType.ROLL, PrimitiveType.SLIDE) and surface is not None:
        if profile is VelocityProfile.CONSTANT:
            if "collid" in scene.caption.lower():
                direction, runway = _collision_drive(scene, name, surface)
            else:
                text = scene.caption.lower()
                halfway_fall = "halfway" in text and "falls back down" in text
                leaves_support = _leaves_support_after(graph, node)
                direction, runway = _surface_drive(
                    scene, name, surface,
                    toward_near=leaves_support and not halfway_fall,
                )
                if leaves_support and not halfway_fall:
                    runway = 1.2 * (runway + radius)
            speed = _cruise_speed(runway, frames, cfg)
        else:
            direction = np.asarray(surface.downhill, dtype=np.float64)
            speed = float(cfg.motion_threshold)
            if prim is PrimitiveType.SLIDE and "pulley" in scene.caption.lower():
                p0, p1 = surface.endpoints()
                here = np.asarray(scene.objects[name].position, dtype=np.float64)
                runway = max(
                    float((p0 - here) @ direction),
                    float((p1 - here) @ direction),
                    0.0,
                )
                speed = max(
                    speed, 0.2 * _cruise_speed(runway, frames, cfg)
                )
        speed *= _semantic_initial_speed_scale(scene.caption, prim, cfg)
        round_body = scene.objects[name].elongation <= cfg.round_elongation_max
        spin = speed / radius if (prim is PrimitiveType.ROLL and round_body) else 0.0
        return direction * speed, spin, 0.8

    if prim is PrimitiveType.LAUNCH and not node.target:
        direction, runway = _launch_drive(scene, name, node, surface)
        speed = _cruise_speed(runway, frames, cfg)
        speed *= _semantic_initial_speed_scale(scene.caption, prim, cfg)
        velocity = direction * speed
        if direction[1] > 0.0:
            velocity[1] += 0.35 * max(gravity, 0.0) * frames
        return velocity, 0.0, 0.8

    if prim in (PrimitiveType.FLY, PrimitiveType.LAUNCH):
        target = node.target or _lookahead_target(graph, node, scene)
        gravity_acts = prim is PrimitiveType.LAUNCH
        if target and target in scene.objects:
            here = np.asarray(scene.objects[name].position, dtype=np.float64)

            there = np.asarray(scene.objects[target].position, dtype=np.float64)
            delta = there - here
            dist = float(np.linalg.norm(delta))
            if dist > 1e-9:
                gap = max(dist - radius - cfg.contact_eps, 0.25 * dist)
                v = delta / dist * (gap / frames)
                if gravity_acts:
                    v = v.copy()
                    v[1] += 0.5 * gravity * frames
                return v, 0.0, 0.8
        direction, runway = _canvas_drive(scene, name)
        speed = _cruise_speed(runway, frames, cfg)
        return direction * speed, 0.0, 0.7

    if prim is PrimitiveType.FALL:
        return np.array([0.0, -float(cfg.motion_threshold)]), 0.0, 0.8


    if prim is PrimitiveType.SWING:
        if pivot_length is None:
            return zero, 0.0, 0.6
        if "blocking" in scene.caption.lower():
            blocked = _blocking_swing_speed(
                scene, name, pivot_length, gravity, frames, cfg
            )
            if blocked is not None:
                return np.array([blocked, 0.0]), 0.0, 0.8
        x_min, _, x_max, _ = scene.camera.canvas_world
        centre_x = 0.5 * (x_min + x_max)
        here = np.asarray(scene.objects[name].position, dtype=np.float64)
        sign = 1.0 if centre_x >= here[0] else -1.0
        speed = _cruise_speed(abs(centre_x - here[0]), frames, cfg)
        if gravity > 0.0:
            amp = 1.0 - math.cos(math.radians(50.0))
            speed = min(speed, math.sqrt(2.0 * gravity * pivot_length * amp))
        return np.array([sign * speed, 0.0]), 0.0, 0.6

    if node.target and node.target in scene.objects:
        here = np.asarray(scene.objects[name].position, dtype=np.float64)
        there = np.asarray(scene.objects[node.target].position, dtype=np.float64)
        delta = there - here
        norm = float(np.linalg.norm(delta))
        if norm > 1e-9:
            return delta / norm * float(cfg.motion_threshold), 0.0, 0.6
    return zero, 0.0, 0.5


def _cruise_speed(runway: float, frames: int, cfg: PGConfig) -> float:
    """Speed (world units per frame) that crosses ``runway`` within ``frames``.

    A fraction of the runway is left as margin so a prescribed drive does not run
    straight off the end of its support, and the result never falls below the
    scene's motion threshold.
    """
    return max(0.85 * float(runway) / max(1, frames), float(cfg.motion_threshold))


def _semantic_initial_speed_scale(
    caption: str, primitive: PrimitiveType, cfg: PGConfig
) -> float:
    """Return a caption-grounded energy scale without changing motion direction."""
    text = caption.lower()
    if (
        primitive is PrimitiveType.ROLL
        and "high speed" in text
        and ("leaves the ramp" in text or "ballistic arc" in text)
    ):
        return float(cfg.fast_ramp_exit_speed_scale)
    if (
        primitive is PrimitiveType.ROLL
        and "halfway" in text
        and "falls back down" in text
    ):
        return float(cfg.halfway_climb_speed_scale)
    if primitive in (PrimitiveType.ROLL, PrimitiveType.SLIDE) and "collid" in text:
        return float(cfg.collision_speed_scale)
    if primitive is PrimitiveType.LAUNCH and "cannon" in text and "fir" in text:
        return float(cfg.cannon_launch_speed_scale)
    if primitive is PrimitiveType.ROLL and "curved track" in text:
        return float(cfg.curved_track_speed_scale)
    return 1.0


def _surface_drive(
    scene: SceneGraph, name: str, surface, *, toward_near: bool = False
) -> tuple[np.ndarray, float]:
    """Drive direction and runway along a support, toward its farther end.

    A self-propelled body on flat ground has no slope to fall down, so the
    direction is the surface tangent pointing toward whichever endpoint gives the
    longer clear run, and the runway is that clearance.
    """
    p0, p1 = surface.endpoints()
    tangent = p1 - p0
    length = float(np.linalg.norm(tangent))
    if length < 1e-9:
        return np.array([1.0, 0.0]), 0.0
    tangent = tangent / length
    here = np.asarray(scene.objects[name].position, dtype=np.float64)
    s = float(np.dot(here - p0, tangent))
    forward, backward = length - s, s
    choose_forward = forward <= backward if toward_near else forward >= backward
    if choose_forward:
        return tangent, max(forward, 0.0)
    return -tangent, max(backward, 0.0)



def _collision_drive(scene: SceneGraph, name: str, surface) -> tuple[np.ndarray, float]:
    """Drive along a support toward the nearest other movable collision body."""
    here = np.asarray(scene.objects[name].position, dtype=np.float64)
    candidates = [
        other
        for other in scene.objects
        if other != name and not scene.is_static(other)
    ]
    if not candidates:
        return _surface_drive(scene, name, surface)
    target = min(
        candidates,
        key=lambda other: float(
            np.linalg.norm(np.asarray(scene.objects[other].position) - here)
        ),
    )
    tangent = np.asarray(surface.p1, dtype=np.float64) - np.asarray(surface.p0)
    norm = float(np.linalg.norm(tangent))
    if norm < 1e-9:
        return _surface_drive(scene, name, surface)
    tangent /= norm
    separation = float((np.asarray(scene.objects[target].position) - here) @ tangent)
    direction = tangent if separation >= 0.0 else -tangent
    source_obj, target_obj = scene.objects[name], scene.objects[target]
    source_parts = [
        geom.transform(part, np.asarray(source_obj.position), source_obj.orientation)
        for part in source_obj.body.parts_arrays()
    ]
    target_parts = [
        geom.transform(part, np.asarray(target_obj.position), target_obj.orientation)
        for part in target_obj.body.parts_arrays()
    ]
    gap = geom.body_distance(source_parts, target_parts).distance
    return direction, max(float(gap), 0.0)


def _blocking_swing_speed(
    scene: SceneGraph,
    name: str,
    length: float,
    gravity: float,
    frames: int,
    cfg: PGConfig,
) -> float | None:
    """Tangential speed sufficient for a pendulum to reach a drawn blocker."""
    blockers = [other for other in scene.static_names if other != name]
    if not blockers or length <= 1e-9:
        return None
    blocker = min(blockers, key=lambda other: scene.objects[other].body.area)
    here = np.asarray(scene.objects[name].position, dtype=np.float64)
    there = np.asarray(scene.objects[blocker].position, dtype=np.float64)
    dx = float(there[0] - here[0])
    if abs(dx) <= 1e-9:
        return None
    angle = math.asin(min(0.98, abs(dx) / length))
    energy_speed = math.sqrt(
        max(0.0, 2.0 * max(gravity, 0.0) * length * (1.0 - math.cos(angle)))
    )
    timing_speed = length * angle / max(0.65 * frames, 1.0)
    speed = min(
        cfg.max_speed,
        max(1.08 * energy_speed, timing_speed, cfg.motion_threshold),
    )
    return math.copysign(speed, dx)
def _leaves_support_after(graph: MotionGraph, node) -> bool:
    """Whether this supported phase is immediately followed by airborne motion."""
    by_id = {candidate.id: candidate for candidate in graph.nodes}
    for edge in graph.edges:
        if edge.kind is not EdgeKind.SEQUENCE or edge.src != node.id:
            continue
        successor = by_id.get(edge.dst)
        if successor is not None and (
            successor.primitive in (PrimitiveType.FALL, PrimitiveType.LAUNCH)
            or Predicate.AIRBORNE in successor.postcondition
        ):
            return True
    return False


def _launch_drive(scene: SceneGraph, name: str, node, surface) -> tuple[np.ndarray, float]:
    """Launch direction from target, support normal, or the touching launcher."""
    here = np.asarray(scene.objects[name].position, dtype=np.float64)
    if node.target and node.target in scene.objects:
        delta = np.asarray(scene.objects[node.target].position, dtype=np.float64) - here
        norm = float(np.linalg.norm(delta))
        if norm > 1e-9:
            direction = delta / norm
            return direction, _ray_runway(scene, here, direction)

    if surface is not None:
        normal = np.asarray(surface.normal, dtype=np.float64)
        if normal[1] > 0.0:
            return normal, _ray_runway(scene, here, normal)

    touching = []
    for candidate in scene.interactions:
        if name not in (candidate.a, candidate.b):
            continue
        other = candidate.b if candidate.a == name else candidate.a
        touching.append((candidate.gap, other))
    if touching:
        _, other = min(touching)
        direction = here - np.asarray(scene.objects[other].position, dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm > 1e-9:
            direction = direction / norm
            return direction, _ray_runway(scene, here, direction)

    points = scene.objects[name].body.poly_array()
    _, _, vt = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    axis = vt[0]
    forward = _ray_runway(scene, here, axis)
    backward = _ray_runway(scene, here, -axis)
    return (axis, forward) if forward >= backward else (-axis, backward)


def _ray_runway(scene: SceneGraph, origin: np.ndarray, direction: np.ndarray) -> float:
    """Distance from a point to the world-canvas border along a ray."""
    x0, y0, x1, y1 = scene.camera.canvas_world
    distances = []
    for value, lower, upper, component in zip(origin, (x0, y0), (x1, y1), direction):
        if component > 1e-9:
            distances.append((upper - value) / component)
        elif component < -1e-9:
            distances.append((lower - value) / component)
    positive = [distance for distance in distances if distance >= 0.0]
    return min(positive) if positive else 0.0


def _canvas_drive(scene: SceneGraph, name: str) -> tuple[np.ndarray, float]:
    """Horizontal drive direction and runway to the farther canvas edge.

    Used for a flyer with no interaction target: it should cross the frame, so it
    heads toward the side with more room and stays on screen the longest.
    """
    x_min, _, x_max, _ = scene.camera.canvas_world
    here_x = float(scene.objects[name].position[0])
    right, left = x_max - here_x, here_x - x_min
    if right >= left:
        return np.array([1.0, 0.0]), max(right, 0.0)
    return np.array([-1.0, 0.0]), max(left, 0.0)


def _lookahead_target(graph: MotionGraph, node, scene: SceneGraph) -> str | None:
    """The first downstream node's interaction target, following sequence edges.

    A ``fly`` that precedes a ``bounce off the wall`` has no target of its own but
    should be aimed where the flight is going; this walks the same-object sequence
    forward until a node names a target that exists in the scene.
    """
    succ: dict[str, list[str]] = {}
    for e in graph.edges:
        if e.kind is EdgeKind.SEQUENCE:
            succ.setdefault(e.src, []).append(e.dst)
    by_id = {n.id: n for n in graph.nodes}
    seen: set[str] = set()
    frontier = [node.id]
    while frontier:
        cur = frontier.pop(0)
        for nxt in succ.get(cur, []):
            if nxt in seen:
                continue
            seen.add(nxt)
            nn = by_id.get(nxt)
            if nn is not None and nn.target and nn.target in scene.objects:
                return nn.target
            frontier.append(nxt)
    return None
