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

    Returns:
        The world state at ``t = 0``. Its ``gravity`` is the compiled estimate,
        and every body carries a contact mode, a support reference and a
        confidence.
    """
    bodies: dict[str, BodyState] = {}

    for name, obj in scene.objects.items():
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

    return WorldState(time=0.0, bodies=bodies, gravity=cg.gravity)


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
                return None  # an inert lever anchor: no pendulum arm to swing on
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
    if node is None or Predicate.MOVING not in node.postcondition:
        return zero, 0.0, 1.0
    if node.primitive is PrimitiveType.REST:
        return zero, 0.0, 1.0

    window = schedule.window(node.id)
    frames = max(1, (window.t1 - window.t0) if window else cfg.num_frames - 1)
    prim = node.primitive
    profile = node.velocity_profile
    radius = max(scene.objects[name].body.radius, 1e-6)

    # 1. Rolling or sliding along a support surface.
    if prim in (PrimitiveType.ROLL, PrimitiveType.SLIDE) and surface is not None:
        if profile is VelocityProfile.CONSTANT:
            # self-propelled drive: prescribe a cruise that crosses the runway
            direction, runway = _surface_drive(scene, name, surface)
            speed = _cruise_speed(runway, frames, cfg)
        else:
            # accelerate/decelerate: gravity drives it from a small seed
            direction = np.asarray(surface.downhill, dtype=np.float64)
            speed = float(cfg.motion_threshold)
        # only a round body rolls; an elongated one (a car, a skateboard)
        # translates level, so it gets no body spin to tumble on.
        round_body = scene.objects[name].elongation <= cfg.round_elongation_max
        spin = speed / radius if (prim is PrimitiveType.ROLL and round_body) else 0.0
        return direction * speed, spin, 0.8

    # 2. Self-propelled or launched flight (no support underfoot).
    if prim in (PrimitiveType.FLY, PrimitiveType.LAUNCH):
        target = node.target or _lookahead_target(graph, node, scene)
        gravity_acts = prim is PrimitiveType.LAUNCH  # FLY is gravity-exempt
        if target and target in scene.objects:
            here = np.asarray(scene.objects[name].position, dtype=np.float64)
            there = np.asarray(scene.objects[target].position, dtype=np.float64)
            delta = there - here
            dist = float(np.linalg.norm(delta))
            if dist > 1e-9:
                # Travel to just short of the target: subtract only the flyer's own
                # radius (and a contact margin). The target's bounding radius is
                # not subtracted — for an elongated target such as a wall it is
                # dominated by the height and would leave the flyer well short of
                # the face it must strike.
                gap = max(dist - radius - cfg.contact_eps, 0.25 * dist)
                v = delta / dist * (gap / frames)
                if gravity_acts:
                    v = v.copy()
                    v[1] += 0.5 * gravity * frames
                return v, 0.0, 0.8
        # no target to aim at: cruise horizontally across the free runway
        direction, runway = _canvas_drive(scene, name)
        speed = _cruise_speed(runway, frames, cfg)
        return direction * speed, 0.0, 0.7

    # 3. Fall: straight down; gravity supplies the speed.
    if prim is PrimitiveType.FALL:
        return np.array([0.0, -float(cfg.motion_threshold)]), 0.0, 0.8

    # 3b. Swing: a tangential kick along the pivot circle so the pendulum leaves
    #     its rest point; the direction is toward the scene centre so a cradle
    #     swings inward, and gravity governs the arc thereafter. The speed is
    #     capped at the pendulum energy for a ~50° amplitude so the bob swings
    #     rather than whirling over the top of its pivot.
    if prim is PrimitiveType.SWING:
        # A lever with no compiled pivot (a seesaw on its fulcrum) is left at rest —
        # a tangential kick would drift it away with no restoring force. Only a real
        # pendulum, which has a compiled arm length, gets a swing.
        if pivot_length is None:
            return zero, 0.0, 0.6
        x_min, _, x_max, _ = scene.camera.canvas_world
        centre_x = 0.5 * (x_min + x_max)
        here = np.asarray(scene.objects[name].position, dtype=np.float64)
        sign = 1.0 if centre_x >= here[0] else -1.0
        speed = _cruise_speed(abs(centre_x - here[0]), frames, cfg)
        if gravity > 0.0:
            amp = 1.0 - math.cos(math.radians(50.0))
            speed = min(speed, math.sqrt(2.0 * gravity * pivot_length * amp))
        return np.array([sign * speed, 0.0]), 0.0, 0.6

    # 4. Any other moving first-node with an interaction target: aim at it slowly
    #    and let the dynamics take over.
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


def _surface_drive(scene: SceneGraph, name: str, surface) -> tuple[np.ndarray, float]:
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
    if forward >= backward:
        return tangent, max(forward, 0.0)
    return -tangent, max(backward, 0.0)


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
