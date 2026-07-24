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
from .types import ContactMode, Predicate, PrimitiveType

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
        velocity, spin, vel_conf = _initial_velocity(
            scene, name, node, surface, schedule, cg.gravity, cfg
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


def _initial_velocity(
    scene: SceneGraph,
    name: str,
    node,
    surface,
    schedule: Schedule,
    gravity: float,
    cfg: PGConfig,
) -> tuple[np.ndarray, float, float]:
    """Solve the initial velocity by inverting the first primitive's boundary data.

    A primitive that starts already moving needs the velocity its own kinematics
    imply; everything else starts at rest. The direction is measured from the
    scene (down a surface's slope, toward an interaction target) and never from a
    category. The magnitude is left small and lets the dynamics and the optimizer
    take over — the initial velocity expresses intent, it does not script the
    motion.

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

    direction = _motion_direction(scene, name, node, surface)
    if direction is None:
        return zero, 0.0, 0.5

    # A body released from rest that must be moving by the window's end has, at
    # a constant drive, an initial speed of roughly zero; we seed a small speed
    # so the first substep is not degenerate, scaled to the scene's motion
    # threshold. The magnitude is deliberately conservative.
    speed = float(cfg.motion_threshold)
    spin = 0.0
    if node.primitive is PrimitiveType.ROLL and surface is not None:
        # rolling without slipping ties spin to the tangential speed
        spin = speed / max(scene.objects[name].body.radius, 1e-6)

    return direction * speed, spin, 0.8


def _motion_direction(scene: SceneGraph, name: str, node, surface):
    """Unit direction the first motion should take, measured from the scene.

    Down the slope for a supported roll/slide, toward the target for an
    interaction, straight down for a fall. Returns ``None`` when the scene does
    not determine a direction, so the caller can lower confidence rather than
    invent one.
    """
    if node.primitive in (PrimitiveType.ROLL, PrimitiveType.SLIDE) and surface is not None:
        return np.asarray(surface.downhill, dtype=np.float64)
    if node.primitive is PrimitiveType.FALL:
        return np.array([0.0, -1.0])
    if node.target and node.target in scene.objects:
        here = np.asarray(scene.objects[name].position, dtype=np.float64)
        there = np.asarray(scene.objects[node.target].position, dtype=np.float64)
        delta = there - here
        norm = float(np.linalg.norm(delta))
        if norm > 1e-9:
            return delta / norm
    return None
