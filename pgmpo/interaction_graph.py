"""The interaction graph: multi-object coupling without pairwise hardcoding.

Objects evolve independently unless an edge connects them. That sentence is made
true here not by a special case in the integrator but by *block structure*: the
connected components of the interaction graph are the coupling blocks of the
constrained dynamics, so an object with no edges is integrated alone because its
block is a singleton. The ``n``-body case is the same code as the two-body case;
there is no ``if a and b`` anywhere.

Two series exist and are compared.

* **planned** ``G_hat_t`` — emitted from the motion graph's interactions and the
  schedule: the edges the plan *says* should appear, and when.
* **realized** ``G_t`` — detected during rollout from geometry alone: the edges
  that actually appeared.

:func:`compare` turns the difference between them into typed discrepancies
(``edge_missing``, ``edge_late``, ...), which map one-to-one onto violations of
the temporal and causal constraints. This is the principled replacement for the
legacy hand-rolled gap scan, and it is what makes "the collision happened four
frames late" a graph fact rather than a numeric coincidence.
"""

from __future__ import annotations

import numpy as np

from . import geom
from .config import PGConfig
from .contracts import (
    EdgeDiscrepancy,
    InteractionEdge,
    InteractionGraph,
    InteractionGraphSeries,
    Schedule,
    SceneGraph,
    StateTrajectory,
    WorldState,
)
from .types import InteractionEdgeType

__all__ = [
    "planned",
    "detect",
    "detect_series",
    "coupling_blocks",
    "compare",
    "edge_id",
]


# ==========================================================================
# the planned series — what the schedule says should happen
# ==========================================================================


def planned(schedule: Schedule) -> InteractionGraphSeries:
    """Build the planned interaction series from the schedule's events.

    Each scheduled interaction becomes an edge that appears from its nominal
    frame onward, so the planned series says *which* couplings the plan expects
    and *when*. This reads only the schedule, never the motion graph, keeping
    this module a geometry-and-data leaf.

    Args:
        schedule: The solved temporal network (Stage 2b output).

    Returns:
        The planned series over the clip.
    """
    graphs: list[InteractionGraph] = []
    for t in range(schedule.num_frames):
        edges: list[InteractionEdge] = []
        for ev in schedule.events:
            if t >= int(round(ev.t_nominal)) and len(ev.objects) >= 2:
                a, b = ev.objects[0], ev.objects[1]
                edges.append(
                    InteractionEdge(
                        id=edge_id(ev.kind, a, b), type=ev.kind, a=a, b=b
                    )
                )
        graphs.append(InteractionGraph(time=float(t), edges=edges))
    return InteractionGraphSeries(origin="planned", graphs=graphs)


def edge_id(kind: InteractionEdgeType, a: str, b: str) -> str:
    """Order-independent id for an edge, so ``(a, b)`` and ``(b, a)`` coincide."""
    lo, hi = sorted((a, b))
    return f"{kind.value}:{lo}|{hi}"


# ==========================================================================
# detection — geometry only
# ==========================================================================


def detect(X: WorldState, scene: SceneGraph, cfg: PGConfig) -> InteractionGraph:
    """Detect the coupling edges present at one instant, from geometry alone.

    Object-object edges come from the exact convex-decomposition distance
    (:func:`pgmpo.geom.body_distance`): a ``collision`` when the bodies touch and
    are approaching, a plain ``contact`` when they touch and are not. Object-
    surface ``support`` edges come from the polygon-to-plane gap. No plan and no
    label is consulted — this is what actually happened.

    Args:
        X: The world state to inspect.
        scene: Supplies polygons and surfaces; surfaces are infinite-mass
            vertices, so object-surface and object-object contact share a path.
        cfg: Supplies the contact threshold.

    Returns:
        The interaction graph at ``X.time``.
    """
    vertices = list(X.bodies) + [s.id for s in scene.surfaces]
    edges: list[InteractionEdge] = []
    eps = cfg.contact_eps

    parts = {name: _parts_world(scene, body) for name, body in X.bodies.items()}

    names = sorted(X.bodies)
    for i, a in enumerate(names):
        # object-object
        for bname in names[i + 1 :]:
            pa, pb = parts[a], parts[bname]
            if not pa or not pb:
                continue
            query = geom.body_distance(pa, pb)
            if query.distance <= eps:
                approaching = _closing_speed(X.bodies[a], X.bodies[bname], query.normal) < 0.0
                kind = (
                    InteractionEdgeType.COLLISION
                    if approaching
                    else InteractionEdgeType.CONTACT
                )
                edges.append(
                    InteractionEdge(
                        id=edge_id(kind, a, bname), type=kind, a=a, b=bname,
                        normal=[float(query.normal[0]), float(query.normal[1])],
                        distance=float(query.distance),
                    )
                )
        # object-surface support
        for surface in scene.surfaces:
            gap = geom.plane_gap(
                np.vstack(parts[a]),
                np.asarray(surface.p0, dtype=np.float64),
                np.asarray(surface.normal, dtype=np.float64),
            )
            if abs(gap) <= eps:
                edges.append(
                    InteractionEdge(
                        id=edge_id(InteractionEdgeType.SUPPORT, a, surface.id),
                        type=InteractionEdgeType.SUPPORT, a=a, b=surface.id,
                        normal=list(surface.normal), distance=float(gap),
                    )
                )

    return InteractionGraph(time=X.time, vertices=vertices, edges=edges)


def detect_series(
    trajectory: StateTrajectory, scene: SceneGraph, cfg: PGConfig
) -> InteractionGraphSeries:
    """Detect the realized interaction graph at every frame of a trajectory.

    Args:
        trajectory: A :class:`~pgmpo.contracts.StateTrajectory`.
        scene: The scene the states live in.
        cfg: Supplies the contact threshold.

    Returns:
        The realized series, frame by frame.
    """
    return InteractionGraphSeries(
        origin="realized",
        graphs=[detect(frame, scene, cfg) for frame in trajectory.frames],
    )


def _parts_world(scene: SceneGraph, body) -> list[np.ndarray]:
    obj = scene.objects.get(body.object)
    if obj is None:
        return []
    position = np.asarray(body.position, dtype=np.float64)
    return [geom.transform(q, position, body.orientation) for q in obj.body.parts_arrays()]


def _closing_speed(a, b, normal: np.ndarray) -> float:
    """Relative normal velocity of the pair; negative means approaching."""
    rel = np.asarray(b.velocity, dtype=np.float64) - np.asarray(a.velocity, dtype=np.float64)
    return float(rel @ np.asarray(normal, dtype=np.float64))


# ==========================================================================
# coupling structure — where independence comes from
# ==========================================================================


def coupling_blocks(g: InteractionGraph, movable: set[str] | None = None) -> list[list[str]]:
    """Connected components of the movable vertices — the KKT solve's blocks.

    Surfaces are infinite-mass vertices: they transmit support but are never
    integrated, so an edge *to* a surface does not couple two objects through it.
    Components are therefore computed over the movable vertices only, and edges
    that touch a surface are ignored for coupling. An object with no object-to-
    object edge comes back as a singleton block and is integrated alone.

    Args:
        g: The interaction graph at one instant.
        movable: The vertices that are actually integrated (objects). Defaults to
            every vertex that is not a surface endpoint of an edge.

    Returns:
        A list of blocks, each a sorted list of object names, blocks sorted by
        their first member — a deterministic partition.
    """
    if movable is None:
        surfaces = {e.b for e in g.edges if e.type is InteractionEdgeType.SUPPORT}
        movable = set(g.vertices) - surfaces

    parent = {v: v for v in movable}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in g.edges:
        if e.type is InteractionEdgeType.SUPPORT:
            continue  # a surface does not couple two objects
        if e.a in parent and e.b in parent:
            parent[find(e.a)] = find(e.b)

    blocks: dict[str, list[str]] = {}
    for v in movable:
        blocks.setdefault(find(v), []).append(v)
    return sorted((sorted(members) for members in blocks.values()), key=lambda b: b[0])


# ==========================================================================
# planned vs realized — the ordering verifier
# ==========================================================================


# Edge types that a plan actually predicts as *events*, so they are comparable
# against what the rollout realised. Support is ambient geometry — always present
# under a resting object — not something the plan schedules, so it is excluded.
_TRACKABLE: frozenset[InteractionEdgeType] = frozenset(
    {
        InteractionEdgeType.COLLISION,
        InteractionEdgeType.CONTACT,
        InteractionEdgeType.PUSH,
        InteractionEdgeType.ATTACH,
        InteractionEdgeType.PIVOT,
    }
)


def compare(
    planned: InteractionGraphSeries, realized: InteractionGraphSeries
) -> list[EdgeDiscrepancy]:
    """Diff the planned and realized interaction series into typed discrepancies.

    Interactions are matched by unordered object **pair**, not by exact type: a
    planned ``push`` and a realised ``contact`` between the same two objects are
    the same physical coupling seen from different phases, so the pair either
    interacted or it did not. A pair that never realises is ``edge_missing``; one
    that realises more than a frame after it was planned is ``edge_late``; a pair
    that couples without being planned is ``edge_spurious``. Support edges are
    excluded — they are ambient, not predicted. Each discrepancy maps onto a
    temporal/causal constraint, so this function *is* the ordering verifier.

    Args:
        planned: The expected series, from :func:`planned`.
        realized: The detected series, from :func:`detect_series`.

    Returns:
        Discrepancies in a stable order: missing, then late, then spurious.
    """
    planned_first = _first_frames(planned)
    realized_first = _first_frames(realized)

    out: list[EdgeDiscrepancy] = []

    for pair, (a, b, p_frame) in sorted(planned_first.items()):
        r = realized_first.get(pair)
        edge = f"{a}|{b}"
        if r is None:
            out.append(
                EdgeDiscrepancy(type="edge_missing", edge=edge, a=a, b=b,
                                planned_frame=p_frame, realized_frame=None)
            )
        elif r[2] - p_frame > 1:
            out.append(
                EdgeDiscrepancy(type="edge_late", edge=edge, a=a, b=b,
                                planned_frame=p_frame, realized_frame=r[2],
                                delta=r[2] - p_frame)
            )

    for pair, (a, b, r_frame) in sorted(realized_first.items()):
        if pair not in planned_first:
            out.append(
                EdgeDiscrepancy(type="edge_spurious", edge=f"{a}|{b}", a=a, b=b,
                                planned_frame=None, realized_frame=r_frame)
            )

    order = {"edge_missing": 0, "edge_late": 1, "edge_wrong_type": 2, "edge_spurious": 3}
    return sorted(out, key=lambda d: (order[d.type], d.edge))


def _first_frames(
    series: InteractionGraphSeries,
) -> dict[frozenset[str], tuple[str, str, int]]:
    """Earliest frame each trackable object pair first interacts, keyed by pair."""
    out: dict[frozenset[str], tuple[str, str, int]] = {}
    for t, g in enumerate(series.graphs):
        for e in g.edges:
            if e.type not in _TRACKABLE:
                continue
            pair = frozenset({e.a, e.b})
            if pair not in out:
                lo, hi = sorted((e.a, e.b))
                out[pair] = (lo, hi, t)
    return out
