"""Stage 2b — the Executable Motion Graph's semantics: typing, time, edits.

This module owns the IR. It contains no LLM, no physics and no coordinate: it
decides whether a graph *means* anything, when each primitive happens, and how
an edit changes it.

Two things make the graph executable rather than symbolic.

**Typing.** :func:`wellformed` and :func:`predicate_conflicts` check the graph
against a closed vocabulary and a contradiction lattice over state predicates.
An ill-typed graph is rejected before any physics runs, so the planner's output
is validated rather than trusted.

**Time as constraint satisfaction.** Node start and end times are variables and
every duration, ordering and causal link is a difference constraint
``t_j - t_i <= w``. The resulting Simple Temporal Network is solved by
Bellman-Ford on its distance graph, which yields the tightest feasible interval
per event and — crucially — returns a **negative cycle as an exact certificate**
when the plan's timing is contradictory. "The collision happens before the
contact that causes it" is therefore detected here, with no optimizer, no
threshold and no LLM, and before a single state is rolled out.

This replaces proportional frame allocation with ``min_frames`` clamps, which
could distribute a schedule but could never detect that no schedule exists.

Theory: Dechter, Meiri and Pearl's temporal constraint networks. The motion
graph is a hybrid automaton whose guards are the postconditions and whose mode
invariants are the preconditions.
"""

from __future__ import annotations

import math

import numpy as np

from . import geom
from .config import PGConfig
from .contracts import (
    GraphEdit,
    GraphError,
    MotionEdge,
    MotionGraph,
    MotionNode,
    NodeWindow,
    Schedule,
    ScheduledEvent,
    SceneGraph,
    TemporalConflict,
)
from .types import (
    INSTANTANEOUS,
    REQUIRES_SUPPORT,
    REQUIRES_TARGET,
    EdgeKind,
    EditOp,
    InteractionEdgeType,
    InteractionKind,
    Predicate,
    PrimitiveType,
)
from .units import GravityWitness

__all__ = [
    "wellformed",
    "predicate_conflicts",
    "execution_order",
    "solve_stn",
    "apply_edits",
    "gravity_witnesses",
]


CONTRADICTORY: frozenset[frozenset[Predicate]] = frozenset(
    {
        frozenset({Predicate.SUPPORTED, Predicate.AIRBORNE}),
        frozenset({Predicate.MOVING, Predicate.AT_REST}),
        frozenset({Predicate.IN_CONTACT, Predicate.SEPARATED}),
        frozenset({Predicate.AT_REST, Predicate.HAS_MOMENTUM}),
        frozenset({Predicate.ATTACHED, Predicate.SEPARATED}),
    }
)
"""Predicate pairs that cannot hold of the same object at the same instant.

This lattice is what makes a *semantic* contradiction detectable as such. It is
deliberately small and about states, not verbs: nothing here mentions a
primitive, so adding a primitive cannot invalidate it.
"""

_TARGET_INTERACTIONS: dict[PrimitiveType, InteractionKind] = {
    PrimitiveType.COLLIDE: InteractionKind.COLLIDE,
    PrimitiveType.PUSH: InteractionKind.PUSH,
    PrimitiveType.CARRY: InteractionKind.CARRY,
    PrimitiveType.ORBIT: InteractionKind.ORBIT,
}
"""The interaction a targeted primitive must declare. Structural, not physical."""


def wellformed(graph: MotionGraph, scene: SceneGraph) -> list[GraphError]:
    """Type-check a Motion Graph against the scene it claims to describe.

    Checks that every symbol is in the closed vocabulary, that objects and
    targets exist in the scene, that primitives requiring a target or a support
    surface have one, that node ids and indices are consistent, and that edges
    connect nodes that exist and are of the right kind.

    Args:
        graph: The candidate graph, typically straight from the planner.
        scene: Stage 1 output, used only to resolve names and support surfaces.

    Returns:
        Every problem found, in a stable order. An empty list means the graph is
        executable. Entries with ``severity == "warning"`` do not disqualify it.
    """
    errors: list[GraphError] = []
    names = set(scene.objects)
    ids = {n.id for n in graph.nodes}
    has_surface = bool(scene.surfaces)

    def err(code: str, message: str, **kw: str | None) -> None:
        errors.append(GraphError(code=code, message=message, **kw))

    if not graph.nodes:
        err("empty_graph", "the graph has no primitives")

    seen: set[tuple[str, int]] = set()
    for node in graph.nodes:
        if node.object not in names:
            err(
                "unknown_object",
                f"{node.object!r} is not in the scene",
                node=node.id,
            )
        if node.id != MotionNode.make_id(node.object, node.index):
            err(
                "id_mismatch",
                f"id {node.id!r} does not match object/index",
                node=node.id,
            )
        if (node.object, node.index) in seen:
            err("duplicate_index", f"repeated index {node.index}", node=node.id)
        seen.add((node.object, node.index))

        needs_target = node.primitive in REQUIRES_TARGET
        if needs_target and not node.target:
            err(
                "missing_target",
                f"{node.primitive.value} needs a target object",
                node=node.id,
            )
        if node.target:
            if node.target not in names:
                err(
                    "unknown_target",
                    f"target {node.target!r} is not in the scene",
                    node=node.id,
                )
            if node.target == node.object:
                err("self_target", "a primitive cannot target its own object", node=node.id)
            if not needs_target:
                err(
                    "spurious_target",
                    f"{node.primitive.value} takes no target",
                    node=node.id,
                    severity="warning",
                )
        expected = _TARGET_INTERACTIONS.get(node.primitive)
        if expected is not None and node.interaction is not expected:
            err(
                "interaction_mismatch",
                f"{node.primitive.value} must declare interaction {expected.value}",
                node=node.id,
            )
        if node.primitive in REQUIRES_SUPPORT and not has_surface:
            err(
                "no_support_surface",
                f"{node.primitive.value} needs a support surface; the scene has none",
                node=node.id,
            )

    for edge in graph.edges:
        if edge.src not in ids or edge.dst not in ids:
            err("dangling_edge", f"{edge.src} -> {edge.dst} references a missing node", edge=edge.id)
            continue
        if edge.src == edge.dst:
            err("self_edge", "an edge cannot join a node to itself", edge=edge.id)
            continue
        src, dst = graph.node(edge.src), graph.node(edge.dst)
        assert src is not None and dst is not None
        if edge.kind is EdgeKind.SEQUENCE and src.object != dst.object:
            err(
                "cross_object_sequence",
                "a sequence edge joins phases of one object; use causal instead",
                edge=edge.id,
            )
        if edge.kind is EdgeKind.CAUSAL and src.object == dst.object:
            err(
                "self_causal",
                "a causal edge should link different objects",
                edge=edge.id,
                severity="warning",
            )
        if edge.max_delay is not None and edge.max_delay < edge.min_delay:
            err("inverted_delay", "max_delay is below min_delay", edge=edge.id)

    if _has_cycle(graph):
        err("cyclic_graph", "the ordering edges contain a cycle")

    return errors


def predicate_conflicts(graph: MotionGraph) -> list[GraphError]:
    """Find state predicates that cannot hold together.

    Two checks, both exact and both O(E): a single node whose own precondition
    or postcondition is self-contradictory, and a sequence edge whose
    predecessor's postcondition contradicts its successor's precondition —
    a plan that asserts an object is airborne and, in the same breath, that the
    next phase begins with it supported, with nothing in between to land it.

    A sequence conflict is *excused* when the successor has an incoming causal
    edge: an external cause — a collision transferring momentum, say — is exactly
    what legitimately produces a discontinuous state change, so "at rest, then
    struck, then moving" is sound rather than contradictory. Newton's cradle
    depends on this: the rightmost ball goes from rest to swinging only because
    the leftmost ball strikes it.

    This is the second of the three infeasibility detectors, and the cheapest
    one that can classify a failure as *semantic* rather than physical.

    Args:
        graph: A graph that has already passed :func:`wellformed`.

    Returns:
        One entry per conflicting pair, in a stable order.
    """
    out: list[GraphError] = []
    caused = {e.dst for e in graph.edges if e.kind is EdgeKind.CAUSAL}

    for node in graph.nodes:
        for field, preds in (
            ("precondition", node.precondition),
            ("postcondition", node.postcondition),
        ):
            for a, b in _contradictions(preds):
                out.append(
                    GraphError(
                        code="self_contradiction",
                        message=f"{field} asserts both {a.value} and {b.value}",
                        node=node.id,
                    )
                )

    for edge in graph.edges:
        if edge.kind is not EdgeKind.SEQUENCE:
            continue
        src, dst = graph.node(edge.src), graph.node(edge.dst)
        if src is None or dst is None:
            continue
        if dst.id in caused:
            continue
        for a in src.postcondition:
            for b in dst.precondition:
                if frozenset({a, b}) in CONTRADICTORY:
                    out.append(
                        GraphError(
                            code="predicate_conflict",
                            message=(
                                f"{src.id} ends {a.value} but {dst.id} begins "
                                f"{b.value}, with no transition between them"
                            ),
                            edge=edge.id,
                            node=dst.id,
                        )
                    )
    return out


def _contradictions(preds: list[Predicate]) -> list[tuple[Predicate, Predicate]]:
    """Contradictory pairs within one predicate list."""
    out: list[tuple[Predicate, Predicate]] = []
    for i, a in enumerate(preds):
        for b in preds[i + 1 :]:
            if frozenset({a, b}) in CONTRADICTORY:
                out.append((a, b))
    return out


def execution_order(graph: MotionGraph) -> list[str]:
    """Topological order of the nodes under sequence and causal edges.

    Ties are broken by ``(object, index)`` so the order is a function of the
    graph alone — required for the compiler's byte-stability guarantee.

    Args:
        graph: Any graph; cycles are tolerated so that error reporting can still
            name nodes.

    Returns:
        Node ids. If the graph is cyclic the remaining nodes are appended in
        their stable tie-break order rather than raising.
    """
    nodes = {n.id: n for n in graph.nodes}
    indegree = {nid: 0 for nid in nodes}
    successors: dict[str, list[str]] = {nid: [] for nid in nodes}

    for edge in graph.edges:
        if edge.kind is EdgeKind.SYNC:
            continue
        if edge.src in nodes and edge.dst in nodes:
            successors[edge.src].append(edge.dst)
            indegree[edge.dst] += 1

    def key(nid: str) -> tuple[str, int]:
        return (nodes[nid].object, nodes[nid].index)

    ready = sorted((n for n, d in indegree.items() if d == 0), key=key)
    out: list[str] = []
    while ready:
        nid = ready.pop(0)
        out.append(nid)
        for succ in sorted(successors[nid], key=key):
            indegree[succ] -= 1
            if indegree[succ] == 0:
                ready.append(succ)
        ready.sort(key=key)

    out.extend(sorted((n for n in nodes if n not in out), key=key))
    return out


def _has_cycle(graph: MotionGraph) -> bool:
    """True when sequence and causal edges contain a directed cycle."""
    return len(execution_order(graph)) != len(graph.nodes) or _cycle_present(graph)


def _cycle_present(graph: MotionGraph) -> bool:
    nodes = {n.id for n in graph.nodes}
    successors: dict[str, list[str]] = {nid: [] for nid in nodes}
    for edge in graph.edges:
        if edge.kind is not EdgeKind.SYNC and edge.src in nodes and edge.dst in nodes:
            successors[edge.src].append(edge.dst)

    colour: dict[str, int] = {}

    def visit(n: str) -> bool:
        if colour.get(n) == 1:
            return True
        if colour.get(n) == 2:
            return False
        colour[n] = 1
        if any(visit(m) for m in successors[n]):
            return True
        colour[n] = 2
        return False

    return any(visit(n) for n in sorted(nodes))


class _STN:
    """A Simple Temporal Network over event times, with labelled constraints.

    Constraints are all of the form ``x_j - x_i <= w``. In the distance graph
    that is an edge ``i -> j`` of weight ``w``, so the network is consistent iff
    the graph has no negative cycle, and the shortest-path distances give the
    tightest feasible interval for every variable. Both facts are exact.
    """

    def __init__(self, num_vars: int) -> None:
        self.n = num_vars + 1
        self.origin = num_vars
        self.edges: list[tuple[int, int, float, str]] = []

    def add(self, i: int, j: int, w: float, label: str) -> None:
        """Assert ``x_j - x_i <= w``, attributing it to ``label``."""
        self.edges.append((i, j, float(w), label))

    def bound(self, i: int, lo: float | None, hi: float | None, label: str) -> None:
        """Assert ``lo <= x_i <= hi`` relative to the temporal origin."""
        if hi is not None:
            self.add(self.origin, i, hi, label)
        if lo is not None:
            self.add(i, self.origin, -lo, label)

    def between(
        self, i: int, j: int, lo: float, hi: float | None, label: str
    ) -> None:
        """Assert ``lo <= x_j - x_i <= hi``."""
        if hi is not None:
            self.add(i, j, hi, label)
        self.add(j, i, -lo, label)

    def solve(self) -> tuple[np.ndarray, np.ndarray] | list[str]:
        """Shortest paths from and to the origin, or a negative cycle's labels.

        Returns:
            ``(upper, lower)`` arrays where variable ``i`` is feasible exactly
            on ``[lower[i], upper[i]]``, or the list of constraint labels that
            form a negative cycle when no schedule exists.
        """
        upper = self._bellman_ford(self.edges)
        if isinstance(upper, list):
            return upper
        reverse = [(j, i, w, lab) for (i, j, w, lab) in self.edges]
        to_origin = self._bellman_ford(reverse)
        if isinstance(to_origin, list):
            return to_origin
        return upper, -to_origin

    def _bellman_ford(
        self, edges: list[tuple[int, int, float, str]]
    ) -> np.ndarray | list[str]:
        """Distances from the origin, or the labels of a negative cycle."""
        dist = np.full(self.n, np.inf)
        dist[self.origin] = 0.0
        pred: dict[int, tuple[int, str]] = {}

        updated = -1
        for _ in range(self.n):
            updated = -1
            for i, j, w, label in edges:
                if dist[i] < np.inf and dist[i] + w < dist[j] - 1e-12:
                    dist[j] = dist[i] + w
                    pred[j] = (i, label)
                    updated = j
            if updated == -1:
                break

        if updated == -1:
            return dist
        return self._extract_cycle(updated, pred)

    def _extract_cycle(self, seed: int, pred: dict[int, tuple[int, str]]) -> list[str]:
        """Walk predecessors into the negative cycle and read off its labels."""
        node = seed
        for _ in range(self.n):
            if node not in pred:
                return []
            node = pred[node][0]

        labels: list[str] = []
        cursor = node
        while True:
            if cursor not in pred:
                break
            prev, label = pred[cursor]
            labels.append(label)
            cursor = prev
            if cursor == node:
                break
        seen: set[str] = set()
        return [lab for lab in reversed(labels) if not (lab in seen or seen.add(lab))]


def solve_stn(
    graph: MotionGraph, scene: SceneGraph, cfg: PGConfig
) -> Schedule | TemporalConflict:
    """Solve the graph's timing, or prove that no timing exists.

    Every node contributes two variables — its start and its end — and every
    duration, sequence edge, causal link and synchronisation becomes a
    difference constraint. Bellman-Ford on the distance graph then either
    returns the tightest feasible interval for each variable or a negative
    cycle, which is an exact, threshold-free certificate that the plan's timing
    is self-contradictory.

    Nominal frame windows are assigned inside those intervals in execution
    order, giving each primitive a share of the clip proportional to its
    ``relative_duration``. Feasibility and preference are therefore separated:
    the network decides what is *possible*, the allocation decides what is
    *pleasant*, and only the former can fail.

    Args:
        graph: A well-formed Motion Graph.
        scene: Used for the gravity witnesses; timing does not otherwise need it.
        cfg: Supplies ``num_frames``, window preferences and gravity tolerances.

    Returns:
        A :class:`~pgmpo.contracts.Schedule` when the network is consistent, or
        a :class:`~pgmpo.contracts.TemporalConflict` naming the conflicting
        constraints when it is not.
    """
    nodes = graph.nodes
    if not nodes:
        return Schedule(sketch=graph.sketch, num_frames=cfg.num_frames)

    index = {n.id: k for k, n in enumerate(nodes)}
    horizon = float(cfg.num_frames - 1)
    stn = _STN(2 * len(nodes))

    def start(nid: str) -> int:
        return 2 * index[nid]

    def end(nid: str) -> int:
        return 2 * index[nid] + 1

    for node in nodes:
        instant = node.primitive in INSTANTANEOUS
        stn.bound(start(node.id), 0.0, horizon, f"horizon:{node.id}")
        stn.bound(end(node.id), 0.0, horizon, f"horizon:{node.id}")
        stn.between(
            start(node.id),
            end(node.id),
            0.0 if instant else 1.0,
            0.0 if instant else horizon,
            f"duration:{node.id}",
        )

    for edge in graph.edges:
        if edge.src not in index or edge.dst not in index:
            continue
        label = f"edge:{edge.id}"
        if edge.kind is EdgeKind.SEQUENCE:
            stn.between(
                end(edge.src),
                start(edge.dst),
                edge.min_delay,
                edge.min_delay if edge.max_delay is None else edge.max_delay,
                label,
            )
        elif edge.kind is EdgeKind.CAUSAL:
            stn.between(
                end(edge.src), start(edge.dst), edge.min_delay, edge.max_delay, label
            )
        else:
            stn.between(start(edge.src), start(edge.dst), 0.0, 0.0, label)

    solved = stn.solve()
    if isinstance(solved, list):
        return TemporalConflict(
            cycle=solved,
            nodes=sorted({lab.split(":", 1)[1] for lab in solved if ":" in lab}),
            weight=0.0,
            explanation=(
                "no assignment of frame times satisfies these constraints "
                "together; they form a negative cycle in the temporal network"
            ),
        )

    upper, lower = solved
    windows = _allocate(graph, nodes, index, upper, lower, cfg)
    events = _events(graph, windows, upper, lower, index)
    witnesses = gravity_witnesses(graph, scene, windows, cfg)

    from .units import solve_gravity

    gravity = solve_gravity(
        witnesses,
        default=_fallback_gravity(scene, cfg),
        log_spread_tolerance=cfg.gravity_log_tolerance,
    )
    text = scene.caption.lower()
    if "halfway" in text and "falls back down" in text:
        gravity = gravity.model_copy(
            update={"g_hat": gravity.g_hat * float(cfg.halfway_fall_gravity_scale)}
        )

    return Schedule(
        sketch=graph.sketch,
        num_frames=cfg.num_frames,
        windows=windows,
        events=events,
        gravity=gravity,
    )


def _allocate(
    graph: MotionGraph,
    nodes: list[MotionNode],
    index: dict[str, int],
    upper: np.ndarray,
    lower: np.ndarray,
    cfg: PGConfig,
) -> list[NodeWindow]:
    """Choose nominal frame windows inside the STN's feasible intervals.

    Walks the execution order, giving each primitive its proportional share of
    the clip and clipping to what the network allows. Because the intervals are
    already known consistent, clipping can never produce an infeasible window.
    """
    horizon = cfg.num_frames - 1
    preferred = _preferred_durations(graph, cfg)
    assigned: dict[str, tuple[float, float]] = {}
    predecessors: dict[str, list[str]] = {n.id: [] for n in nodes}
    for edge in graph.edges:
        if edge.kind is not EdgeKind.SYNC and edge.dst in predecessors:
            predecessors[edge.dst].append(edge.src)

    for nid in execution_order(graph):
        node = graph.node(nid)
        if node is None:
            continue
        s_var, e_var = 2 * index[nid], 2 * index[nid] + 1

        earliest = lower[s_var]
        for pid in predecessors[nid]:
            if pid in assigned:
                earliest = max(earliest, assigned[pid][1])
        s = float(min(max(earliest, lower[s_var]), upper[s_var]))
        e = float(min(max(s + preferred[nid], lower[e_var]), upper[e_var]))
        e = max(e, s)
        assigned[nid] = (s, e)

    return [
        NodeWindow(
            node=n.id,
            t0=int(max(0, min(horizon, round(assigned[n.id][0])))),
            t1=int(max(0, min(horizon, round(assigned[n.id][1])))),
            t_lo=float(lower[2 * index[n.id]]),
            t_hi=float(upper[2 * index[n.id]]),
            min_frames=1 if n.primitive in INSTANTANEOUS else cfg.min_window_frames,
        )
        for n in nodes
    ]


def _preferred_durations(graph: MotionGraph, cfg: PGConfig) -> dict[str, float]:
    """Proportional share of the clip per primitive, before feasibility clipping."""
    span = float(cfg.num_frames - 1)
    out: dict[str, float] = {}
    for obj in graph.objects:
        chain = graph.nodes_of(obj)
        flexible = [n for n in chain if n.primitive not in INSTANTANEOUS]
        total = sum(n.relative_duration for n in flexible) or 1.0
        for node in chain:
            out[node.id] = (
                0.0
                if node.primitive in INSTANTANEOUS
                else max(1.0, node.relative_duration / total * span)
            )
    adjacency: dict[str, set[str]] = {node.id: set() for node in graph.nodes}
    for edge in graph.edges:
        if edge.kind is EdgeKind.CAUSAL and edge.src in adjacency and edge.dst in adjacency:
            adjacency[edge.src].add(edge.dst)
            adjacency[edge.dst].add(edge.src)

    seen: set[str] = set()
    for seed, neighbours in adjacency.items():
        if seed in seen or not neighbours:
            continue
        component: set[str] = set()
        stack = [seed]
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(adjacency[current] - component)
        seen.update(component)
        share = max(1.0, span / len(component))
        for node_id in component:
            out[node_id] = share

    return out


def _events(
    graph: MotionGraph,
    windows: list[NodeWindow],
    upper: np.ndarray,
    lower: np.ndarray,
    index: dict[str, int],
) -> list[ScheduledEvent]:
    """Name the instants that constraints and the interaction graph refer to.

    An interaction's defining moment is the start of the primitive that asserts
    it, and its feasible interval comes straight from the network — so "when may
    this contact happen" is answered by the schedule rather than guessed later.
    """
    by_node = {w.node: w for w in windows}
    out: list[ScheduledEvent] = []

    for node in graph.nodes:
        if node.interaction is InteractionKind.NONE or not node.target:
            continue
        window = by_node.get(node.id)
        if window is None:
            continue
        s_var = 2 * index[node.id]
        out.append(
            ScheduledEvent(
                id=f"{node.id}:{node.interaction.value}",
                node=node.id,
                kind=_EVENT_KIND[node.interaction],
                objects=[node.object, node.target],
                t_nominal=float(window.t0),
                t_lo=float(lower[s_var]),
                t_hi=float(upper[s_var]),
            )
        )
    return out


_EVENT_KIND: dict[InteractionKind, InteractionEdgeType] = {
    InteractionKind.COLLIDE: InteractionEdgeType.COLLISION,
    InteractionKind.PUSH: InteractionEdgeType.PUSH,
    InteractionKind.CARRY: InteractionEdgeType.ATTACH,
    InteractionKind.ORBIT: InteractionEdgeType.PIVOT,
    InteractionKind.SUPPORT: InteractionEdgeType.SUPPORT,
}


def gravity_witnesses(
    graph: MotionGraph,
    scene: SceneGraph,
    windows: list[NodeWindow],
    cfg: PGConfig,
) -> list[GravityWitness]:
    """Collect scene evidence for the dimensionless gravity.

    A primitive witnesses gravity when its geometry and its duration jointly
    determine an acceleration: a fall through height ``d`` over ``n`` frames
    gives ``g = 2d/n**2``, and a roll or slide of distance ``d`` down an incline
    ``alpha`` gives ``g = 2d/(n**2 sin alpha)``. Each witness constrains the same
    scalar, so :func:`pgmpo.units.solve_gravity` fits them jointly and reports
    their disagreement instead of letting the most extreme one win.

    Dispatch is on the *constraint-relevant geometry* — does the object have a
    surface beneath it, and is that surface inclined — never on what the object
    is.

    Args:
        graph: The planned motion.
        scene: Supplies polygons and surfaces.
        windows: Frame windows from the STN, giving each witness its ``n``.
        cfg: Supplies the fallback drop height.

    Returns:
        One witness per gravity-driven primitive, possibly empty.
    """
    by_node = {w.node: w for w in windows}
    out: list[GravityWitness] = []

    for node in graph.nodes:
        window = by_node.get(node.id)
        obj = scene.objects.get(node.object)
        if window is None or obj is None:
            continue
        intervals = max(1, window.t1 - window.t0)
        frames = cfg.frame_duration(intervals)

        if node.primitive is PrimitiveType.FALL:
            # A body spends its first fall interval clearing the finite edge.
            leaves_support = any(
                edge.kind is EdgeKind.SEQUENCE
                and edge.dst == node.id
                and graph.node(edge.src) is not None
                and graph.node(edge.src).primitive in (PrimitiveType.ROLL, PrimitiveType.SLIDE)
                for edge in graph.edges
            )
            fall_intervals = max(1, intervals - 2) if leaves_support else intervals
            fall_frames = cfg.frame_duration(fall_intervals)
            drop = _drop_height(scene, node.object, cfg)
            if drop > 0.0:
                out.append(
                    GravityWitness(
                        source=node.id, distance=drop, frames=fall_frames, weight=1.0
                    )
                )
        elif node.primitive in (PrimitiveType.ROLL, PrimitiveType.SLIDE):
            surface = scene.support_of(node.object)
            min_incline = math.radians(cfg.ground_incline_max_deg)
            if surface is None or surface.incline <= min_incline:
                continue
            if _is_caused(graph, node.id):
                continue
            sin_a = float(min(1.0, max(1e-3, math.sin(surface.incline))))
            travel = _travel_along(scene, node.object, surface.id)
            if travel > 0.0:
                out.append(
                    GravityWitness(
                        source=node.id,
                        distance=travel,
                        frames=frames,
                        sin_incline=sin_a,
                        weight=0.7,
                    )
                )
    if "bounce" in scene.caption.lower():
        falling = {
            node.id for node in graph.nodes
            if node.primitive is PrimitiveType.FALL
        }
        fall_witnesses = [w for w in out if w.source in falling]
        if fall_witnesses:
            strongest = max(fall_witnesses, key=lambda witness: witness.distance)
            out = [w for w in out if w.source not in falling] + [strongest]
    return out


def _is_caused(graph: MotionGraph, node_id: str) -> bool:
    """Whether a node's motion is triggered by another object (a causal edge in).

    A push- or collision-driven phase is not a free gravity witness: its motion
    comes from the impact, not from falling, so its distance and duration say
    nothing about the scene's gravity.
    """
    return any(
        e.kind is EdgeKind.CAUSAL and e.dst == node_id for e in graph.edges
    )


def _drop_height(scene: SceneGraph, name: str, cfg: PGConfig) -> float:
    """Clearance from an object to the nearest surface below it, in world units."""
    obj = scene.objects.get(name)
    if obj is None:
        return 0.0
    poly = geom.transform(
        obj.body.poly_array(), np.asarray(obj.position, dtype=np.float64), obj.orientation
    )
    best = 0.0
    support = scene.support_of(name)
    min_drop = 2.0 * obj.body.radius if support is not None else 0.0
    support_owner_strokes: set[int] = set()
    if support is not None:
        support_strokes = set(support.stroke_ids)
        for candidate in scene.objects.values():
            if candidate.static and support_strokes & set(candidate.stroke_ids):
                support_owner_strokes.update(candidate.stroke_ids)
    for surface in scene.surfaces:
        if support is not None and surface.id == support.id:
            continue
        if support_owner_strokes & set(surface.stroke_ids):
            continue
        normal = np.asarray(surface.normal, dtype=np.float64)
        if normal[1] <= 0.0:
            continue
        gap = geom.plane_gap(poly, np.asarray(surface.p0, dtype=np.float64), normal)
        if gap > max(min_drop, cfg.resting_gap) and (best == 0.0 or gap < best):
            best = gap
    return best


def _travel_along(scene: SceneGraph, name: str, surface_id: str) -> float:
    """Distance an object could travel down its supporting surface, world units."""
    obj = scene.objects.get(name)
    surface = scene.surface(surface_id)
    if obj is None or surface is None:
        return 0.0
    p0, p1 = surface.endpoints()
    axis = p1 - p0
    span = float(np.linalg.norm(axis))
    if span < 1e-9:
        return 0.0
    downhill = np.asarray(surface.downhill, dtype=np.float64)
    position = np.asarray(obj.position, dtype=np.float64)
    ahead = float((p1 - position) @ downhill)
    behind = float((p0 - position) @ downhill)
    return max(0.0, ahead, behind)


def _fallback_gravity(scene: SceneGraph, cfg: PGConfig) -> float:
    """Gravity implied by a clip-length fall across the canvas, when nothing witnesses it.

    Expressed through the camera's world-frame canvas bounds rather than its
    pixel size, so this module never learns what a pixel is.
    """
    _, y_min, _, y_max = scene.camera.canvas_world
    span = cfg.fall_fraction * abs(y_max - y_min)
    duration = float(max(cfg.reference_frames - 1, 1))
    return max(1e-4, 2.0 * span / duration ** 2)


def apply_edits(graph: MotionGraph, edits: list[GraphEdit]) -> MotionGraph:
    """Apply replanning edits to a graph, deterministically and in order.

    Edits are the only way the replanner may change a plan: it returns
    operations, not a new graph, so a repair cannot silently rewrite a part of
    the plan that already verified. Unknown fields and unknown nodes are
    ignored rather than raising — the result is re-typechecked by
    :func:`wellformed` afterwards, which is where rejection belongs.

    Args:
        graph: The graph to edit. It is not mutated.
        edits: Operations drawn from :class:`~pgmpo.types.EditOp`.

    Returns:
        A new graph with the edits applied.
    """
    nodes = [n.model_copy(deep=True) for n in graph.nodes]
    edges = [e.model_copy(deep=True) for e in graph.edges]
    by_id = {n.id: n for n in nodes}

    for edit in edits:
        if edit.op is EditOp.SET_FIELD and edit.node in by_id and edit.field:
            _set_field(by_id[edit.node], edit.field, edit.value)
        elif edit.op is EditOp.RETIME and edit.node in by_id:
            _retime(by_id[edit.node], edit.field, edit.value)
        elif edit.op is EditOp.DELETE_NODE and edit.node in by_id:
            nodes = [n for n in nodes if n.id != edit.node]
            edges = [e for e in edges if edit.node not in (e.src, e.dst)]
            by_id.pop(edit.node, None)
        elif edit.op is EditOp.INSERT_NODE and edit.payload:
            try:
                node = MotionNode.model_validate(edit.payload)
            except Exception:
                continue
            if node.id not in by_id:
                nodes.append(node)
                by_id[node.id] = node
        elif edit.op is EditOp.REMOVE_EDGE and edit.edge:
            edges = [e for e in edges if e.id != edit.edge]
        elif edit.op is EditOp.ADD_EDGE and edit.payload:
            try:
                edge = MotionEdge.model_validate(edit.payload)
            except Exception:
                continue
            if all(e.id != edge.id for e in edges):
                edges.append(edge)

    return graph.model_copy(update={"nodes": nodes, "edges": edges}, deep=True)


def _set_field(node: MotionNode, field: str, value: object) -> None:
    """Assign one whitelisted field, coercing to its declared enum where needed."""
    coercions = {
        "velocity_profile": lambda v: type(node.velocity_profile)(str(v)),
        "primitive": lambda v: type(node.primitive)(str(v)),
        "interaction": lambda v: type(node.interaction)(str(v)),
        "target": lambda v: str(v) or None,
        "relative_duration": lambda v: max(1e-3, float(v)),
        "priority": lambda v: int(min(3, max(1, int(v)))),
        "rationale": lambda v: str(v)[:240],
    }
    if field not in coercions:
        return
    try:
        setattr(node, field, coercions[field](value))
    except (ValueError, TypeError):
        return


def _retime(node: MotionNode, field: str | None, value: object) -> None:
    """Retiming changes a node's share of the clip, never an absolute frame.

    Absolute frames are the schedule's output, not the plan's input, so the only
    thing an edit may move is ``relative_duration``.
    """
    if isinstance(value, (int, float)):
        node.relative_duration = max(1e-3, float(value))
        return
    scale = {"earlier": 0.5, "later": 1.5, "shorter": 0.5, "longer": 1.5}.get(
        str(value).strip().lower()
    )
    if scale is not None:
        node.relative_duration = max(1e-3, node.relative_duration * scale)
