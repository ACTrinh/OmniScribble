"""Stage 5 — the forward model: states through time under compiled constraints.

``rollout`` turns ``(x0, motion graph, constraint graph, control parameters)``
into a state trajectory. It is a **pure function**: the same inputs always give
the same trajectory, and it imports neither the optimizer nor ``torch``. This is
the design's separation made structural — *MPPI is the optimizer, not the physics
engine* — enforced by the architecture test, not merely promised. The optimizer
later calls this function; it never reimplements it.

The integrator is event-driven and hybrid. Between guard crossings the motion is
the smooth flow of the one KKT law in :mod:`pgmpo.physics_dynamics`; at a
crossing (a collision) an impulsive reset map fires, located by bisection inside
the substep. Holonomic constraints (support, pivot, orbit, attach) enter the KKT
as Jacobian rows; the rolling-without-slipping constraint enters as a velocity
projection; collisions are impulses; and hard projectable position constraints
are restored by projection, whose velocity change is charged against confidence.

Everything is assembled from the constraint graph by *kind*, never by object
name. Which rows appear in ``J`` is decided by which constraints are active,
which is decided by the geometry — so an object with no active coupling is
integrated alone, exactly as the interaction graph's block structure requires.
"""

from __future__ import annotations

import numpy as np

from . import geom, interaction_graph, physics_dynamics as pd
from .config import PGConfig
from .constraint_graph import ConstraintGraph, _Context
from .contracts import (
    BodyState,
    Constraint,
    MotionGraph,
    PhysicsEvent,
    RolloutResult,
    StateTrajectory,
    StepTrace,
    WorldState,
)
from .types import (
    ConstraintKind,
    ContactMode,
    Hardness,
    InteractionEdgeType,
    Predicate,
    Relation,
    VelocityProfile,
)

__all__ = ["rollout", "rollout_batch"]

_HOLONOMIC = frozenset(
    {
        ConstraintKind.CONTINUOUS_SUPPORT,
        ConstraintKind.PIVOT,
        ConstraintKind.ORBIT,
        ConstraintKind.ATTACH,
        ConstraintKind.CABLE,
        ConstraintKind.STAY_ON_SEGMENT,
    }
)
_VELOCITY = frozenset({ConstraintKind.NON_SLIDING})
_CONSTANT_JAC = frozenset(
    {ConstraintKind.CONTINUOUS_SUPPORT, ConstraintKind.STAY_ON_SEGMENT}
)
_COLLISION = frozenset({ConstraintKind.NO_PENETRATE})
_MIN_SUPPORT_NORMAL_Y = float(np.cos(np.radians(80.0)))
_ANCHOR_MASS = 1.0e6
_LEAVES_SURFACE = frozenset(
    {ConstraintKind.AIRBORNE}
)


def rollout(
    x0: WorldState,
    graph: MotionGraph,
    cg: ConstraintGraph,
    theta: np.ndarray | None,
    cfg: PGConfig,
) -> RolloutResult:
    """Integrate the scene forward under the compiled constraints.

    Args:
        x0: The initial world state (Stage 4 output).
        graph: The motion plan; read for control-parameter provenance and gravity
            loading.
        cg: The compiled constraint graph; supplies residuals, Jacobians, active
            sets and the control-parameter schema.
        theta: A packed control-parameter vector, or ``None`` to use the priors.
            Any value inside the schema's bounds yields a dynamically consistent
            trajectory, because the dynamics are integrated for real.
        cfg: Supplies frame count, substeps, Baumgarte coefficient and tolerances.

    Returns:
        A :class:`~pgmpo.contracts.RolloutResult` carrying the state trajectory,
        the realized interaction series, per-substep traces, and an ``ok`` flag.
    """
    try:
        return _rollout(x0, graph, cg, theta, cfg)
    except (np.linalg.LinAlgError, ValueError, KeyError) as exc:
        traj = StateTrajectory(sketch=cg.scene.sketch, num_frames=cfg.num_frames,
                               frames=[x0.model_copy(deep=True)], stage="rolled")
        return RolloutResult(
            trajectory=traj,
            interactions=interaction_graph.detect_series(traj, cg.scene, cfg),
            ok=False, error=f"{type(exc).__name__}: {exc}",
        )


def rollout_batch(
    x0: WorldState,
    graph: MotionGraph,
    cg: ConstraintGraph,
    thetas: np.ndarray,
    cfg: PGConfig,
) -> list[RolloutResult]:
    """Roll out a batch of control parameters, for the optimizer's inner loop.

    Semantically identical to calling :func:`rollout` once per row of ``thetas``;
    provided as one entry point so MPPI has a single vectorisation seam. The
    trajectories are independent, so the loop is embarrassingly parallel and the
    result order matches the input order.

    Args:
        x0: Shared initial state.
        graph: Shared motion plan.
        cg: Shared constraint graph.
        thetas: ``(M, d)`` array of candidate parameter vectors.
        cfg: Shared config.

    Returns:
        One :class:`~pgmpo.contracts.RolloutResult` per row, in order.
    """
    return [rollout(x0, graph, cg, np.asarray(row, dtype=np.float64), cfg)
            for row in np.atleast_2d(thetas)]


def _rollout(
    x0: WorldState,
    graph: MotionGraph,
    cg: ConstraintGraph,
    theta: np.ndarray | None,
    cfg: PGConfig,
) -> RolloutResult:
    scene = cg.scene
    order = sorted(x0.bodies)
    n = len(order)
    idx = {name: k for k, name in enumerate(order)}

    masses = np.array([scene.objects[nm].body.mass for nm in order])
    inertias = np.array([scene.objects[nm].body.inertia for nm in order])
    radii = {nm: scene.objects[nm].body.radius for nm in order}
    M = pd.mass_matrix(masses, inertias)

    params = _unpack(theta, cg)
    gravity = params["gravity"]
    ctx = _Context(scene, gravity)

    declared_static = {nm for nm in order if scene.objects[nm].static}
    visual, cable_loads = _mechanism_members(cg)
    singleton_rest = {
        name
        for name in order
        if len(graph.nodes_of(name)) == 1
        and Predicate.AT_REST in graph.nodes_of(name)[0].postcondition
    }
    gravity_windows: dict[str, list[tuple[int, int]]] = {}
    for constraint in cg.constraints:
        if constraint.kind is not ConstraintKind.GRAVITY_LOAD or not constraint.scope:
            continue
        name = constraint.scope[0]
        if name in declared_static or name in visual or name in singleton_rest:
            continue
        gravity_windows.setdefault(name, []).append(
            (int(constraint.support.t0), int(constraint.support.t1))
        )
    fly_windows: dict[str, tuple[int, int]] = {}
    for c in cg.constraints:
        if c.kind is ConstraintKind.INSIDE_CANVAS and c.scope:
            nm = c.scope[0]
            lo, hi = int(c.support.t0), int(c.support.t1)
            if nm in fly_windows:
                lo = min(lo, fly_windows[nm][0])
                hi = max(hi, fly_windows[nm][1])
            fly_windows[nm] = (lo, hi)
    fly_bodies = set(fly_windows) - cable_loads
    fly_altitude = {nm: float(x0.bodies[nm].position[1]) for nm in fly_bodies
                    if nm in x0.bodies}
    pivoted = {
        c.scope[0]
        for c in cg.constraints
        if c.kind is ConstraintKind.PIVOT and c.scope
    }
    anchored = declared_static | singleton_rest | visual
    no_tumble = {
        nm for nm in order
        if scene.objects[nm].elongation > cfg.round_elongation_max
    } - pivoted - visual
    orient0 = {nm: float(x0.bodies[nm].orientation) for nm in no_tumble if nm in x0.bodies}
    frozen = ({
        c.scope[0]
        for c in cg.constraints
        if c.kind is ConstraintKind.PIVOT and c.params.get("anchor_only") and c.scope
    } | declared_static | singleton_rest | visual)
    frozen_pose = {
        nm: (list(x0.bodies[nm].position), float(x0.bodies[nm].orientation))
        for nm in frozen if nm in x0.bodies
    }
    drive_nodes = {
        n.id: n.object for n in graph.nodes
        if n.velocity_profile is VelocityProfile.CONSTANT
        and Predicate.MOVING in n.postcondition
        and n.object not in fly_bodies
    }
    driven = set(drive_nodes.values())
    drive_velocity = {nm: list(x0.bodies[nm].velocity) for nm in driven if nm in x0.bodies}
    drive_windows = _object_windows(cg, drive_nodes)
    for edge in graph.edges:
        if edge.kind.value != "sequence" or edge.src not in drive_nodes:
            continue
        name = drive_nodes[edge.src]
        if name in drive_windows:
            lo, hi = drive_windows[name]
            # _substep observes the previous output frame via state.time.
            drive_windows[name] = (lo, max(lo, hi - 2))
    impulse_frames = {
        node_id: window[0]
        for node_id, window in _node_windows(cg, set(params["impulses"])).items()
    }
    release_damping: dict[int, list[tuple[str, float]]] = {}
    for constraint in cg.constraints:
        if not constraint.scope or "release_speed_scale" not in constraint.params:
            continue
        release_damping.setdefault(int(constraint.support.t0), []).append(
            (constraint.scope[0], float(constraint.params["release_speed_scale"]))
        )

    state = x0.model_copy(deep=True)
    state.gravity = gravity
    _apply_impulses(state, params, impulse_frames, at_frame=0)
    _apply_release_damping(state, release_damping, at_frame=0)

    frames: list[WorldState] = [_snapshot(state, cg, ctx, 0)]
    events: list[PhysicsEvent] = []
    traces: list[StepTrace] = []
    contacting: set[frozenset[str]] = set()
    impacted: set[str] = set()
    tip_started: set[str] = set()

    dt = cfg.frame_dt / cfg.substeps
    for frame in range(1, cfg.num_frames):
        _apply_impulses(state, params, impulse_frames, at_frame=frame)
        _apply_release_damping(state, release_damping, at_frame=frame)
        for _ in range(cfg.substeps):
            trace = _substep(state, cg, ctx, masses, inertias, radii, M, order, idx,
                             gravity, dt, cfg, events, params, contacting, impacted, tip_started, gravity_windows,
                             fly_bodies, fly_altitude, fly_windows, pivoted, anchored,
                             no_tumble, orient0, frozen_pose, visual, driven,
                             drive_velocity, drive_windows)
            traces.append(trace)
        state.time = float(frame)
        frames.append(_snapshot(state, cg, ctx, frame))

    trajectory = StateTrajectory(
        sketch=scene.sketch, num_frames=cfg.num_frames, substeps=cfg.substeps,
        frames=frames, events=events, stage="rolled",
        meta={"gravity": float(gravity)},
    )
    return RolloutResult(
        trajectory=trajectory,
        interactions=interaction_graph.detect_series(trajectory, scene, cfg),
        traces=traces, ok=True,
    )


def _substep(
    state: WorldState,
    cg: ConstraintGraph,
    ctx: _Context,
    masses: np.ndarray,
    inertias: np.ndarray,
    radii: dict[str, float],
    M: np.ndarray,
    order: list[str],
    idx: dict[str, int],
    gravity: float,
    dt: float,
    cfg: PGConfig,
    events: list[PhysicsEvent],
    params: dict,
    contacting: set[frozenset[str]],
    impacted: set[str],
    tip_started: set[str],
    gravity_windows: dict[str, list[tuple[int, int]]],
    fly_bodies: set[str],
    fly_altitude: dict[str, float],
    fly_windows: dict[str, tuple[int, int]],
    pivoted: set[str],
    anchored: set[str],
    no_tumble: set[str],
    orient0: dict[str, float],
    frozen_pose: dict[str, tuple[list[float], float]],
    visual: set[str],
    driven: set[str],
    drive_velocity: dict[str, list[float]],
    drive_windows: dict[str, tuple[int, int]],
) -> StepTrace:
    """Advance one substep: assemble, solve, integrate, project, resolve events."""
    frame = int(round(state.time))
    active = cg.active_set(state, frame)
    _activate_tips(state, active, frame, tip_started, cfg)

    holonomic = [c for c in active if c.kind in _HOLONOMIC and c.hardness is Hardness.HARD
                 and _binding(c, cg, state)]
    kkt = [c for c in holonomic
           if not (c.kind is ConstraintKind.PIVOT and c.params.get("anchor_only"))]
    J, g = _assemble_jacobian(kkt, cg, state, ctx, order)
    jdot_qdot = _jdot_qdot(kkt, cg, state, ctx, order, J)

    loaded = _gravity_mask(gravity_windows, order, idx, frame)
    f = pd.gravity_forces(masses, gravity, loaded)
    f += _control_forces(active, params, order, idx, frame, cfg)
    f += _spring_forces(active, state, order, idx)

    qdot = _stack_velocity(state, order)
    b = pd.baumgarte_rhs(jdot_qdot, J, qdot, g, cfg.baumgarte)
    qddot, lam = pd.kkt_accel(M, f, J, b)

    q = _stack_position(state, order)
    q_next, qdot_next = pd.integrate_semi_implicit(q, qdot, qddot, dt)
    _unstack(state, order, q_next, qdot_next, qddot)

    for nm in fly_bodies:
        body = state.bodies.get(nm)
        window = fly_windows.get(nm)
        if body is not None and nm in fly_altitude and window is not None \
                and window[0] <= frame <= window[1]:
            body.position = [float(body.position[0]), fly_altitude[nm]]
            body.velocity = [float(body.velocity[0]), 0.0]

    for nm in no_tumble:
        body = state.bodies.get(nm)
        if body is not None:
            body.orientation = orient0.get(nm, 0.0)
            body.angular_velocity = 0.0

    for nm in driven:
        body = state.bodies.get(nm)
        window = drive_windows.get(nm)
        if body is not None and nm in drive_velocity and window is not None \
                and window[0] <= frame <= window[1] and nm not in impacted:
            body.velocity = list(drive_velocity[nm])

    _project_velocity(state, active, cg.scene, radii, cfg)
    dv = _resolve_collisions(state, active, cg, ctx, masses, inertias, dt, events,
                             params, cfg, contacting, impacted, anchored, visual)
    rolling = {c.scope[0] for c in active
               if c.kind is ConstraintKind.NON_SLIDING and c.scope}
    leaving = {c.scope[0] for c in active
               if c.kind in _LEAVES_SURFACE and c.scope} | pivoted
    surface_bounces = _surface_bounce_params(active)
    surface_frictions = _surface_friction_params(active)
    _resolve_surface_contacts(
        state, cg.scene, ctx, gravity, dt, cfg, rolling, leaving, visual,
        surface_bounces, surface_frictions,
    )
    _catch_below_scene(state, cg.scene, fly_bodies)
    dv_restore = _restore_positions(state, holonomic, cg, ctx)
    _align_pivoted(state, holonomic)
    dv_tip = _separate_causal_tip_overlaps(state, active, ctx, cfg)

    for nm, (pos, orient) in frozen_pose.items():
        body = state.bodies.get(nm)
        if body is not None:
            body.position = list(pos)
            body.orientation = orient
            body.velocity = [0.0, 0.0]
            body.angular_velocity = 0.0

    projection_dv = {**dv, **dv_restore, **dv_tip}
    _debit_confidence(state, projection_dv, cfg)

    return StepTrace(
        time=state.time,
        active=[c.id for c in kkt],
        multipliers={c.id: float(lam[i]) for i, c in enumerate(kkt)},
        projection_dv={k: float(v) for k, v in projection_dv.items()},
    )


def _assemble_jacobian(
    constraints: list[Constraint], cg: ConstraintGraph, X: WorldState,
    ctx: _Context, order: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Stack the position-Jacobian rows and residuals of the active holonomics."""
    n = len(order)
    if not constraints:
        return np.zeros((0, 3 * n)), np.zeros(0)
    rows = [cg_jacobian(c, X, ctx, order) for c in constraints]
    g = np.array([cg.residual(c, X) for c in constraints])
    return np.vstack(rows), g


def cg_jacobian(c: Constraint, X: WorldState, ctx: _Context, order: list[str]) -> np.ndarray:
    """One constraint's Jacobian row over the stacked coordinates."""
    from . import constraint_graph

    return constraint_graph.jacobian(c, X, ctx, order).reshape(-1)


def _jdot_qdot(
    constraints: list[Constraint], cg: ConstraintGraph, X: WorldState,
    ctx: _Context, order: list[str], J: np.ndarray,
) -> np.ndarray:
    """Estimate ``J̇ q̇`` by differencing the Jacobian along the current velocity.

    ``J`` depends on configuration, so ``J̇ = (dJ/dq) q̇`` is approximated by
    evaluating ``J`` at ``q + h q̇`` and differencing. This keeps the constraint
    acceleration ``J q̈ + J̇ q̇ = 0`` correct to first order without hand-deriving
    each Hessian, which matters because a wrong ``J̇ q̇`` shows up as spurious
    drift the Baumgarte term then has to fight.

    Support and stay-on-segment have configuration-*constant* Jacobians (a fixed
    surface normal and axis), so their ``J̇`` is exactly zero. When every active
    constraint is of that kind — the common resting/rolling case — the whole term
    vanishes and the expensive state copy is skipped entirely.
    """
    if not constraints:
        return np.zeros(0)
    if all(c.kind in _CONSTANT_JAC for c in constraints):
        return np.zeros(len(constraints))

    qdot = _stack_velocity(X, order)
    h = 1e-6
    nudged = X.model_copy(deep=True)
    for k, name in enumerate(order):
        base = 3 * k

        body = nudged.bodies[name]
        body.position = list(np.asarray(body.position) + h * qdot[base : base + 2])
        body.orientation = body.orientation + h * qdot[base + 2]
    J2 = np.vstack([cg_jacobian(c, nudged, ctx, order) for c in constraints])
    Jdot = (J2 - J) / h
    return Jdot @ qdot


def _activate_tips(
    state: WorldState, active: list[Constraint], frame: int,
    started: set[str], cfg: PGConfig,
) -> None:
    """Apply one small causal kick when a scheduled toppling phase begins."""
    for constraint in active:
        if constraint.kind is not ConstraintKind.PIVOT or not constraint.params.get("tip"):
            continue
        start = int(constraint.params.get("tip_start", 0))
        if frame < start or constraint.id in started:
            continue
        body = state.bodies.get(constraint.scope[0]) if constraint.scope else None
        if body is None:
            started.add(constraint.id)
            continue
        speed = max(float(cfg.tip_kick_speed), 6.0 * cfg.motion_threshold)
        body.velocity = list(
            np.asarray(body.velocity, dtype=np.float64)
            + np.array([float(constraint.params.get("tip_sign", 0.0)) * speed, 0.0])
        )
        started.add(constraint.id)


def _mechanism_members(cg: ConstraintGraph) -> tuple[set[str], set[str]]:
    """Return massless visual connectors and the loads tied by ideal cables."""
    visual: set[str] = set()
    cable_loads: set[str] = set()
    for constraint in cg.constraints:
        if constraint.kind is ConstraintKind.CABLE:
            cable_loads.update(constraint.scope)
            for key in ("connector_a", "connector_b"):
                name = constraint.params.get(key)
                if isinstance(name, str):
                    visual.add(name)
        elif constraint.kind is ConstraintKind.SPRING:
            name = constraint.params.get("connector")
            if isinstance(name, str):
                visual.add(name)
    return visual, cable_loads


def _node_windows(
    cg: ConstraintGraph, node_ids: set[str]
) -> dict[str, tuple[int, int]]:
    """Merge the compiled support windows belonging to selected motion nodes."""
    windows: dict[str, tuple[int, int]] = {}
    for constraint in cg.constraints:
        node_id = constraint.provenance.node
        if node_id not in node_ids:
            continue
        lo, hi = int(constraint.support.t0), int(constraint.support.t1)
        old = windows.get(node_id)
        windows[node_id] = (lo, hi) if old is None else (
            min(old[0], lo), max(old[1], hi)
        )
    return windows


def _object_windows(
    cg: ConstraintGraph, nodes: dict[str, str]
) -> dict[str, tuple[int, int]]:
    """Merge node windows by object for prescribed constant-speed phases."""
    out: dict[str, tuple[int, int]] = {}
    for node_id, window in _node_windows(cg, set(nodes)).items():
        name = nodes[node_id]
        old = out.get(name)
        out[name] = window if old is None else (
            min(old[0], window[0]), max(old[1], window[1])
        )
    return out


def _spring_forces(
    active: list[Constraint], state: WorldState, order: list[str], idx: dict[str, int]
) -> np.ndarray:
    """Hooke-damper force for semantic spring declarations."""
    force = np.zeros(3 * len(order))
    for constraint in active:
        if constraint.kind is not ConstraintKind.SPRING or not constraint.scope:
            continue
        name = constraint.scope[0]
        body = state.bodies.get(name)
        k_body = idx.get(name)
        if body is None or k_body is None:
            continue
        anchor = np.asarray(constraint.params.get("anchor", [0.0, 0.0]), dtype=np.float64)
        attach = np.asarray(constraint.params.get("attach", [0.0, 0.0]), dtype=np.float64)
        point = np.asarray(body.position, dtype=np.float64) + attach
        delta = point - anchor
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            continue
        direction = delta / length
        rest = float(constraint.params.get("rest_length", length))
        stiffness = float(constraint.params.get("stiffness", 0.0))
        damping = float(constraint.params.get("damping", 0.0))
        radial_speed = float(np.asarray(body.velocity, dtype=np.float64) @ direction)
        magnitude = -stiffness * (length - rest) - damping * radial_speed
        force[3 * k_body : 3 * k_body + 2] += magnitude * direction
    return force


def _align_pivoted(state: WorldState, constraints: list[Constraint]) -> None:
    """Make a pendulum/domino drawing rotate with its constrained radial arm."""
    for constraint in constraints:
        if constraint.kind is not ConstraintKind.PIVOT or not constraint.scope \
                or not constraint.params.get("align_body"):
            continue
        child = state.bodies.get(constraint.scope[0])
        if child is None:
            continue
        pivot = np.asarray(constraint.params.get("pivot", [0.0, 0.0]), dtype=np.float64)
        host_velocity = np.zeros(2)
        if constraint.reference and constraint.reference in state.bodies:
            host = state.bodies[constraint.reference]
            offset = np.asarray(constraint.params.get("pivot_offset", [0.0, 0.0]))
            pivot = np.asarray(host.position, dtype=np.float64) + offset
            host_velocity = np.asarray(host.velocity, dtype=np.float64)
        radial = np.asarray(child.position, dtype=np.float64) - pivot
        radius_sq = float(radial @ radial)
        if radius_sq < 1e-12:
            continue
        angle = float(np.arctan2(radial[1], radial[0]))
        child.orientation = float(
            constraint.params.get("initial_orientation", 0.0)
            + angle - constraint.params.get("initial_angle", angle)
        )
        relative_velocity = np.asarray(child.velocity, dtype=np.float64) - host_velocity
        child.angular_velocity = float(
            (radial[0] * relative_velocity[1] - radial[1] * relative_velocity[0])
            / radius_sq
        )


def _gravity_mask(
    gravity_windows: dict[str, list[tuple[int, int]]],
    order: list[str], idx: dict[str, int], frame: int,
) -> np.ndarray:
    """Boolean mask of bodies whose compiled gravity phase is active."""
    mask = np.zeros(len(order), dtype=bool)
    for name, windows in gravity_windows.items():
        if not any(lo <= frame <= hi for lo, hi in windows):
            continue
        k = idx.get(name)
        if k is not None:
            mask[k] = True
    return mask


def _control_forces(
    active: list[Constraint], params: dict, order: list[str],
    idx: dict[str, int], frame: int, cfg: PGConfig,
) -> np.ndarray:
    """Actuation of self-propelled bodies, from their Bernstein profile parameters."""
    f = np.zeros(3 * len(order))
    for name, profile in params["profiles"].items():
        k = idx.get(name)
        if k is None:
            continue
        fx = float(np.mean(profile[0::2])) if profile.size else 0.0
        fy = float(np.mean(profile[1::2])) if profile.size else 0.0
        f[3 * k] += fx
        f[3 * k + 1] += fy
    return f


def _project_velocity(
    state: WorldState, active: list[Constraint], scene, radii: dict[str, float],
    cfg: PGConfig,
) -> None:
    """Enforce rolling without slipping by a mass-metric velocity projection.

    The constraint ``C q̇ = 0`` with ``C = (t_x, t_y, -r)`` is imposed by
    projecting the body's generalised velocity onto its null space *in the mass
    metric* ``diag(m, m, I)``:

        q̇ ← q̇ − M⁻¹ Cᵀ (C M⁻¹ Cᵀ)⁻¹ C q̇.

    The metric is what makes this physically correct. A naive Euclidean
    projection would split a tangential acceleration between translation and spin
    by the wrong ratio and retain only ``1/(1+r²)`` of it; the mass-metric
    projection retains ``1/(1 + I/mr²)`` — exactly ``2/3`` for a uniform disc,
    the textbook ``a = g sinα /(1 + I/mr²)``. Getting this wrong is what left the
    ball crawling down its ramp instead of reaching the box.
    """
    surfaces = {s.id: s for s in scene.surfaces}
    for c in active:
        if c.kind not in _VELOCITY or not c.scope:
            continue
        surf = surfaces.get(c.reference)
        if surf is None:
            continue
        name = c.scope[0]
        body = state.bodies[name]
        obj = scene.objects.get(name)
        m = obj.body.mass if obj else 1.0
        inertia = max(obj.body.inertia if obj else 1.0, 1e-9)
        r = radii.get(name, 1.0)

        tangent = np.asarray(surf.downhill, dtype=np.float64)
        row = np.array([tangent[0], tangent[1], -r])
        inv_m = np.array([1.0 / m, 1.0 / m, 1.0 / inertia])
        gen = np.array([body.velocity[0], body.velocity[1], body.angular_velocity])

        denom = float(row @ (inv_m * row))
        if denom < 1e-12:
            continue
        gen = gen - (inv_m * row) * (float(row @ gen) / denom)
        body.velocity = [float(gen[0]), float(gen[1])]
        body.angular_velocity = float(gen[2])


def _contact_point(query, a: BodyState, b: BodyState, a_name: str, b_name: str,
                   ctx: _Context, cfg: PGConfig) -> np.ndarray:
    """The impulse contact point, snapped to the smaller body when the witness is wild.

    For a deep overlap the SAT witness can land far from the smaller body — a ball
    or box dropped onto a long plank reported a contact ~1.6 units to the side —
    and that lever arm dumps the impulse into spin instead of stopping the body.
    When the reported witness is implausibly far from the smaller body's centroid
    (beyond its bounding radius) it is replaced by that body's surface point along
    the normal, so the lever arm is along the normal and the impulse acts
    linearly. A plausible witness is kept unchanged.
    """
    n = np.asarray(query.normal, dtype=np.float64)
    point = np.asarray(query.point, dtype=np.float64)
    ra, rb = ctx.radius(a_name), ctx.radius(b_name)
    pa = np.asarray(a.position, dtype=np.float64)
    pb = np.asarray(b.position, dtype=np.float64)
    if ra <= rb:
        if float(np.linalg.norm(point - pa)) > 1.5 * ra:
            return pa + ra * n
    else:
        if float(np.linalg.norm(point - pb)) > 1.5 * rb:
            return pb - rb * n
    return point


def _resolve_collisions(
    state: WorldState, active: list[Constraint], cg: ConstraintGraph, ctx: _Context,
    masses: np.ndarray, inertias: np.ndarray, dt: float,
    events: list[PhysicsEvent], params: dict, cfg: PGConfig,
    contacting: set[frozenset[str]], impacted: set[str], anchored: set[str],
    visual: set[str],
) -> dict[str, float]:
    """Resolve impulsive contacts whose non-penetration guard is being crossed.

    A collision fires when two bodies are within the contact threshold and
    approaching. The impulse uses the pair's own ``(e, mu)`` — from the control
    parameters when the optimizer is moving them, otherwise the compiled prior —
    and the located contact normal and point, so spin emerges from an off-centre
    hit. Any residual overlap is split so the next substep starts feasible, and
    the event time is recorded at the substep it fired in.
    """
    dv: dict[str, float] = {}
    order_names = sorted(state.bodies)
    mass_of = dict(zip(order_names, masses))
    inertia_of = dict(zip(order_names, inertias))

    for c in active:
        if c.kind not in _COLLISION or len(c.scope) != 2:
            continue
        a_name, b_name = c.scope
        a, b = state.bodies.get(a_name), state.bodies.get(b_name)
        if a_name in visual or b_name in visual:
            continue
        if a is None or b is None:
            continue
        pa, pb = ctx.parts_world(a), ctx.parts_world(b)
        if not pa or not pb:
            continue
        query = geom.body_distance(pa, pb, cutoff=4.0 * cfg.contact_eps)
        pair = frozenset({a_name, b_name})
        approaching = _closing(a, b, query.normal) < 0.0
        if query.distance < 0.0 and not approaching:
            centre_axis = np.asarray(b.position) - np.asarray(a.position)
            centre_norm = float(np.linalg.norm(centre_axis))
            if centre_norm > 1e-9:
                approaching = _closing(a, b, centre_axis / centre_norm) < 0.0
        contact_epsilon = float(c.params.get("contact_epsilon", cfg.contact_eps))
        touching = query.distance <= contact_epsilon
        if not touching:
            contacting.discard(pair)
            continue
        if not approaching:
            continue

        e, mu = params["contacts"].get(c.provenance.node, (_default_e(c), _default_mu(c)))
        a_anchored, b_anchored = a_name in anchored, b_name in anchored
        m_a = _ANCHOR_MASS if a_anchored else mass_of.get(a_name, 1.0)
        m_b = _ANCHOR_MASS if b_anchored else mass_of.get(b_name, 1.0)
        i_a = _ANCHOR_MASS if a_anchored else inertia_of.get(a_name, 1.0)
        i_b = _ANCHOR_MASS if b_anchored else inertia_of.get(b_name, 1.0)
        point = _contact_point(query, a, b, a_name, b_name, ctx, cfg)
        dva, dwa, dvb, dwb = pd.resolve_impulse(
            a, b, query.normal, point, m_a, m_b, i_a, i_b,
            restitution=e, friction=mu,
        )
        if not a_anchored:
            a.velocity = list(np.asarray(a.velocity) + dva)
            a.angular_velocity += dwa
        if not b_anchored:
            b.velocity = list(np.asarray(b.velocity) + dvb)
            b.angular_velocity += dwb
        impacted.update((a_name, b_name))
        if query.distance < 0.0:
            shift = (-query.distance) * query.normal
            if a_anchored and not b_anchored:
                b.position = list(np.asarray(b.position) + shift)
            elif b_anchored and not a_anchored:
                a.position = list(np.asarray(a.position) - shift)
            else:
                a.position = list(np.asarray(a.position) - 0.5 * shift)
                b.position = list(np.asarray(b.position) + 0.5 * shift)
        if pair not in contacting:
            events.append(
                PhysicsEvent(
                    id=f"collision:{a_name}|{b_name}@{state.time:.3f}",
                    kind=InteractionEdgeType.COLLISION, objects=[a_name, b_name],
                    time=float(state.time - 0.5 / cfg.substeps),
                    normal=[float(query.normal[0]), float(query.normal[1])],
                    restitution=e, friction=mu,
                )
            )
        contacting.add(pair)
    return dv


def _surface_bounce_params(
    active: list[Constraint],
) -> dict[str, tuple[float, float]]:
    """Restitution and settling speed for bodies in a repeated-bounce phase."""
    out: dict[str, tuple[float, float]] = {}
    for constraint in active:
        if not constraint.scope or "surface_restitution" not in constraint.params:
            continue
        out[constraint.scope[0]] = (
            float(constraint.params["surface_restitution"]),
            float(constraint.params.get("settle_speed", 0.0)),
        )
    return out


def _surface_friction_params(active: list[Constraint]) -> dict[str, float]:
    """Compiled kinetic friction for each active sliding body."""
    return {
        constraint.scope[0]: float(constraint.params["friction"])
        for constraint in active
        if constraint.kind is ConstraintKind.FRICTION_CONE
        and constraint.scope
        and "friction" in constraint.params
    }


def _separate_causal_tip_overlaps(
    state: WorldState, active: list[Constraint], ctx: _Context, cfg: PGConfig
) -> dict[str, float]:
    """Remove residual overlap between directly chained tipping bodies.

    Collision impulses require an approaching velocity. Dominoes, however, can
    remain interpenetrating after their pivot projection even once their relative
    velocity points apart. A short positional projection pass makes the rendered
    chain non-penetrating without creating new impulses or affecting unrelated
    scenes.
    """
    constraints = [
        constraint
        for constraint in active
        if constraint.kind is ConstraintKind.NO_PENETRATE
        and float(constraint.params.get("causal_tip_contact", 0.0)) > 0.5
        and len(constraint.scope) == 2
    ]
    moved: dict[str, float] = {}
    for _ in range(min(max(cfg.projection_iters, 1), 8)):
        changed = False
        for constraint in constraints:
            a_name, b_name = constraint.scope
            a, b = state.bodies.get(a_name), state.bodies.get(b_name)
            if a is None or b is None:
                continue
            pa, pb = ctx.parts_world(a), ctx.parts_world(b)
            if not pa or not pb:
                continue
            query = geom.body_distance(pa, pb)
            if query.distance >= -1e-6:
                continue
            shift = 0.5 * (-query.distance + 1e-6) * query.normal
            a.position = list(np.asarray(a.position, dtype=np.float64) - shift)
            b.position = list(np.asarray(b.position, dtype=np.float64) + shift)
            magnitude = float(np.linalg.norm(shift))
            moved[a_name] = moved.get(a_name, 0.0) + magnitude
            moved[b_name] = moved.get(b_name, 0.0) + magnitude
            changed = True
        if not changed:
            break
    return moved


def _resolve_surface_contacts(
    state: WorldState, scene, ctx: _Context, gravity: float, dt: float, cfg: PGConfig,
    rolling: set[str], leaving: set[str], massless: set[str],
    surface_bounces: dict[str, tuple[float, float]],
    surface_frictions: dict[str, float],
) -> None:
    """Resolve nearby upward-facing surfaces as unilateral physical contacts.

    A bounded capture band prevents a remote ceiling/floor line from teleporting
    a body. Airborne bodies may lift off, but are still caught when descending.
    """
    capture = max(4.0 * cfg.contact_eps, 1.25 * cfg.max_speed * dt)
    for name, body in state.bodies.items():
        if name in massless:
            continue
        parts = ctx.parts_world(body)
        if not parts:
            continue
        poly = np.vstack(parts)
        candidates: list[tuple[float, float, object, np.ndarray]] = []
        for surf in scene.surfaces:
            normal = np.asarray(surf.normal, dtype=np.float64)
            if normal[1] < _MIN_SUPPORT_NORMAL_Y:
                continue
            if not _over_segment(body, surf, margin=ctx.radius(name)):
                continue
            gap = geom.plane_gap(poly, np.asarray(surf.p0, dtype=np.float64), normal)
            if gap > cfg.contact_eps or gap < -capture:
                continue
            candidates.append((abs(float(gap)), float(gap), surf, normal))
        if not candidates:
            continue

        _, gap, _, normal = min(
            candidates,
            key=lambda item: (item[1] >= 0.0, item[0]),
        )
        v = np.asarray(body.velocity, dtype=np.float64)
        v_normal = float(v @ normal)
        sustained = name not in leaving
        bounce = surface_bounces.get(name)
        if bounce is not None and v_normal >= 0.0 and gap >= 0.0:
            continue
        if bounce is not None and v_normal < 0.0:
            restitution, settle_speed = bounce
            if abs(v_normal) > settle_speed:
                v = v - (1.0 + restitution) * v_normal * normal
            else:
                v = v - v_normal * normal
        elif not sustained and v_normal >= 0.0 and gap >= 0.0:
            continue
        elif sustained:
            v = v - float(v @ normal) * normal
        elif v_normal < 0.0:
            v = v - v_normal * normal
        if gap < 0.0:
            body.position = list(
                np.asarray(body.position, dtype=np.float64) - gap * normal
            )

        if name not in rolling:
            tangent = np.array([normal[1], -normal[0]])
            v_t = float(v @ tangent)
            friction = surface_frictions.get(name, cfg.friction)
            decel = friction * max(gravity, 0.0) * dt
            v_t_new = float(np.sign(v_t) * max(0.0, abs(v_t) - decel))
            v = v + (v_t_new - v_t) * tangent
        body.velocity = [float(v[0]), float(v[1])]


def _catch_below_scene(state: WorldState, scene, fly_bodies: set[str]) -> None:
    """Implicit ground: stop a body that has fallen well below every surface.

    A safety net for objects the drawn scene never gave a support under — a figure
    resting on a movable plank the point-mass model cannot hold up. Rather than let
    such a body accelerate off-screen, it is caught at the scene's lowest surface
    level. It triggers only far below any real geometry, so it never disturbs a body
    resting or bouncing on an actual surface. Flyers, held aloft by their own lift,
    are exempt.
    """
    x0, y0, x1, y1 = scene.camera.canvas_world
    min_span = 0.45 * (x1 - x0)
    max_height = y0 + 0.40 * (y1 - y0)
    support_surfaces = [
        surface for surface in scene.surfaces
        if float(surface.normal[1]) >= _MIN_SUPPORT_NORMAL_Y
        and float(surface.length) >= min_span
        and 0.5 * (
            float(surface.p0[1]) + float(surface.p1[1])
        ) <= max_height
    ]
    if not support_surfaces:
        return
    floor = min(min(float(s.p0[1]), float(s.p1[1])) for s in support_surfaces)
    for name, body in state.bodies.items():
        if name in fly_bodies:
            continue
        if body.position[1] < floor - 2.0:
            body.position = [float(body.position[0]), floor]
            if body.velocity[1] < 0.0:
                body.velocity = [float(body.velocity[0]), 0.0]


def _over_segment(body: BodyState, surf, margin: float = 0.5) -> bool:
    """Whether a body's centroid projects onto a surface's span (with overhang)."""
    p0 = np.asarray(surf.p0, dtype=np.float64)
    p1 = np.asarray(surf.p1, dtype=np.float64)
    axis = p1 - p0
    span = float(np.linalg.norm(axis))
    if span < 1e-9:
        return False
    t = float((np.asarray(body.position, dtype=np.float64) - p0) @ (axis / span))
    return -margin <= t <= span + margin


def _restore_positions(
    state: WorldState, holonomic: list[Constraint], cg: ConstraintGraph, ctx: _Context
) -> dict[str, float]:
    """Snap positions back onto hard projectable constraints they have drifted off.

    Feasibility restoration: for a hard, projectable, position constraint whose
    residual exceeds its tolerance, apply the closed-form projection and record
    the velocity-scale change it implied. Projections are never free — the change
    is charged against confidence, so a trajectory that only looks right because
    it was repeatedly snapped into place reports that it was.
    """
    dv: dict[str, float] = {}
    for c in holonomic:
        if not c.projectable:
            continue
        g = cg.residual(c, state)
        if abs(g) <= c.tolerance:
            continue
        from . import constraint_graph

        projected = constraint_graph.project(c, state, ctx)
        if projected is None:
            continue
        for name in c.scope:
            before = np.asarray(state.bodies[name].position)
            after = np.asarray(projected.bodies[name].position)
            dv[name] = dv.get(name, 0.0) + float(np.linalg.norm(after - before))
            state.bodies[name].position = list(after)
    return dv


def _binding(c: Constraint, cg: ConstraintGraph, X: WorldState) -> bool:
    """Whether a constraint should enter the KKT: equalities always; geq near the wall."""
    if c.relation is Relation.EQ:
        return True
    return cg.residual(c, X) <= c.tolerance


def _closing(a: BodyState, b: BodyState, normal: np.ndarray) -> float:
    """Relative normal velocity of the pair; negative means approaching."""
    rel = np.asarray(b.velocity) - np.asarray(a.velocity)
    return float(rel @ np.asarray(normal, dtype=np.float64))


def _default_e(c: Constraint) -> float:
    return float(c.params.get("restitution", 0.2))


def _default_mu(c: Constraint) -> float:
    return float(c.params.get("friction", 0.35))


def _stack_position(X: WorldState, order: list[str]) -> np.ndarray:
    q = np.zeros(3 * len(order))
    for k, name in enumerate(order):
        body = X.bodies[name]
        q[3 * k : 3 * k + 2] = body.position
        q[3 * k + 2] = body.orientation
    return q


def _stack_velocity(X: WorldState, order: list[str]) -> np.ndarray:
    qdot = np.zeros(3 * len(order))
    for k, name in enumerate(order):
        body = X.bodies[name]
        qdot[3 * k : 3 * k + 2] = body.velocity
        qdot[3 * k + 2] = body.angular_velocity
    return qdot


def _unstack(
    X: WorldState, order: list[str], q: np.ndarray, qdot: np.ndarray,
    qddot: np.ndarray | None = None,
) -> None:
    for k, name in enumerate(order):
        body = X.bodies[name]
        body.position = [float(q[3 * k]), float(q[3 * k + 1])]
        body.orientation = float(q[3 * k + 2])
        body.velocity = [float(qdot[3 * k]), float(qdot[3 * k + 1])]
        body.angular_velocity = float(qdot[3 * k + 2])
        if qddot is not None:
            body.acceleration = [float(qddot[3 * k]), float(qddot[3 * k + 1])]
            body.angular_acceleration = float(qddot[3 * k + 2])


def _debit_confidence(state: WorldState, dv: dict[str, float], cfg: PGConfig) -> None:
    """Reduce a body's confidence in proportion to the projection velocity it absorbed."""
    scale = max(cfg.max_speed, 1e-6)
    for name, mag in dv.items():
        body = state.bodies.get(name)
        if body is not None and mag > 0.0:
            body.confidence = float(body.confidence * np.exp(-mag / scale))


def _snapshot(state: WorldState, cg: ConstraintGraph, ctx: _Context, frame: int) -> WorldState:
    """Copy the state and label each body's contact mode from its active set.

    The active set is computed once for the frame and shared across bodies,
    rather than re-evaluated per body — the residuals it needs are the expensive
    part of a rollout.
    """
    snap = state.model_copy(deep=True)
    active = cg.active_set(snap, frame)
    for name, body in snap.bodies.items():
        body.mode = _mode_of(name, active)
    return snap


def _mode_of(name: str, active: list[Constraint]) -> ContactMode:
    """Derive an object's contact mode from which constraint kinds bind on it.

    The mode is never authored: it is the label of the active constraint subset,
    so it follows the physics rather than dictating it.
    """
    kinds = {c.kind for c in active if name in c.scope}
    if ConstraintKind.ATTACH in kinds:
        return ContactMode.ATTACHED
    if ConstraintKind.PIVOT in kinds:
        return ContactMode.PIVOTED
    if ConstraintKind.ORBIT in kinds:
        return ContactMode.ORBITING
    if ConstraintKind.CONTINUOUS_SUPPORT in kinds:
        return ContactMode.SUPPORTED
    return ContactMode.FREE


def _unpack(theta: np.ndarray | None, cg: ConstraintGraph) -> dict:
    """Split a control-parameter vector into gravity, impulses, profiles, contacts."""
    schema = cg.parameters
    out: dict = {"gravity": cg.gravity, "impulses": {}, "profiles": {}, "contacts": {}}
    if not schema.specs:
        return out

    values = schema.prior_vector() if theta is None else np.asarray(theta, dtype=np.float64)
    blocks = schema.unpack(values)
    for spec in schema.specs:
        block = blocks[spec.name]
        if spec.group == "scene":
            out["gravity"] = float(np.exp(block[0]))
        elif spec.group == "impulse" and spec.node:
            out["impulses"][spec.node] = np.asarray(block, dtype=np.float64)
        elif spec.group == "profile" and spec.node:
            out["profiles"][_obj_of(spec.node)] = np.asarray(block, dtype=np.float64)
        elif spec.group == "contact" and spec.node:
            out["contacts"][spec.node] = (float(block[0]), float(block[1]))
    return out


def _apply_release_damping(
    state: WorldState,
    schedule: dict[int, list[tuple[str, float]]],
    at_frame: int,
) -> None:
    """Reduce carried momentum once when a semantic release phase begins."""
    for name, scale in schedule.get(at_frame, []):
        body = state.bodies.get(name)
        if body is None:
            continue
        body.velocity = list(np.asarray(body.velocity, dtype=np.float64) * scale)
        body.angular_velocity *= scale


def _apply_impulses(
    state: WorldState, params: dict, frames: dict[str, int], at_frame: int
) -> None:
    """Apply any launch impulses scheduled at ``at_frame`` to their bodies.

    An impulse is applied once, at the start of the primitive that owns it; the
    node id encodes the object, so no name lookup is needed.
    """
    for node_id, impulse in params["impulses"].items():
        if at_frame != frames.get(node_id, 0):
            continue
        name = _obj_of(node_id)
        body = state.bodies.get(name)
        if body is not None:
            body.velocity = list(np.asarray(body.velocity) + impulse)


def _obj_of(node_id: str) -> str:
    """Object name from a ``<object>#<index>`` node id."""
    return node_id.split("#", 1)[0]
