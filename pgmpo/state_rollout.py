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

# Constraint kinds that enter the KKT solve as holonomic (position) rows.
_HOLONOMIC = frozenset(
    {
        ConstraintKind.CONTINUOUS_SUPPORT,
        ConstraintKind.PIVOT,
        ConstraintKind.ORBIT,
        ConstraintKind.ATTACH,
        ConstraintKind.STAY_ON_SEGMENT,
    }
)
# Velocity-level (nonholonomic) constraints, enforced by projection each substep.
_VELOCITY = frozenset({ConstraintKind.NON_SLIDING})
# Holonomic constraints whose Jacobian does not depend on configuration, so
# their contribution to J-dot q-dot is exactly zero.
_CONSTANT_JAC = frozenset(
    {ConstraintKind.CONTINUOUS_SUPPORT, ConstraintKind.STAY_ON_SEGMENT}
)
# Kinds that generate impulsive events when their guard is crossed.
_COLLISION = frozenset({ConstraintKind.NO_PENETRATE})
# A surface only catches a body resting *on* it — i.e. one that gravity presses
# into it — when its normal faces substantially upward. This is ``cos(80°)``: any
# surface flatter than an 80° incline is a floor or ramp; anything steeper is a
# wall, which must not "catch" a body flying past it. The bug this guards against
# is a near-vertical wall (normal ≈ (-1, 0.04), a positive but tiny ``n_y``) being
# mistaken for a ramp and yanking a passing projectile back onto its plane.
_MIN_SUPPORT_NORMAL_Y = float(np.cos(np.radians(80.0)))
# Effective mass/inertia of an anchored (pivoted) body in a collision: large
# enough that a struck seesaw or pendulum does not move, so the striker rebounds.
_ANCHOR_MASS = 1.0e6
# Constraint kinds whose body is legitimately leaving a surface, so ground
# contact must stay unilateral (it may lift off) rather than bilateral.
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
    except (np.linalg.LinAlgError, ValueError, KeyError) as exc:  # pragma: no cover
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


# ==========================================================================
# the integrator
# ==========================================================================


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

    # Gravity is a persistent force on every passive body — any body a rule ever
    # loads — not something that switches off between a plan's windows. Gating it
    # on the active window let a struck box float after an out-of-window impact.
    gravity_bodies = {
        c.scope[0]
        for c in cg.constraints
        if c.kind is ConstraintKind.GRAVITY_LOAD and c.scope
    }
    # Self-propelled flyers hold their altitude: an aeroplane in level flight is
    # actuated to counter its own weight *and* any load it carries. The physics is
    # gravity-exempt for a fly body, but the ATTACH reaction from a heavy carried
    # body (a bomb) would still drag it down through the KKT coupling; pinning the
    # flyer's altitude models the lift that keeps it level. INSIDE_CANVAS is emitted
    # only by the fly rule, so it marks exactly the self-propelled bodies.
    fly_windows: dict[str, tuple[int, int]] = {}
    for c in cg.constraints:
        if c.kind is ConstraintKind.INSIDE_CANVAS and c.scope:
            nm = c.scope[0]
            lo, hi = int(c.support.t0), int(c.support.t1)
            if nm in fly_windows:
                lo = min(lo, fly_windows[nm][0])
                hi = max(hi, fly_windows[nm][1])
            fly_windows[nm] = (lo, hi)
    fly_bodies = set(fly_windows)
    fly_altitude = {nm: float(x0.bodies[nm].position[1]) for nm in fly_bodies
                    if nm in x0.bodies}
    # A body on a pivot (a seesaw on its fulcrum, a bob on its string) is anchored:
    # a lighter body striking it should bounce off, not fling the anchored body
    # away. Treating it as effectively immovable in the impulse keeps the pivot
    # stable instead of letting a collision drive it to divergence.
    pivoted = {
        c.scope[0]
        for c in cg.constraints
        if c.kind is ConstraintKind.PIVOT and c.scope
    }
    # Static scenery — a body held AT_REST across the whole clip *and* elongated
    # like a wall or a standing figure — is immovable in a collision: a ball thrown
    # at a wall rebounds instead of shoving it aside. The elongation gate is what
    # keeps a compact resting *ball* dynamic, so a striker still knocks it (physic5),
    # while a wall stays put (physic4). Detected by constraint kind, span, and
    # measured shape, never by primitive or name. A pivoted body is likewise
    # anchored. These are the bodies a striker bounces off, distinct from `pivoted`
    # (which also governs the KKT and the floor safety net).
    last = cfg.num_frames - 1
    static_bodies = {
        c.scope[0]
        for c in cg.constraints
        if c.kind is ConstraintKind.AT_REST and c.scope
        and c.support.t0 <= 0 and c.support.t1 >= last
        and c.scope[0] in scene.objects
        and scene.objects[c.scope[0]].elongation > cfg.round_elongation_max
    }
    anchored = pivoted | static_bodies
    # Elongated bodies do not tumble: a car or a skateboard keeps its drawn
    # orientation and translates, so the support projection cannot cartwheel it.
    # Round bodies keep their rotational dynamics (a ball rolls).
    no_tumble = {
        nm for nm in order
        if scene.objects[nm].elongation > cfg.round_elongation_max
    }
    orient0 = {nm: float(x0.bodies[nm].orientation) for nm in no_tumble if nm in x0.bodies}
    # A lever held by an anchor-only pivot (a seesaw on its fulcrum) is a frozen
    # static obstacle: the point-mass model cannot tip it, and its pivot fights its
    # own support projection and drifts it. Pinning its whole pose keeps the plank
    # in place so falling objects land on it instead of dropping through where it
    # used to be. It stays immovable in collisions via `anchored`.
    frozen = {
        c.scope[0]
        for c in cg.constraints
        if c.kind is ConstraintKind.PIVOT and c.params.get("anchor_only") and c.scope
    }
    frozen_pose = {
        nm: (list(x0.bodies[nm].position), float(x0.bodies[nm].orientation))
        for nm in frozen if nm in x0.bodies
    }
    # A self-propelled vehicle holds its cruising velocity: a car driving on flat
    # ground has an engine that neither friction nor a slight adverse incline
    # overcomes, so its constant-velocity intent is maintained rather than left to
    # gravity. Read from the plan's kinematic profile (a velocity intent, not an
    # object category); flyers, which hold altitude instead, are excluded.
    driven = {
        n.object for n in graph.nodes
        if n.velocity_profile is VelocityProfile.CONSTANT
        and Predicate.MOVING in n.postcondition
        and n.object not in fly_bodies
    }
    drive_velocity = {nm: list(x0.bodies[nm].velocity) for nm in driven if nm in x0.bodies}

    state = x0.model_copy(deep=True)
    state.gravity = gravity
    _apply_impulses(state, params, at_frame=0)

    frames: list[WorldState] = [_snapshot(state, cg, ctx, 0)]
    events: list[PhysicsEvent] = []
    traces: list[StepTrace] = []
    # pairs in contact on the previous substep, so a sustained contact records
    # one event on its rising edge rather than one per substep
    contacting: set[frozenset[str]] = set()

    dt = 1.0 / cfg.substeps
    for frame in range(1, cfg.num_frames):
        _apply_impulses(state, params, at_frame=frame)
        for _ in range(cfg.substeps):
            trace = _substep(state, cg, ctx, masses, inertias, radii, M, order, idx,
                             gravity, dt, cfg, events, params, contacting, gravity_bodies,
                             fly_bodies, fly_altitude, fly_windows, pivoted, anchored,
                             no_tumble, orient0, frozen_pose, driven, drive_velocity)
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
    gravity_bodies: set[str],
    fly_bodies: set[str],
    fly_altitude: dict[str, float],
    fly_windows: dict[str, tuple[int, int]],
    pivoted: set[str],
    anchored: set[str],
    no_tumble: set[str],
    orient0: dict[str, float],
    frozen_pose: dict[str, tuple[list[float], float]],
    driven: set[str],
    drive_velocity: dict[str, list[float]],
) -> StepTrace:
    """Advance one substep: assemble, solve, integrate, project, resolve events."""
    frame = int(round(state.time))
    active = cg.active_set(state, frame)

    holonomic = [c for c in active if c.kind in _HOLONOMIC and c.hardness is Hardness.HARD
                 and _binding(c, cg, state)]
    # An ``anchor_only`` pivot (an inert lever on its fulcrum) is held by projection
    # and collision anchoring, but kept out of the KKT: its near-zero radius on a
    # large body is stiff enough to diverge the explicit solve.
    kkt = [c for c in holonomic
           if not (c.kind is ConstraintKind.PIVOT and c.params.get("anchor_only"))]
    J, g = _assemble_jacobian(kkt, cg, state, ctx, order)
    jdot_qdot = _jdot_qdot(kkt, cg, state, ctx, order, J)

    loaded = _gravity_mask(gravity_bodies, order, idx)
    f = pd.gravity_forces(masses, gravity, loaded)
    f += _control_forces(active, params, order, idx, frame, cfg)

    qdot = _stack_velocity(state, order)
    b = pd.baumgarte_rhs(jdot_qdot, J, qdot, g, cfg.baumgarte)
    qddot, lam = pd.kkt_accel(M, f, J, b)

    q = _stack_position(state, order)
    q_next, qdot_next = pd.integrate_semi_implicit(q, qdot, qddot, dt)
    _unstack(state, order, q_next, qdot_next)

    # Level flight: pin a self-propelled flyer's altitude so a carried load's
    # weight cannot drag it down through the ATTACH coupling. Applied before the
    # projections so the ATTACH restore then re-hangs the load beneath it. Only
    # within the fly window — once the body's flight ends (a thrown ball after its
    # flight, before it falls) it must be free to descend.
    for nm in fly_bodies:
        body = state.bodies.get(nm)
        window = fly_windows.get(nm)
        if body is not None and nm in fly_altitude and window is not None \
                and window[0] <= frame <= window[1]:
            body.position = [float(body.position[0]), fly_altitude[nm]]
            body.velocity = [float(body.velocity[0]), 0.0]

    # No-tumble: an elongated body keeps its drawn orientation so it slides level.
    for nm in no_tumble:
        body = state.bodies.get(nm)
        if body is not None:
            body.orientation = orient0.get(nm, 0.0)
            body.angular_velocity = 0.0

    # Self-propelled cruise: a driven vehicle holds its constant velocity so an
    # adverse incline or friction cannot stall or reverse it.
    for nm in driven:
        body = state.bodies.get(nm)
        if body is not None and nm in drive_velocity:
            body.velocity = list(drive_velocity[nm])

    _project_velocity(state, active, cg.scene, radii, cfg)
    dv = _resolve_collisions(state, active, cg, ctx, masses, inertias, dt, events,
                             params, cfg, contacting, anchored)
    rolling = {c.scope[0] for c in active
               if c.kind is ConstraintKind.NON_SLIDING and c.scope}
    # A pivoted body is held by its pivot, not by the ground: exempt it from the
    # floor safety net, which would otherwise "lift" a large plank out of the
    # slanted fulcrum sides it overlaps and fling it across the scene.
    leaving = {c.scope[0] for c in active
               if c.kind in _LEAVES_SURFACE and c.scope} | pivoted
    _resolve_surface_contacts(state, cg.scene, ctx, gravity, dt, cfg, rolling, leaving)
    _catch_below_scene(state, cg.scene, fly_bodies)
    dv_restore = _restore_positions(state, holonomic, cg, ctx)

    # Freeze an anchor-only lever: override every handler so its pose never moves.
    for nm, (pos, orient) in frozen_pose.items():
        body = state.bodies.get(nm)
        if body is not None:
            body.position = list(pos)
            body.orientation = orient
            body.velocity = [0.0, 0.0]
            body.angular_velocity = 0.0

    _debit_confidence(state, {**dv, **dv_restore}, cfg)

    return StepTrace(
        time=state.time,
        active=[c.id for c in kkt],
        multipliers={c.id: float(lam[i]) for i, c in enumerate(kkt)},
        projection_dv={k: float(v) for k, v in {**dv, **dv_restore}.items()},
    )


# ==========================================================================
# assembly
# ==========================================================================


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


def _gravity_mask(gravity_bodies: set[str], order: list[str], idx: dict[str, int]) -> np.ndarray:
    """Boolean mask of the passive bodies gravity acts on, every substep.

    Uses the whole-timeline set of gravity-loaded bodies rather than the active
    window, so gravity never switches off between a plan's phases — a body
    displaced by an out-of-window impact still falls back to its surface.
    """
    mask = np.zeros(len(order), dtype=bool)
    for name in gravity_bodies:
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
        # a constant force from the mean of the profile coefficients; the full
        # Bernstein evaluation is a refinement the optimizer can exploit later
        fx = float(np.mean(profile[0::2])) if profile.size else 0.0
        fy = float(np.mean(profile[1::2])) if profile.size else 0.0
        f[3 * k] += fx
        f[3 * k + 1] += fy
    return f


# ==========================================================================
# projections and impulses
# ==========================================================================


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
    n = np.asarray(query.normal, dtype=np.float64)  # points from a to b
    point = np.asarray(query.point, dtype=np.float64)
    ra, rb = ctx.radius(a_name), ctx.radius(b_name)
    pa = np.asarray(a.position, dtype=np.float64)
    pb = np.asarray(b.position, dtype=np.float64)
    if ra <= rb:  # a is the smaller body
        if float(np.linalg.norm(point - pa)) > 1.5 * ra:
            return pa + ra * n
    else:  # b is the smaller body
        if float(np.linalg.norm(point - pb)) > 1.5 * rb:
            return pb - rb * n
    return point


def _resolve_collisions(
    state: WorldState, active: list[Constraint], cg: ConstraintGraph, ctx: _Context,
    masses: np.ndarray, inertias: np.ndarray, dt: float,
    events: list[PhysicsEvent], params: dict, cfg: PGConfig,
    contacting: set[frozenset[str]], anchored: set[str],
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
        if a is None or b is None:
            continue
        pa, pb = ctx.parts_world(a), ctx.parts_world(b)
        if not pa or not pb:
            continue
        # only the near field matters for a collision; skip the exact query when
        # the bodies are clearly apart
        query = geom.body_distance(pa, pb, cutoff=4.0 * cfg.contact_eps)
        pair = frozenset({a_name, b_name})
        approaching = _closing(a, b, query.normal) < 0.0
        touching = query.distance <= cfg.contact_eps
        if not touching:
            contacting.discard(pair)
            continue
        if not approaching:
            continue

        e, mu = params["contacts"].get(c.provenance.node, (_default_e(c), _default_mu(c)))
        # An anchored (pivoted) body resists the impulse as if immovable, so a
        # lighter striker rebounds instead of driving the anchor to divergence.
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
        if query.distance < 0.0:
            # push the free body out; an anchored body does not yield
            shift = (-query.distance) * query.normal
            if a_anchored and not b_anchored:
                b.position = list(np.asarray(b.position) + shift)
            elif b_anchored and not a_anchored:
                a.position = list(np.asarray(a.position) - shift)
            else:
                a.position = list(np.asarray(a.position) - 0.5 * shift)
                b.position = list(np.asarray(b.position) + 0.5 * shift)
        # one event per contact episode: record only on the rising edge
        if pair not in contacting:
            events.append(
                PhysicsEvent(
                    id=f"collision:{a_name}|{b_name}@{state.time:.3f}",
                    kind=InteractionEdgeType.COLLISION, objects=[a_name, b_name],
                    time=float(state.time - 0.5 * dt),
                    normal=[float(query.normal[0]), float(query.normal[1])],
                    restitution=e, friction=mu,
                )
            )
        contacting.add(pair)
    return dv


def _resolve_surface_contacts(
    state: WorldState, scene, ctx: _Context, gravity: float, dt: float, cfg: PGConfig,
    rolling: set[str], leaving: set[str],
) -> None:
    """Keep bodies on the surfaces they rest on; slide with friction, roll without.

    A safety net that applies to *every* ground-like surface, not only the one a
    primitive named: an object rolling off the end of its planned ramp is caught
    by the ground beneath it rather than falling through — the support handoff the
    compiled per-primitive constraints do not express. It acts whenever a body is
    within contact of a surface it is over, so it works even when the plan's
    support window does not cover the frame an impact happens on.

    Contact is treated as **bilateral** for a body in sustained contact: its full
    normal velocity is removed, so a box struck from the side slides along the
    ground instead of hopping off it, and a ball stays on its ramp. A body whose
    active primitive legitimately leaves the surface (``AIRBORNE`` — a fall, a
    launch, a bounce) is exempt and keeps unilateral contact, so it can lift off.
    A penetrating body is lifted back to the surface.

    Kinetic Coulomb friction then decelerates the tangential velocity of a
    *sliding* body by ``mu * g * dt``, clamped so it can stop the body but never
    reverse it. A *rolling* body is exempt, because rolling without slip
    dissipates no energy; braking it with kinetic friction is what left the ball
    crawling down its ramp. The distinction is drawn by which constraint is
    active (``NON_SLIDING`` vs ``FRICTION_CONE``), never by what the object is.
    """
    for name, body in state.bodies.items():
        if name in leaving:
            continue
        parts = ctx.parts_world(body)
        if not parts:
            continue
        poly = np.vstack(parts)
        for surf in scene.surfaces:
            normal = np.asarray(surf.normal, dtype=np.float64)
            if normal[1] < _MIN_SUPPORT_NORMAL_Y:
                continue  # only floors and ramps catch a body; never a wall
            if not _over_segment(body, surf):
                continue
            gap = geom.plane_gap(poly, np.asarray(surf.p0, dtype=np.float64), normal)
            if gap > cfg.contact_eps:
                continue

            v = np.asarray(body.velocity, dtype=np.float64)
            # bilateral sustained contact: neither sink nor hop off the surface
            v = v - float(v @ normal) * normal
            if gap < 0.0:  # sank in: lift back to the surface
                body.position = list(np.asarray(body.position) - gap * normal)

            if name not in rolling:  # a sliding body loses energy to friction
                tangent = np.array([normal[1], -normal[0]])  # unit, along the surface
                v_t = float(v @ tangent)
                decel = cfg.friction * max(gravity, 0.0) * dt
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
    if not scene.surfaces:
        return
    floor = min(min(float(s.p0[1]), float(s.p1[1])) for s in scene.surfaces)
    for name, body in state.bodies.items():
        if name in fly_bodies:
            continue
        if body.position[1] < floor - 2.0:
            body.position = [float(body.position[0]), floor]
            if body.velocity[1] < 0.0:
                body.velocity = [float(body.velocity[0]), 0.0]


def _over_segment(body: BodyState, surf) -> bool:
    """Whether a body's centroid projects onto a surface's span (with overhang)."""
    p0 = np.asarray(surf.p0, dtype=np.float64)
    p1 = np.asarray(surf.p1, dtype=np.float64)
    axis = p1 - p0
    span = float(np.linalg.norm(axis))
    if span < 1e-9:
        return False
    t = float((np.asarray(body.position, dtype=np.float64) - p0) @ (axis / span))
    return -0.5 <= t <= span + 0.5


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


# ==========================================================================
# helpers
# ==========================================================================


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


def _unstack(X: WorldState, order: list[str], q: np.ndarray, qdot: np.ndarray) -> None:
    for k, name in enumerate(order):
        body = X.bodies[name]
        body.position = [float(q[3 * k]), float(q[3 * k + 1])]
        body.orientation = float(q[3 * k + 2])
        body.velocity = [float(qdot[3 * k]), float(qdot[3 * k + 1])]
        body.angular_velocity = float(qdot[3 * k + 2])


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


# ==========================================================================
# control parameters
# ==========================================================================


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


def _apply_impulses(state: WorldState, params: dict, at_frame: int) -> None:
    """Apply any launch impulses scheduled at ``at_frame`` to their bodies.

    An impulse is applied once, at the start of the primitive that owns it; the
    node id encodes the object, so no name lookup is needed.
    """
    for node_id, impulse in params["impulses"].items():
        # launch impulses fire at frame 0 in this milestone; the schedule-aware
        # firing frame is threaded through by the optimizer in a later stage
        if at_frame != 0:
            continue
        name = _obj_of(node_id)
        body = state.bodies.get(name)
        if body is not None:
            body.velocity = list(np.asarray(body.velocity) + impulse)


def _obj_of(node_id: str) -> str:
    """Object name from a ``<object>#<index>`` node id."""
    return node_id.split("#", 1)[0]
