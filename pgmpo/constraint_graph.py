"""The constraint graph and the single definition of every constraint's residual.

This module answers criticism 4 — *physics is scattered heuristics* — by giving
every :class:`~pgmpo.types.ConstraintKind` exactly one residual function, one
Jacobian, and, where a closed form exists, one projection, all in a registry
keyed by **kind** and never by an object's name. The dynamics use the residual
to enforce, the verifier uses it to judge, and the optimizer uses it to penalise,
so those three can no longer disagree — which is the structural fix for the
disconnected-validation criticism (criticism 3).

The residual convention is uniform. For :attr:`~pgmpo.types.Relation.EQ` the
constraint holds when ``g == 0``; for :attr:`~pgmpo.types.Relation.GEQ` when
``g >= 0``. Every residual is in **world units**, so a severity is a
dimensionless multiple of the constraint's own tolerance and severities across
different kinds are commensurable.

Generalised coordinates are ``q = (x, y, phi)`` per body, so a constraint's
Jacobian row has three columns per body it scopes. The Jacobians here are the
same rows the KKT solver in :mod:`pgmpo.physics_dynamics` assembles; defining
them next to the residual is what keeps enforce-and-judge consistent by
construction.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from . import geom
from .config import PGConfig
from .contracts import (
    BodyState,
    Constraint,
    ParameterSchema,
    SceneGraph,
    Surface,
    WorldState,
)
from .types import ConstraintKind, Relation

__all__ = [
    "ConstraintGraph",
    "residual",
    "jacobian",
    "project",
    "is_active",
    "register_residual",
]


ResidualFn = Callable[[Constraint, WorldState, "_Context"], float]
JacobianFn = Callable[[Constraint, WorldState, "_Context"], np.ndarray]
ProjectFn = Callable[[Constraint, WorldState, "_Context"], WorldState | None]

_RESIDUALS: dict[ConstraintKind, ResidualFn] = {}
_JACOBIANS: dict[ConstraintKind, JacobianFn] = {}
_PROJECTIONS: dict[ConstraintKind, ProjectFn] = {}


def register_residual(
    kind: ConstraintKind,
    *,
    jacobian: JacobianFn | None = None,
    projection: ProjectFn | None = None,
) -> Callable[[ResidualFn], ResidualFn]:
    """Register the residual (and optional Jacobian/projection) for one kind.

    Dispatch is by :class:`~pgmpo.types.ConstraintKind`, so no evaluator ever
    sees an object's name or category. A kind with a projection is
    ``projectable`` and can be repaired by the optimizer's restoration phase
    without running MPPI.

    Args:
        kind: The constraint kind this evaluator serves.
        jacobian: Optional analytic Jacobian; defaults to a finite difference.
        projection: Optional closed-form projection onto the constraint set.

    Returns:
        A decorator that stores the residual and returns it unchanged.
    """

    def wrap(fn: ResidualFn) -> ResidualFn:
        _RESIDUALS[kind] = fn
        if jacobian is not None:
            _JACOBIANS[kind] = jacobian
        if projection is not None:
            _PROJECTIONS[kind] = projection
        return fn

    return wrap


class _Context:
    """Scene-frame geometry a residual needs, cached across a rollout.

    A residual is a pure function of ``(constraint, state)`` given the scene,
    but it needs to resolve surface ids and body polygons. The context holds the
    scene so those lookups do not leak into the residual signatures, and caches
    world-frame part polygons per (body, orientation) so repeated GJK queries in
    an MPPI batch do not re-transform the same polygon thousands of times.
    """

    __slots__ = ("scene", "gravity", "_poly_cache")

    def __init__(self, scene: SceneGraph, gravity: float) -> None:
        self.scene = scene
        self.gravity = float(gravity)
        self._poly_cache: dict[tuple[str, int, int, int], list[np.ndarray]] = {}

    def surface(self, sid: str | None) -> Surface | None:
        return self.scene.surface(sid) if sid else None

    def parts_world(self, body: BodyState) -> list[np.ndarray]:
        """World-frame convex parts of a body at its current pose.

        Cached by the full pose — position *and* orientation — because a body
        moves during a rollout and a projection, and a cache keyed on
        orientation alone would return the polygon at a stale position. The key
        is quantised so that bit-identical poses (the common case across the
        several constraints evaluated at one frame) share one transform, while
        any real pose change invalidates it.
        """
        obj = self.scene.objects.get(body.object)
        if obj is None:
            return []
        key = (
            body.object,
            int(round(body.position[0] * 1e6)),
            int(round(body.position[1] * 1e6)),
            int(round(body.orientation * 1e6)),
        )
        cached = self._poly_cache.get(key)
        if cached is None:
            position = np.asarray(body.position, dtype=np.float64)
            cached = [
                geom.transform(q, position, body.orientation)
                for q in obj.body.parts_arrays()
            ]
            self._poly_cache[key] = cached
        return cached

    def radius(self, name: str) -> float:
        obj = self.scene.objects.get(name)
        return obj.body.radius if obj else 1.0


def residual(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Signed residual of one constraint at one instant, in world units.

    Missing bodies or references yield ``0.0`` (vacuously satisfied) rather than
    raising, so a constraint whose object has left the scene does not crash the
    verifier — it simply exerts no force.
    """
    fn = _RESIDUALS.get(c.kind)
    if fn is None:
        return 0.0
    try:
        return float(fn(c, X, ctx))
    except (KeyError, IndexError, ValueError):
        return 0.0


def jacobian(c: Constraint, X: WorldState, ctx: _Context, order: list[str]) -> np.ndarray:
    """Jacobian row of one constraint over the stacked coordinate vector.

    ``order`` is the body ordering of the generalised coordinate vector
    ``q in R^{3n}``; the returned array has shape ``(1, 3n)``. A registered
    analytic Jacobian returns the *local* derivatives ``[dg/dx, dg/dy, dg/dphi]``
    for each body in ``c.scope`` (concatenated in scope order); this function
    scatters them into the global row at each body's slot. When no analytic
    Jacobian is registered a central finite difference of the residual is taken
    over the scoped bodies, so a new constraint is usable before its derivative
    is worked out by hand.

    Scattering here — rather than in each analytic function — is what lets a
    residual's derivative be written once, in body-local terms, and still assemble
    correctly into a multi-body system.
    """
    n = len(order)
    fn = _JACOBIANS.get(c.kind)
    if fn is None:
        return _finite_difference_jacobian(c, X, ctx, order)

    local = np.asarray(fn(c, X, ctx), dtype=np.float64).ravel()
    idx = {name: k for k, name in enumerate(order)}
    row = np.zeros((1, 3 * n))
    for s, name in enumerate(c.scope):
        if name not in idx:
            continue
        base = 3 * idx[name]
        row[0, base : base + 3] = local[3 * s : 3 * s + 3]
    return row


def project(c: Constraint, X: WorldState, ctx: _Context) -> WorldState | None:
    """Closed-form projection of the state onto ``g_c = 0``, if one exists.

    Returns a new state with the projected body, or ``None`` when the kind has
    no registered projection. The projection is the optimizer's restoration
    move; it records the velocity change it imposes, which reduces confidence.
    """
    fn = _PROJECTIONS.get(c.kind)
    if fn is None:
        return None
    return fn(c, X, ctx)


def is_active(c: Constraint, X: WorldState, ctx: _Context) -> bool:
    """Whether an inequality constraint is currently binding.

    Equalities are always active. An inequality is active when it is violated or
    on the verge — ``g <= tolerance`` — which is the standard active-set entry
    test and what makes the mode of an object (design section 5.2) *derived*
    from which constraints bind rather than authored.
    """
    if c.relation is Relation.EQ:
        return True
    return residual(c, X, ctx) <= c.tolerance


def _finite_difference_jacobian(
    c: Constraint, X: WorldState, ctx: _Context, order: list[str]
) -> np.ndarray:
    """Central-difference Jacobian over the coordinates of the scoped bodies."""
    n = len(order)
    row = np.zeros(3 * n)
    eps = 1e-6
    idx = {name: k for k, name in enumerate(order)}

    for name in c.scope:
        if name not in idx:
            continue
        base = idx[name] * 3
        body = X.bodies.get(name)
        if body is None:
            continue
        for axis, field in enumerate(("position", "position", "orientation")):
            plus, minus = _perturb(X, name, axis, +eps), _perturb(X, name, axis, -eps)
            row[base + axis] = (
                residual(c, plus, ctx) - residual(c, minus, ctx)
            ) / (2.0 * eps)
    return row.reshape(1, 3 * n)


def _perturb(X: WorldState, name: str, axis: int, delta: float) -> WorldState:
    """A copy of the state with one coordinate of one body nudged."""
    out = X.model_copy(deep=True)
    body = out.bodies[name]
    if axis < 2:
        pos = list(body.position)
        pos[axis] += delta
        body.position = pos
    else:
        body.orientation += delta
    return out


def _body(X: WorldState, name: str) -> BodyState:
    return X.bodies[name]


def _n(v) -> np.ndarray:
    return np.asarray(v, dtype=np.float64)


def _support_project(c: Constraint, X: WorldState, ctx: _Context) -> WorldState | None:
    surf = ctx.surface(c.reference)
    if surf is None or not c.scope:
        return None
    out = X.model_copy(deep=True)
    body = out.bodies[c.scope[0]]
    normal = _n(surf.normal)
    parts = ctx.parts_world(body)
    if not parts:
        return None
    gap = geom.plane_gap(np.vstack(parts), _n(surf.p0), normal)
    body.position = list(_n(body.position) - gap * normal)
    return out


def _support_jacobian(c: Constraint, X: WorldState, ctx: _Context) -> np.ndarray:
    """dg/dq of the plane gap: the surface normal, and no orientation coupling.

    ``g = (centroid - p0) . n - reach(phi)``. Its centroid derivative is exactly
    the surface normal ``n``; the orientation term (through the support reach) is
    higher order and its neglect is what keeps this Jacobian constant, so
    ``J-dot q-dot = 0`` and the support constraint introduces no drift term.
    """
    surf = ctx.surface(c.reference)
    if surf is None:
        return np.zeros(3)
    n = _n(surf.normal)
    return np.array([n[0], n[1], 0.0])


@register_residual(
    ConstraintKind.CONTINUOUS_SUPPORT,
    jacobian=_support_jacobian,
    projection=_support_project,
)
def _continuous_support(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Distance from the body's lowest point to its support plane. Zero on contact."""
    surf = ctx.surface(c.reference)
    body = _body(X, c.scope[0])
    parts = ctx.parts_world(body)
    if surf is None or not parts:
        return 0.0
    return geom.plane_gap(np.vstack(parts), _n(surf.p0), _n(surf.normal))


def _segment_project(c: Constraint, X: WorldState, ctx: _Context) -> WorldState | None:
    surf = ctx.surface(c.reference)
    if surf is None or not c.scope:
        return None
    p0, p1 = surf.endpoints()
    axis = p1 - p0
    span = float(np.linalg.norm(axis))
    if span < 1e-9:
        return None
    out = X.model_copy(deep=True)
    body = out.bodies[c.scope[0]]
    unit = axis / span
    t = float((_n(body.position) - p0) @ unit)
    t_clamped = float(min(max(t, 0.0), span))
    body.position = list(_n(body.position) + (t_clamped - t) * unit)
    return out


def _segment_jacobian(c: Constraint, X: WorldState, ctx: _Context) -> np.ndarray:
    """dg/dq of ``min(t, span - t)``: along the surface axis, toward the near end."""
    surf = ctx.surface(c.reference)
    body = _body(X, c.scope[0])
    if surf is None:
        return np.zeros(3)
    p0, p1 = surf.endpoints()
    axis = p1 - p0
    span = float(np.linalg.norm(axis))
    if span < 1e-9:
        return np.zeros(3)
    unit = axis / span
    t = float((_n(body.position) - p0) @ unit)
    direction = unit if t <= span - t else -unit
    return np.array([direction[0], direction[1], 0.0])


@register_residual(
    ConstraintKind.STAY_ON_SEGMENT,
    jacobian=_segment_jacobian,
    projection=_segment_project,
)
def _stay_on_segment(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Signed slack of the body's foot inside the surface span. Negative past an end."""
    surf = ctx.surface(c.reference)
    body = _body(X, c.scope[0])
    if surf is None:
        return 0.0
    p0, p1 = surf.endpoints()
    axis = p1 - p0
    span = float(np.linalg.norm(axis))
    if span < 1e-9:
        return 0.0
    t = float((_n(body.position) - p0) @ (axis / span))
    return float(min(t, span - t))


@register_residual(ConstraintKind.INSIDE_CANVAS)
def _inside_canvas(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Signed distance of the body inside the world-frame canvas border.

    The only residual that is legitimately a *rendering* constraint; its
    provenance layer says so (design section 6.2), so nothing mistakes it for
    physics.
    """
    body = _body(X, c.scope[0])
    x_min, y_min, x_max, y_max = ctx.scene.camera.canvas_world
    r = ctx.radius(c.scope[0])
    p = _n(body.position)
    return float(min(p[0] - x_min, x_max - p[0], p[1] - y_min, y_max - p[1]) + r * 0.0)


def _no_penetrate_project(c: Constraint, X: WorldState, ctx: _Context) -> WorldState | None:
    """Push the two bodies apart along the contact normal to remove overlap.

    Non-convex in general, so only local convergence is claimed. The separation
    is split evenly, which is the projection onto the nearest non-penetrating
    configuration in the equal-mass metric; the rollout's impulse resolver, not
    this projection, is where mass asymmetry enters.
    """
    a, b = _body(X, c.scope[0]), _body(X, c.scope[1])
    pa, pb = ctx.parts_world(a), ctx.parts_world(b)
    if not pa or not pb:
        return None
    query = geom.body_distance(pa, pb)
    if query.distance >= 0.0:
        return X
    out = X.model_copy(deep=True)
    shift = 0.5 * (-query.distance) * query.normal
    out.bodies[c.scope[0]].position = list(_n(a.position) - shift)
    out.bodies[c.scope[1]].position = list(_n(b.position) + shift)
    return out


@register_residual(ConstraintKind.NO_PENETRATE, projection=_no_penetrate_project)
def _no_penetrate(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Exact convex-decomposition distance between two bodies. Negative overlaps.

    A cutoff of a few tolerances skips the exact query when the bodies are far
    apart: a non-penetration constraint whose bodies are nowhere near each other
    is satisfied, and its exact separation does not matter to the severity, so
    the bounding-box lower bound is returned instead. This is what keeps the
    verifier and the MPPI inner loop affordable across a full rollout.
    """
    a, b = _body(X, c.scope[0]), _body(X, c.scope[1])
    pa, pb = ctx.parts_world(a), ctx.parts_world(b)
    if not pa or not pb:
        return 0.0
    return geom.body_distance(pa, pb, cutoff=8.0 * c.tolerance).distance


def _pivot_centre(c: Constraint, X: WorldState) -> np.ndarray:
    """Resolve a fixed pivot or an offset carried by another body."""
    if c.reference in X.bodies:
        host = _body(X, c.reference)
        offset = _n(c.params.get("pivot_offset", [0.0, 0.0]))
        return _n(host.position) + offset
    return _n(c.params.get("pivot", _body(X, c.scope[0]).position))


def _pivot_project(c: Constraint, X: WorldState, ctx: _Context) -> WorldState | None:
    body = _body(X, c.scope[0])
    centre = _pivot_centre(c, X)
    length = float(c.params.get("length", ctx.radius(c.scope[0])))
    d = _n(body.position) - centre
    dist = float(np.linalg.norm(d))
    if dist < 1e-9:
        return None
    out = X.model_copy(deep=True)
    out.bodies[c.scope[0]].position = list(centre + d / dist * length)
    return out


def _pivot_jacobian(c: Constraint, X: WorldState, ctx: _Context) -> np.ndarray:
    """Radial derivative, including the opposite row on a moving host."""
    body = _body(X, c.scope[0])
    centre = _pivot_centre(c, X)
    d = _n(body.position) - centre
    dist = float(np.linalg.norm(d))
    if dist < 1e-9:
        return np.zeros(3 * len(c.scope))
    u = d / dist
    local = [u[0], u[1], 0.0]
    if len(c.scope) > 1:
        local += [-u[0], -u[1], 0.0]
    return np.asarray(local, dtype=np.float64)


@register_residual(ConstraintKind.PIVOT, jacobian=_pivot_jacobian, projection=_pivot_project)
def _pivot(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Deviation from the circle about a fixed or body-carried pivot."""
    body = _body(X, c.scope[0])
    centre = _pivot_centre(c, X)
    length = float(c.params.get("length", ctx.radius(c.scope[0])))
    return float(np.linalg.norm(_n(body.position) - centre) - length)


def _orbit_project(c: Constraint, X: WorldState, ctx: _Context) -> WorldState | None:
    body = _body(X, c.scope[0])
    centre = _n(_body(X, c.reference).position) if c.reference in X.bodies else _n(
        c.params.get("centre", [0.0, 0.0])
    )
    radius = float(c.params.get("radius", 1.0))
    d = _n(body.position) - centre
    dist = float(np.linalg.norm(d))
    if dist < 1e-9:
        return None
    out = X.model_copy(deep=True)
    out.bodies[c.scope[0]].position = list(centre + d / dist * radius)
    return out


def _orbit_jacobian(c: Constraint, X: WorldState, ctx: _Context) -> np.ndarray:
    """dg/dq of ``|p_a - p_c| - r``: radial on the orbiter, anti-radial on the centre."""
    body = _body(X, c.scope[0])
    centre = _n(_body(X, c.reference).position) if c.reference in X.bodies else _n(
        c.params.get("centre", [0.0, 0.0])
    )
    d = _n(body.position) - centre
    dist = float(np.linalg.norm(d))
    if dist < 1e-9:
        return np.zeros(3 * len(c.scope))
    u = d / dist
    local = [u[0], u[1], 0.0]
    if len(c.scope) > 1:
        local += [-u[0], -u[1], 0.0]
    return np.array(local)


@register_residual(ConstraintKind.ORBIT, jacobian=_orbit_jacobian, projection=_orbit_project)
def _orbit(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Deviation from a circle of radius ``radius`` about another body's centre."""
    body = _body(X, c.scope[0])
    centre = _n(_body(X, c.reference).position) if c.reference in X.bodies else _n(
        c.params.get("centre", [0.0, 0.0])
    )
    radius = float(c.params.get("radius", 1.0))
    return float(np.linalg.norm(_n(body.position) - centre) - radius)


def _attach_project(c: Constraint, X: WorldState, ctx: _Context) -> WorldState | None:
    """Snap one Cartesian row of a rigid link onto its drawn offset."""
    a_name, b_name = c.scope
    a, b = _body(X, a_name), _body(X, b_name)
    offset = _n(c.params.get("offset", [0.0, 0.0]))
    axis = c.params.get("axis")
    m_a = ctx.scene.objects[a_name].body.mass if a_name in ctx.scene.objects else 1.0
    m_b = ctx.scene.objects[b_name].body.mass if b_name in ctx.scene.objects else 1.0
    out = X.model_copy(deep=True)
    if axis is None:
        if m_b >= m_a:
            out.bodies[a_name].position = list(_n(b.position) + offset)
        else:
            out.bodies[b_name].position = list(_n(a.position) - offset)
        return out

    k = int(axis)
    if m_b >= m_a:
        position = _n(a.position)
        position[k] = _n(b.position)[k] + offset[k]
        out.bodies[a_name].position = list(position)
    else:
        position = _n(b.position)
        position[k] = _n(a.position)[k] - offset[k]
        out.bodies[b_name].position = list(position)
    return out


def _attach_jacobian(c: Constraint, X: WorldState, ctx: _Context) -> np.ndarray:
    """A stable x/y equality row; unlike a norm it is nonzero at feasibility."""
    axis = c.params.get("axis")
    if axis is not None:
        k = int(axis)
        local = np.zeros(6)
        local[k] = 1.0
        local[3 + k] = -1.0
        return local
    a, b = _body(X, c.scope[0]), _body(X, c.scope[1])
    offset = _n(c.params.get("offset", [0.0, 0.0]))
    d = (_n(a.position) - _n(b.position)) - offset
    dist = float(np.linalg.norm(d))
    if dist < 1e-9:
        return np.zeros(6)
    u = d / dist
    return np.array([u[0], u[1], 0.0, -u[0], -u[1], 0.0])


@register_residual(ConstraintKind.ATTACH, jacobian=_attach_jacobian, projection=_attach_project)
def _attach(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """One rigid-offset component, with legacy norm support for old artifacts."""
    a, b = _body(X, c.scope[0]), _body(X, c.scope[1])
    offset = _n(c.params.get("offset", [0.0, 0.0]))
    error = (_n(a.position) - _n(b.position)) - offset
    axis = c.params.get("axis")
    return float(error[int(axis)]) if axis is not None else float(np.linalg.norm(error))


def _cable_terms(
    c: Constraint, X: WorldState
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    a, b = _body(X, c.scope[0]), _body(X, c.scope[1])
    pa = _n(a.position) + _n(c.params.get("attach_a", [0.0, 0.0]))
    pb = _n(b.position) + _n(c.params.get("attach_b", [0.0, 0.0]))
    da = pa - _n(c.params.get("guide_a", pa))
    db = pb - _n(c.params.get("guide_b", pb))
    la, lb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
    ua = da / la if la > 1e-9 else np.zeros(2)
    ub = db / lb if lb > 1e-9 else np.zeros(2)
    rest = float(c.params.get("rest_length", la + lb))
    return ua, ub, pa, pb, la + lb - rest


def _cable_project(c: Constraint, X: WorldState, ctx: _Context) -> WorldState | None:
    ua, ub, _, _, error = _cable_terms(c, X)
    denom = float(ua @ ua + ub @ ub)
    if denom < 1e-12:
        return None
    out = X.model_copy(deep=True)
    correction = error / denom
    a, b = c.scope
    out.bodies[a].position = list(_n(out.bodies[a].position) - correction * ua)
    out.bodies[b].position = list(_n(out.bodies[b].position) - correction * ub)
    return out


def _cable_jacobian(c: Constraint, X: WorldState, ctx: _Context) -> np.ndarray:
    ua, ub, _, _, _ = _cable_terms(c, X)
    return np.array([ua[0], ua[1], 0.0, ub[0], ub[1], 0.0])


@register_residual(
    ConstraintKind.CABLE,
    jacobian=_cable_jacobian,
    projection=_cable_project,
)
def _cable(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Inextensible routed cable: the two variable leg lengths have constant sum."""
    return float(_cable_terms(c, X)[-1])


@register_residual(ConstraintKind.SPRING)
def _spring(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Hooke force declaration; force balance is integrated by the rollout."""
    return 0.0


@register_residual(ConstraintKind.NON_SLIDING)
def _non_sliding(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Rolling-without-slipping residual ``v_t - omega r`` along the surface tangent."""
    surf = ctx.surface(c.reference)
    body = _body(X, c.scope[0])
    if surf is None:
        return 0.0
    tangent = _n(surf.downhill)
    v_t = float(_n(body.velocity) @ tangent)
    r = ctx.radius(c.scope[0])
    return float(v_t - body.angular_velocity * r)


@register_residual(ConstraintKind.GRAVITY_LOAD)
def _gravity_load(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """A declaration, not a constraint: residual is identically zero.

    Its presence tells the dynamics to add ``(0, -g m)`` over the window; there
    is nothing to verify, so the residual is zero and the verifier reports it as
    trivially satisfied. Kept in the vocabulary so gravity is *compiled in*
    rather than switched on by a hidden flag.
    """
    return 0.0


@register_residual(ConstraintKind.FRICTION_CONE)
def _friction_cone(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Coulomb cone slack ``mu*lambda_n - |lambda_t|`` from recorded contact forces."""
    body = _body(X, c.scope[0])
    mu = float(c.params.get("friction", 0.35))
    for contact in body.contacts:
        if c.reference in (None, contact.other):
            return float(mu * contact.normal_force - abs(contact.tangent_force))
    return 0.0


@register_residual(ConstraintKind.ENERGY_NON_INCREASE)
def _energy_non_increase(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Instantaneous mechanical power of a passive body; non-positive when satisfied.

    Evaluated as ``-(d/dt) E`` so the ``geq`` convention holds: a passive object
    may lose energy to friction but never gain it. Uses the recorded
    acceleration as the time derivative of velocity.
    """
    body = _body(X, c.scope[0])
    obj = ctx.scene.objects.get(c.scope[0])
    m = obj.body.mass if obj else 1.0
    v = _n(body.velocity)
    a = _n(body.acceleration)
    power_kinetic = m * float(v @ a)
    power_potential = m * ctx.gravity * float(body.velocity[1])
    return float(-(power_kinetic + power_potential))


@register_residual(ConstraintKind.EVENT_ORDER)
def _event_order(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Slack of an ordering ``t(e2) - t(e1) - delta`` between two event times.

    The Simple Temporal Network is where ordering is *solved*; this residual
    exists so that an ordering compiled into the constraint graph can still be
    *measured* against a realised trajectory, keeping the registry total over
    the vocabulary. The event times are recorded on the constraint by the
    rollout when the events fire.
    """
    t1 = float(c.params.get("t_first", 0.0))
    t2 = float(c.params.get("t_second", 0.0))
    delta = float(c.params.get("delta", 0.0))
    return float(t2 - t1 - delta)


@register_residual(ConstraintKind.PRE_CONTACT_REST)
def _pre_contact_rest(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Speed of a body that must stay at rest until its contact instant.

    Active only before ``instant``; afterwards it is vacuously satisfied. This
    is what makes "the box does not move until the ball reaches it" a checkable
    residual rather than a hope.
    """
    instant = c.support.instant
    if instant is not None and X.time > instant + 1e-9:
        return 0.0
    return float(np.linalg.norm(_body(X, c.scope[0]).velocity))


@register_residual(ConstraintKind.CONTACT_MAINTAINED)
def _contact_maintained(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """How far two bodies are beyond the contact threshold. Zero while touching.

    ``geq`` residual: satisfied (``>= 0``) when the gap is within ``epsilon``,
    violated by the amount the bodies have separated.
    """
    a, b = _body(X, c.scope[0]), _body(X, c.scope[1])
    pa, pb = ctx.parts_world(a), ctx.parts_world(b)
    if not pa or not pb:
        return 0.0
    eps = float(c.params.get("epsilon", 0.09))
    return float(eps - geom.body_distance(pa, pb).distance)


@register_residual(ConstraintKind.AIRBORNE)
def _airborne(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Clearance of a body above the nearest surface; must be positive while aloft."""
    body = _body(X, c.scope[0])
    parts = ctx.parts_world(body)
    if not parts:
        return 0.0
    poly = np.vstack(parts)
    centre = _n(body.position)
    radius = ctx.radius(c.scope[0])
    gaps = []
    for surface in ctx.scene.surfaces:
        if _n(surface.normal)[1] <= 0.0:
            continue
        p0, p1 = surface.endpoints()
        axis = p1 - p0
        span = float(np.linalg.norm(axis))
        if span < 1e-9:
            continue
        along = float((centre - p0) @ (axis / span))
        if -radius <= along <= span + radius:
            gaps.append(geom.plane_gap(poly, p0, _n(surface.normal)))
    return float(min(gaps)) if gaps else 1.0


@register_residual(ConstraintKind.REACH_AT)
def _reach_at(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Distance from a body to a target point it must reach at its instant."""
    body = _body(X, c.scope[0])
    target = _n(c.params.get("target", body.position))
    return float(np.linalg.norm(_n(body.position) - target))


@register_residual(ConstraintKind.MOMENTUM_TRANSFER)
def _momentum_transfer(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Total linear momentum of the pair minus its recorded pre-event value.

    Conservation across a collision means this is zero. The pre-event momentum
    is stored on the constraint by the rollout when it resolves the impulse, so
    the residual measures the drift a bad restitution introduced.
    """
    a, b = _body(X, c.scope[0]), _body(X, c.scope[1])
    oa = ctx.scene.objects.get(c.scope[0])
    ob = ctx.scene.objects.get(c.scope[1])
    ma = oa.body.mass if oa else 1.0
    mb = ob.body.mass if ob else 1.0
    p = ma * _n(a.velocity) + mb * _n(b.velocity)
    p0 = _n(c.params.get("p_before", p))
    return float(np.linalg.norm(p - p0))


@register_residual(ConstraintKind.RESTITUTION_LAW)
def _restitution_law(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Newton restitution residual ``v_rel_after . n + e v_rel_before . n``."""
    a, b = _body(X, c.scope[0]), _body(X, c.scope[1])
    normal = _n(c.params.get("normal", [1.0, 0.0]))
    e = float(c.params.get("restitution", 0.2))
    v_after = float((_n(b.velocity) - _n(a.velocity)) @ normal)
    v_before = float(c.params.get("v_rel_before", -v_after / max(e, 1e-6)))
    return float(v_after + e * v_before)


@register_residual(ConstraintKind.AT_REST)
def _at_rest(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """Speed of a body that its plan says should be at rest over the window."""
    return float(np.linalg.norm(_body(X, c.scope[0]).velocity))


@register_residual(ConstraintKind.TARGET_VELOCITY)
def _target_velocity(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """How far short of a required speed a pushed body is. Zero when fast enough.

    ``geq`` residual: satisfied once the body reaches ``min_speed``, which is how
    a push's postcondition ``target_velocity > 0`` becomes measurable.
    """
    body = _body(X, c.scope[0])
    min_speed = float(c.params.get("min_speed", 0.0))
    return float(np.linalg.norm(_n(body.velocity)) - min_speed)


@register_residual(ConstraintKind.DISPLACEMENT)
def _displacement(c: Constraint, X: WorldState, ctx: _Context) -> float:
    """How far a body has moved from its start, minus a required displacement."""
    body = _body(X, c.scope[0])
    start = _n(c.params.get("start", body.position))
    required = float(c.params.get("distance", 0.0))
    return float(np.linalg.norm(_n(body.position) - start) - required)


class ConstraintGraph:
    """A queryable, provenance-carrying collection of compiled constraints.

    Unlike the flat ``GeometryConstraints`` list of the legacy system, a
    constraint here *owns its behaviour* through the registry above, and the
    graph supports the queries the rest of the pipeline needs: by object, by
    frame, by provenance, and the currently active set at a state. It also
    carries the control-parameter schema the compiler declared, so the optimizer
    can read its search space straight off the compiled artefact.

    The graph is a pure container: it holds no state and mutates nothing, so the
    same graph drives the dynamics, the verifier and the optimizer identically.
    """

    def __init__(
        self,
        constraints: list[Constraint],
        scene: SceneGraph,
        parameters: ParameterSchema | None = None,
        gravity: float = 0.0,
    ) -> None:
        self.constraints = list(constraints)
        self.scene = scene
        self.parameters = parameters or ParameterSchema()
        self.gravity = float(gravity)
        self._ctx = _Context(scene, gravity)

    def context(self) -> _Context:
        """The shared evaluation context, so residual caches persist across calls."""
        return self._ctx

    def residual(self, c: Constraint, X: WorldState) -> float:
        """Signed residual of one constraint, using the graph's cached context."""
        return residual(c, X, self._ctx)

    def is_satisfied(self, c: Constraint, X: WorldState, *, scale: float = 1.0) -> bool:
        """Whether a constraint holds at a state, within ``scale`` tolerances."""
        g = self.residual(c, X)
        tol = c.tolerance * scale
        return abs(g) <= tol if c.relation is Relation.EQ else g >= -tol

    def for_object(self, name: str) -> list[Constraint]:
        """Constraints that scope a given object."""
        return [c for c in self.constraints if name in c.scope]

    def at_frame(self, t: int) -> list[Constraint]:
        """Constraints whose temporal support contains frame ``t``."""
        # A SceneGraph deliberately has no clip length.  The old fallback to
        # 20 therefore clipped every constraint after frame 19, even when the
        # schedule and rollout were configured for a longer animation.
        support_end = max(
            (
                int(round(c.support.instant)) + 1
                if c.support.instant is not None
                else int(c.support.t1) + 1
                for c in self.constraints
            ),
            default=t + 1,
        )
        num_frames = max(t + 1, support_end)
        return [c for c in self.constraints if t in c.support.frames(num_frames)]

    def hard(self) -> list[Constraint]:
        """The constraints the rollout must enforce, not merely penalise."""
        from .types import Hardness

        return [c for c in self.constraints if c.hardness is Hardness.HARD]

    def from_primitive(self, node_id: str) -> list[Constraint]:
        """Constraints a given motion primitive compiled to — the provenance query."""
        return [c for c in self.constraints if c.provenance.node == node_id]

    def of_kind(self, kind: ConstraintKind) -> list[Constraint]:
        """Constraints of one kind."""
        return [c for c in self.constraints if c.kind is kind]

    def active_set(self, X: WorldState, t: int) -> list[Constraint]:
        """Constraints binding at state ``X`` and frame ``t``.

        Equalities in support are always in; inequalities enter only when they
        bind. The kinds represented in this set *are* the object's contact mode
        (design section 5.2), which is why a mode is never assigned by name.
        """
        return [
            c
            for c in self.at_frame(t)
            if is_active(c, X, self._ctx)
        ]

    def parameter_schema(self) -> ParameterSchema:
        """The control-parameter search space the compiler exposed."""
        return self.parameters

    def __len__(self) -> int:
        return len(self.constraints)

    def __iter__(self):
        return iter(self.constraints)
