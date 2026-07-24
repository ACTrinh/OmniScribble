"""The dynamics: one law, applied everywhere.

This module is the direct answer to criticism 4 — *physics is scattered
heuristics*. It contains exactly one equation of motion, solved as the KKT
system of constrained multibody dynamics, and one impulse law. Rolling,
swinging, orbiting and sliding are not special cases here: they are the same
solve with different rows in the constraint Jacobian ``J``. The 22 closed-form
generators of the legacy ``mpg.initialize`` collapse to nothing.

Theory: Gauss's principle of least constraint. Among all accelerations
consistent with the constraints, the realised one is closest, in the mass
metric, to the unconstrained acceleration ``M^{-1} f``. Equivalently, it is the
solution of the saddle-point (KKT) system

    [ M  Jᵀ ] [ q̈ ]   [ f ]
    [ J  0  ] [ λ ] = [ b ]

where ``b`` carries the constraint drift and its Baumgarte stabilisation.
Impulsive events — collision, landing — are resolved separately with the Newton
restitution law and a Coulomb friction cone, including the lever arm ``r × n`` so
that spin emerges from an off-centre impact rather than being scripted.

This module is a **leaf**: it imports only data contracts and geometry, never a
constraint graph, a motion graph or an optimizer, and never ``torch``. It works
on generalised coordinates ``q = (x, y, phi)`` per body and on plain arrays, so
it can be tested against textbook closed forms with no pipeline around it. The
architecture test enforces every one of those exclusions.
"""

from __future__ import annotations

import numpy as np

from .contracts import BodyState

__all__ = [
    "mass_matrix",
    "gravity_forces",
    "kkt_accel",
    "baumgarte_rhs",
    "integrate_semi_implicit",
    "resolve_impulse",
    "kinetic_energy",
    "potential_energy",
]


# ==========================================================================
# mass and forces
# ==========================================================================


def mass_matrix(masses: np.ndarray, inertias: np.ndarray) -> np.ndarray:
    """Block-diagonal generalised mass matrix for ``n`` planar bodies.

    Each body contributes ``diag(m, m, I)`` on the diagonal, so the matrix is
    ``3n x 3n``. Block-diagonality is exactly the statement that uncoupled
    bodies do not share inertia; coupling enters only through ``J``.

    Args:
        masses: ``(n,)`` body masses, in order.
        inertias: ``(n,)`` moments of inertia about each centroid.

    Returns:
        The ``(3n, 3n)`` mass matrix.
    """
    m = np.asarray(masses, dtype=np.float64).ravel()
    j = np.asarray(inertias, dtype=np.float64).ravel()
    n = m.shape[0]
    diag = np.empty(3 * n, dtype=np.float64)
    diag[0::3] = m
    diag[1::3] = m
    diag[2::3] = np.maximum(j, 1e-9)
    return np.diag(diag)


def gravity_forces(masses: np.ndarray, gravity: float, loaded: np.ndarray) -> np.ndarray:
    """Generalised force of gravity, ``(0, -g m, 0)`` for each loaded body.

    ``loaded`` is a boolean mask so that a self-propelled or attached body can be
    exempted — gravity is *compiled in* per body (via the ``GRAVITY_LOAD``
    constraint) rather than applied to everything unconditionally.

    Args:
        masses: ``(n,)`` body masses.
        gravity: Dimensionless ``g_hat``.
        loaded: ``(n,)`` boolean; ``True`` where gravity acts.

    Returns:
        The ``(3n,)`` generalised force vector.
    """
    m = np.asarray(masses, dtype=np.float64).ravel()
    mask = np.asarray(loaded, dtype=bool).ravel()
    f = np.zeros(3 * m.shape[0], dtype=np.float64)
    f[1::3] = -gravity * m * mask
    return f


# ==========================================================================
# the one law — Gauss's principle as a KKT solve
# ==========================================================================


def kkt_accel(
    M: np.ndarray, f: np.ndarray, J: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Constrained acceleration and multipliers from the KKT saddle system.

    Solves

        [ M  Jᵀ ] [ q̈ ]   [ f ]
        [ J  0  ] [ λ ] = [ b ]

    which is Gauss's principle of least constraint: ``q̈`` is the acceleration
    nearest ``M^{-1} f`` in the mass metric that satisfies ``J q̈ = b``. With no
    active constraints (``J`` has zero rows) it reduces to ``q̈ = M^{-1} f``, the
    free acceleration — so free flight and constrained motion are one code path.

    The saddle matrix is symmetric indefinite; a direct solve is used, falling
    back to a least-squares solve if it is singular (a redundant constraint set),
    which returns the minimum-norm multipliers rather than raising.

    Args:
        M: ``(3n, 3n)`` mass matrix.
        f: ``(3n,)`` generalised force.
        J: ``(m, 3n)`` Jacobian of the active equality constraints; ``m`` may be 0.
        b: ``(m,)`` right-hand side, typically from :func:`baumgarte_rhs`.

    Returns:
        ``(qddot, lam)`` with ``qddot`` of shape ``(3n,)`` and ``lam`` of shape
        ``(m,)``.
    """
    f = np.asarray(f, dtype=np.float64).ravel()
    n = f.shape[0]
    J = np.asarray(J, dtype=np.float64).reshape(-1, n) if np.size(J) else np.zeros((0, n))
    m = J.shape[0]

    if m == 0:
        return np.linalg.solve(M, f), np.zeros(0)

    b = np.asarray(b, dtype=np.float64).ravel()
    kkt = np.zeros((n + m, n + m), dtype=np.float64)
    kkt[:n, :n] = M
    kkt[:n, n:] = J.T
    kkt[n:, :n] = J
    rhs = np.concatenate([f, b])

    try:
        sol = np.linalg.solve(kkt, rhs)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(kkt, rhs, rcond=None)
    return sol[:n], sol[n:]


def baumgarte_rhs(
    jdot_qdot: np.ndarray,
    J: np.ndarray,
    qdot: np.ndarray,
    g: np.ndarray,
    beta: float,
) -> np.ndarray:
    """Right-hand side of the KKT lower block, with Baumgarte stabilisation.

    The acceleration-level constraint is ``J q̈ + J̇ q̇ = 0``. Numerical drift is
    damped by feeding back position and velocity error with a single coefficient
    ``beta``:

        b = -J̇q̇ - 2 β (J q̇) - β² g

    so a constraint that has drifted is pulled back rather than left to diverge.
    This is the standard critically-damped Baumgarte choice.

    Args:
        jdot_qdot: ``(m,)`` value of ``J̇ q̇``, estimated by the caller.
        J: ``(m, 3n)`` constraint Jacobian.
        qdot: ``(3n,)`` generalised velocity.
        g: ``(m,)`` constraint residuals (position error).
        beta: Stabilisation coefficient.

    Returns:
        The ``(m,)`` right-hand side ``b``.
    """
    J = np.asarray(J, dtype=np.float64)
    if J.size == 0:
        return np.zeros(0)
    jdot_qdot = np.asarray(jdot_qdot, dtype=np.float64).ravel()
    g = np.asarray(g, dtype=np.float64).ravel()
    j_qdot = J @ np.asarray(qdot, dtype=np.float64).ravel()
    return -jdot_qdot - 2.0 * beta * j_qdot - beta * beta * g


# ==========================================================================
# integration
# ==========================================================================


def integrate_semi_implicit(
    q: np.ndarray, qdot: np.ndarray, qddot: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """One semi-implicit (symplectic) Euler step.

    Velocity is updated first and the new velocity advances the position, which
    conserves energy far better than explicit Euler on oscillatory systems — the
    property the pendulum energy-drift test checks.

    Args:
        q: ``(3n,)`` generalised coordinates.
        qdot: ``(3n,)`` generalised velocities.
        qddot: ``(3n,)`` generalised accelerations.
        dt: Time step, in frames.

    Returns:
        ``(q_next, qdot_next)``.
    """
    qdot_next = np.asarray(qdot, dtype=np.float64) + dt * np.asarray(qddot, dtype=np.float64)
    q_next = np.asarray(q, dtype=np.float64) + dt * qdot_next
    return q_next, qdot_next


# ==========================================================================
# impulsive events — the one collision law
# ==========================================================================


def resolve_impulse(
    a: BodyState,
    b: BodyState,
    normal: np.ndarray,
    contact: np.ndarray,
    ma: float,
    mb: float,
    ia: float,
    ib: float,
    *,
    restitution: float,
    friction: float,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Resolve a collision impulse between two planar rigid bodies.

    Applies the Newton restitution law along the contact normal and a Coulomb
    friction impulse along the tangent, clamped to the friction cone. Lever arms
    from each centroid to the contact point couple linear and angular motion, so
    an off-centre hit imparts spin — the reason ``phi, omega`` are in the state
    at all. A body of infinite mass (a surface) is passed ``ma`` or ``mb`` as
    ``inf`` and simply does not move.

    Momentum is conserved by construction: equal and opposite impulses are
    applied to the pair. Kinetic energy is conserved when ``restitution == 1``
    and dissipated otherwise, never created.

    Args:
        a, b: The two bodies' states (their velocities are read, not mutated).
        normal: Unit contact normal pointing from ``a`` to ``b``.
        contact: World-frame contact point.
        ma, mb: Masses; ``inf`` for an immovable body.
        ia, ib: Moments of inertia; ``inf`` for an immovable body.
        restitution: Newton coefficient ``e`` in ``[0, 1]``.
        friction: Coulomb coefficient ``mu >= 0``.

    Returns:
        ``(dv_a, dω_a, dv_b, dω_b)`` velocity and angular-velocity changes.
    """
    n = _unit(np.asarray(normal, dtype=np.float64))
    tangent = np.array([-n[1], n[0]])
    c = np.asarray(contact, dtype=np.float64)

    ra = c - np.asarray(a.position, dtype=np.float64)
    rb = c - np.asarray(b.position, dtype=np.float64)
    va = np.asarray(a.velocity, dtype=np.float64)
    vb = np.asarray(b.velocity, dtype=np.float64)

    # relative velocity at the contact point, including the lever-arm terms
    v_contact_a = va + a.angular_velocity * _perp(ra)
    v_contact_b = vb + b.angular_velocity * _perp(rb)
    v_rel = v_contact_b - v_contact_a
    v_rel_n = float(v_rel @ n)

    if v_rel_n >= 0.0:
        # already separating; no impulse
        return np.zeros(2), 0.0, np.zeros(2), 0.0

    inv_ma, inv_mb = _inv(ma), _inv(mb)
    inv_ia, inv_ib = _inv(ia), _inv(ib)

    # effective mass along a direction d, including rotational contribution
    def k(d: np.ndarray) -> float:
        cross_a = float(np.cross(ra, d))
        cross_b = float(np.cross(rb, d))
        return inv_ma + inv_mb + inv_ia * cross_a**2 + inv_ib * cross_b**2

    jn = -(1.0 + restitution) * v_rel_n / max(k(n), 1e-12)

    # Coulomb friction along the tangent, clamped to the cone |jt| <= mu jn
    v_rel_t = float(v_rel @ tangent)
    jt = -v_rel_t / max(k(tangent), 1e-12)
    jt = float(np.clip(jt, -friction * abs(jn), friction * abs(jn)))

    impulse = jn * n + jt * tangent
    dv_a = -impulse * inv_ma
    dv_b = impulse * inv_mb
    dw_a = -inv_ia * float(np.cross(ra, impulse))
    dw_b = inv_ib * float(np.cross(rb, impulse))
    return dv_a, dw_a, dv_b, dw_b


# ==========================================================================
# energy — for the passive-energy constraint and for diagnostics
# ==========================================================================


def kinetic_energy(mass: float, inertia: float, velocity: np.ndarray, omega: float) -> float:
    """Translational plus rotational kinetic energy of one body."""
    v = np.asarray(velocity, dtype=np.float64)
    return float(0.5 * mass * (v @ v) + 0.5 * inertia * omega * omega)


def potential_energy(mass: float, gravity: float, height: float) -> float:
    """Gravitational potential energy ``m g h`` in the y-up world frame."""
    return float(mass * gravity * height)


# ==========================================================================
# helpers
# ==========================================================================


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _perp(r: np.ndarray) -> np.ndarray:
    """The planar cross product ``omega x r`` for unit omega: ``(-r_y, r_x)``."""
    return np.array([-r[1], r[0]])


def _inv(x: float) -> float:
    """Reciprocal, with an infinite mass mapping to zero inverse mass."""
    return 0.0 if not np.isfinite(x) or x <= 0.0 else 1.0 / x
