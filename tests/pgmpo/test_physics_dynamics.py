"""P5 — the dynamics, checked against textbook closed forms.

These tests need no pipeline: the module is a leaf, so each law is validated
directly. The discriminating checks are the ones that would expose a scripted
special case masquerading as physics — free fall matching (1/2) g t^2, a
pendulum conserving energy, a rolling disc satisfying v = omega r, and a
two-body impact conserving momentum — all from the one KKT solve and the one
impulse law, with no verb dispatch anywhere.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from pgmpo import physics_dynamics as pd
from pgmpo.contracts import BodyState


# --- mass matrix ----------------------------------------------------------


def test_mass_matrix_is_block_diagonal():
    M = pd.mass_matrix(np.array([2.0, 3.0]), np.array([0.5, 1.5]))
    assert M.shape == (6, 6)
    assert np.allclose(np.diag(M), [2, 2, 0.5, 3, 3, 1.5])
    assert np.allclose(M - np.diag(np.diag(M)), 0.0)


def test_uncoupled_bodies_do_not_share_inertia():
    """Block-diagonality *is* independence; there is no code that enforces it."""
    M = pd.mass_matrix(np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    assert M[0, 3] == 0.0 and M[2, 4] == 0.0


# --- free flight = the KKT solve with no constraints ----------------------


def test_free_fall_matches_half_g_t_squared():
    """The oldest closed form in physics, from the unconstrained KKT solve."""
    g = 0.6
    m = 1.7
    M = pd.mass_matrix(np.array([m]), np.array([1.0]))
    f = pd.gravity_forces(np.array([m]), g, np.array([True]))

    q = np.zeros(3)
    qdot = np.zeros(3)
    dt = 1.0 / 32.0
    steps = 320
    for _ in range(steps):
        qddot, lam = pd.kkt_accel(M, f, np.zeros((0, 3)), np.zeros(0))
        q, qdot = pd.integrate_semi_implicit(q, qdot, qddot, dt)

    t = steps * dt
    expected = -0.5 * g * t * t
    # semi-implicit Euler has O(dt) drop bias; check to a couple percent
    assert q[1] == pytest.approx(expected, rel=0.03)


def test_no_active_constraints_gives_the_free_acceleration():
    M = pd.mass_matrix(np.array([2.0]), np.array([1.0]))
    f = np.array([4.0, -6.0, 0.0])
    qddot, lam = pd.kkt_accel(M, f, np.zeros((0, 3)), np.zeros(0))
    assert np.allclose(qddot, [2.0, -3.0, 0.0])
    assert lam.shape == (0,)


def test_horizontal_velocity_is_untouched_by_gravity():
    g = 0.5
    m = 1.0
    M = pd.mass_matrix(np.array([m]), np.array([1.0]))
    f = pd.gravity_forces(np.array([m]), g, np.array([True]))
    q, qdot = np.zeros(3), np.array([1.3, 0.0, 0.0])
    for _ in range(64):
        qddot, _ = pd.kkt_accel(M, f, np.zeros((0, 3)), np.zeros(0))
        q, qdot = pd.integrate_semi_implicit(q, qdot, qddot, 1.0 / 16.0)
    assert qdot[0] == pytest.approx(1.3)


# --- a constraint is just a row in J --------------------------------------


def test_a_horizontal_support_constraint_cancels_vertical_acceleration():
    """Support is one row of J; the KKT solve zeroes the normal acceleration."""
    g, m = 0.6, 1.0
    M = pd.mass_matrix(np.array([m]), np.array([1.0]))
    f = pd.gravity_forces(np.array([m]), g, np.array([True]))
    J = np.array([[0.0, 1.0, 0.0]])  # constrain y
    b = np.zeros(1)
    qddot, lam = pd.kkt_accel(M, f, J, b)
    assert qddot[1] == pytest.approx(0.0, abs=1e-9)
    # the reaction force on the body is -Jᵀλ; it must be the upward normal g*m
    reaction = -(J.T @ lam)
    assert reaction[1] == pytest.approx(g * m, rel=1e-9)


def test_pendulum_conserves_energy_within_one_percent():
    """A swing is the pivot constraint |p - c| = L; nothing about it is scripted."""
    g, m, L = 0.5, 1.0, 3.0
    inertia = 1.0
    M = pd.mass_matrix(np.array([m]), np.array([inertia]))
    f = pd.gravity_forces(np.array([m]), g, np.array([True]))
    centre = np.array([0.0, 0.0])

    # start at the horizontal, at rest
    q = np.array([L, 0.0, 0.0])
    qdot = np.zeros(3)
    dt = 1.0 / 200.0

    def energy(q, qdot):
        # measure height from the lowest point of the swing so the reference
        # energy is strictly positive
        return pd.kinetic_energy(m, inertia, qdot[:2], qdot[2]) + pd.potential_energy(
            m, g, q[1] + L
        )

    e0 = energy(q, qdot)
    beta = 20.0
    for _ in range(2000):
        p = q[:2]
        d = p - centre
        dist = float(np.linalg.norm(d))
        J = np.zeros((1, 3))
        J[0, :2] = d / dist  # d/dq of (|p-c| - L)
        residual = np.array([dist - L])
        # Jdot qdot for |p-c|: (|v|^2 - (d.v/|d|)^2)/|d|
        v = qdot[:2]
        jdot_qdot = np.array([(v @ v - (d @ v) ** 2 / dist**2) / dist])
        b = pd.baumgarte_rhs(jdot_qdot, J, qdot, residual, beta)
        qddot, _ = pd.kkt_accel(M, f, J, b)
        q, qdot = pd.integrate_semi_implicit(q, qdot, qddot, dt)

    assert abs(energy(q, qdot) - e0) / abs(e0) < 0.01
    # and it stayed on the circle
    assert float(np.linalg.norm(q[:2] - centre)) == pytest.approx(L, rel=0.02)


def test_rolling_without_slipping_is_a_constraint_not_a_formula():
    """A rolling row v_t - omega r = 0 makes the disc spin as it translates."""
    m, r, inertia = 1.0, 1.0, 0.5  # a unit disc: I = 1/2 m r^2
    M = pd.mass_matrix(np.array([m]), np.array([inertia]))
    tangent = np.array([1.0, 0.0])
    # rolling constraint on (vx, vy, omega): vx - omega r = 0  ->  J row [1,0,-r]
    J = np.array([[1.0, 0.0, -r]])
    # apply a tangential force; the constraint must couple translation to spin
    f = np.array([2.0, 0.0, 0.0])
    q, qdot = np.zeros(3), np.zeros(3)
    dt = 1.0 / 64.0
    for _ in range(64):
        b = pd.baumgarte_rhs(np.zeros(1), J, qdot, np.array([qdot[0] - qdot[2] * r]), 10.0)
        qddot, _ = pd.kkt_accel(M, f, J, b)
        q, qdot = pd.integrate_semi_implicit(q, qdot, qddot, dt)
    assert qdot[0] == pytest.approx(qdot[2] * r, rel=1e-3)  # v_t = omega r


# --- the KKT residual is actually satisfied -------------------------------


def test_the_kkt_solution_satisfies_its_own_constraint_row():
    M = pd.mass_matrix(np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    f = np.array([1.0, -2.0, 0.3, -0.5, 0.7, 0.0])
    rng = np.random.default_rng(0)
    J = rng.normal(size=(2, 6))
    b = rng.normal(size=2)
    qddot, lam = pd.kkt_accel(M, f, J, b)
    assert np.allclose(J @ qddot, b, atol=1e-9)


def test_redundant_constraints_do_not_crash():
    """A duplicated constraint makes the saddle matrix singular; lstsq recovers."""
    M = pd.mass_matrix(np.array([1.0]), np.array([1.0]))
    f = np.array([0.0, -1.0, 0.0])
    J = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])  # identical rows
    b = np.zeros(2)
    qddot, lam = pd.kkt_accel(M, f, J, b)
    assert qddot[1] == pytest.approx(0.0, abs=1e-9)


# --- impulses -------------------------------------------------------------


def _still(name, pos, vel=(0.0, 0.0), omega=0.0):
    return BodyState(object=name, position=list(pos), velocity=list(vel), angular_velocity=omega)


def test_head_on_elastic_impact_conserves_momentum_and_energy():
    """Equal masses, e=1: velocities swap, momentum and energy are conserved."""
    a = _still("a", (0.0, 0.0), vel=(1.0, 0.0))
    b = _still("b", (2.0, 0.0), vel=(0.0, 0.0))
    n = np.array([1.0, 0.0])
    contact = np.array([1.0, 0.0])
    dv_a, dw_a, dv_b, dw_b = pd.resolve_impulse(
        a, b, n, contact, 1.0, 1.0, 1.0, 1.0, restitution=1.0, friction=0.0
    )
    va = np.array(a.velocity) + dv_a
    vb = np.array(b.velocity) + dv_b
    assert np.allclose(va, [0.0, 0.0], atol=1e-9)   # a stops
    assert np.allclose(vb, [1.0, 0.0], atol=1e-9)   # b takes the velocity
    assert np.allclose(va + vb, [1.0, 0.0])          # momentum conserved


def test_inelastic_impact_dissipates_energy_but_conserves_momentum():
    a = _still("a", (0.0, 0.0), vel=(1.0, 0.0))
    b = _still("b", (2.0, 0.0))
    n = np.array([1.0, 0.0])
    dv_a, _, dv_b, _ = pd.resolve_impulse(
        a, b, n, np.array([1.0, 0.0]), 1.0, 1.0, 1.0, 1.0, restitution=0.0, friction=0.0
    )
    va, vb = np.array(a.velocity) + dv_a, np.array(b.velocity) + dv_b
    assert np.allclose(va, vb, atol=1e-9)            # move together
    ke0 = 0.5 * 1.0
    ke1 = 0.5 * (va @ va) + 0.5 * (vb @ vb)
    assert ke1 < ke0                                  # energy lost
    assert np.allclose(va + vb, [1.0, 0.0])           # momentum kept


def test_an_immovable_surface_reflects_without_moving():
    """Infinite mass: the ball bounces, the ground does not budge."""
    ball = _still("ball", (0.0, 1.0), vel=(0.0, -1.0))
    ground = _still("ground", (0.0, 0.0))
    n = np.array([0.0, 1.0])  # points up, from ground toward ball
    dv_a, _, dv_b, _ = pd.resolve_impulse(
        ground, ball, n, np.array([0.0, 0.0]),
        math.inf, 1.0, math.inf, 1.0, restitution=1.0, friction=0.0
    )
    assert np.allclose(dv_a, [0.0, 0.0])              # ground immovable
    assert (np.array(ball.velocity) + dv_b)[1] == pytest.approx(1.0)  # reflected


def test_off_centre_impact_produces_spin():
    """The reason phi, omega are in the state: an off-centre hit imparts torque."""
    a = _still("a", (0.0, 0.0), vel=(1.0, 0.0))
    b = _still("b", (2.0, 0.0))
    n = np.array([1.0, 0.0])
    contact = np.array([1.0, 0.8])  # above b's centre line
    _, _, _, dw_b = pd.resolve_impulse(
        a, b, n, contact, 1.0, 1.0, 0.3, 0.3, restitution=0.5, friction=0.0
    )
    assert abs(dw_b) > 1e-6, "an off-centre impact must impart spin"


def test_separating_bodies_receive_no_impulse():
    a = _still("a", (0.0, 0.0), vel=(-1.0, 0.0))  # moving away from b
    b = _still("b", (2.0, 0.0), vel=(1.0, 0.0))
    dv_a, dw_a, dv_b, dw_b = pd.resolve_impulse(
        a, b, np.array([1.0, 0.0]), np.array([1.0, 0.0]),
        1.0, 1.0, 1.0, 1.0, restitution=1.0, friction=0.0
    )
    assert np.allclose([dv_a, dv_b], 0.0) and dw_a == 0.0 and dw_b == 0.0


def test_friction_impulse_stays_in_the_cone():
    """Tangential impulse is clamped to mu * jn — never more."""
    a = _still("a", (0.0, 0.0), vel=(1.0, -1.0))  # oblique approach
    b = _still("b", (0.0, -1.0))
    n = np.array([0.0, 1.0])
    dv_a, _, dv_b, _ = pd.resolve_impulse(
        a, b, n, np.array([0.0, -0.5]), 1.0, math.inf, 1.0, math.inf,
        restitution=0.0, friction=0.2
    )
    # normal impulse magnitude
    jn = abs(dv_a[1]) * 1.0
    jt = abs(dv_a[0]) * 1.0
    assert jt <= 0.2 * jn + 1e-9
