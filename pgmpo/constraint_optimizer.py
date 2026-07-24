"""Stage 7 — constraint-aware optimization in state space.

The optimizer repairs a trajectory by searching a low-dimensional **control
parameter** vector ``theta`` — initial impulses, actuation coefficients, per
contact restitution/friction within bounded priors, and the scene gravity — never
pixels and never raw states. Any ``theta`` inside the schema's bounds yields a
dynamically consistent trajectory, because :func:`pgmpo.state_rollout.rollout`
integrates the real dynamics; physical plausibility is therefore structural, not
something a penalty has to buy back.

The objective is an **augmented Lagrangian** over the compiled constraints
(§8.3 of the design). Its multiplier update *is* the feedback loop: after each
outer iteration the per-constraint severities from the ViolationReport drive the
multipliers, so a satisfied constraint exerts no force on the solution and a
violated one has its penalty escalated. "Repair only what is violated" is then
the method of multipliers, not a heuristic.

Three solvers compose (§8.4-8.5): closed-form **projection** restores geometric
violations that admit one; derivative-free **MPPI** handles the rest, which is
the right choice because the rollout is non-smooth at contact events where
gradients are unreliable; and the outer loop accepts a step only if it improves
the report lexicographically on ``(hard failures, total severity)``, so the
result is never worse than the initialisation and the loop provably terminates.

This module imports the rollout and the verifier but nothing above them, and it
is the only place ``torch``-free MPPI on ``theta`` lives. The rollout does not
import it back — the separation *MPPI is the optimizer, not the physics engine*
is a compile-time fact.
"""

from __future__ import annotations

import numpy as np

from . import constraint_verifier, state_rollout
from .config import PGConfig
from .constraint_graph import ConstraintGraph, project
from .contracts import (
    MotionGraph,
    OptimizeResult,
    RolloutResult,
    Schedule,
    StateTrajectory,
    ViolationReport,
    WorldState,
)
from .types import Hardness, Status

__all__ = ["optimize", "restore", "augmented_lagrangian"]

_HARD_WEIGHT = 4.0
"""How much more a hard-constraint residual costs than a soft one in the objective."""


def optimize(
    x0: WorldState,
    graph: MotionGraph,
    cg: ConstraintGraph,
    schedule: Schedule,
    cfg: PGConfig,
    theta0: np.ndarray | None = None,
) -> OptimizeResult:
    """Repair a trajectory by minimising constraint loss over control parameters.

    Runs the outer augmented-Lagrangian loop: roll out, verify, and — depending
    on the mix of remaining violations — restore geometric ones by projection
    and drive physical ones by MPPI, updating the multipliers from the report
    each round. The best trajectory by the lexicographic key
    ``(hard failures, total severity)`` is kept, so the returned result never
    regresses below the initialisation.

    Args:
        x0: The initial world state (Stage 4 output).
        graph: The motion plan.
        cg: The compiled constraint graph, whose parameter schema defines the
            search space.
        schedule: The plan's schedule, for the verifier's ordering check.
        cfg: Optimizer budget, penalty growth, and MPPI settings.
        theta0: Starting parameters; the schema priors when omitted.

    Returns:
        An :class:`~pgmpo.contracts.OptimizeResult` with the best parameters,
        its trajectory, its report, and the multiplier/penalty state.
    """
    schema = cg.parameters
    rng = np.random.default_rng(cfg.seed)
    lo, hi = schema.bounds()
    theta = schema.prior_vector() if theta0 is None else np.clip(theta0, lo, hi)

    multipliers = {c.id: 0.0 for c in cg.constraints}
    penalties = {c.id: cfg.al_rho0 for c in cg.constraints}

    best = _evaluate(theta, x0, graph, cg, schedule, cfg)
    best_key = best.report.key()
    history: list[float] = [best.report.total_severity()]

    for _ in range(cfg.outer_iters):
        if not best.report.failing():
            break  # nothing left to repair

        # 1. restoration: closed-form projection of geometric violations
        restored = restore(best.trajectory, best.report, cg, cfg)
        if restored is not None:
            cand = _reverify(restored, x0, graph, cg, schedule, cfg, best)
            best, best_key = _accept(cand, best, best_key)

        # 2. MPPI on theta, driven by the augmented Lagrangian
        theta = _mppi_step(theta, x0, graph, cg, schedule, cfg, multipliers, penalties, rng)
        cand = _evaluate(theta, x0, graph, cg, schedule, cfg)
        best, best_key = _accept(cand, best, best_key)

        # 3. the feedback loop: multipliers and penalties from the report
        _update_multipliers(best.report, cg, multipliers, penalties, cfg)
        history.append(best.report.total_severity())

    return OptimizeResult(
        theta=[float(v) for v in best.theta],
        trajectory=best.trajectory,
        report=best.report,
        iterations=len(history) - 1,
        history=history,
        multipliers=multipliers,
        penalties=penalties,
        converged=not best.report.failing(),
    )


# ==========================================================================
# the augmented Lagrangian objective
# ==========================================================================


def augmented_lagrangian(
    report: ViolationReport,
    theta: np.ndarray,
    theta_prior: np.ndarray,
    multipliers: dict[str, float],
    penalties: dict[str, float],
    cfg: PGConfig,
) -> float:
    """The augmented-Lagrangian value for a rollout's report and its parameters.

    ``L = J_task(theta) + sum_c [ lambda_c ghat_c + (rho_c/2) ghat_c^2 ]`` where
    ``ghat_c`` is the constraint's normalised severity from the report and
    ``J_task`` is a small regulariser on the parameters — control effort and a
    prior that pulls ``theta`` toward its compiled values. No term compares
    pixels, boxes, or renderings; "intent preservation" is a prior on the
    *parameters*, not on an image.

    Args:
        report: The violation report of the rollout produced by ``theta``.
        theta: The parameters that produced it.
        theta_prior: The schema priors, for the intent-preservation term.
        multipliers: Per-constraint Lagrange multipliers.
        penalties: Per-constraint penalty weights.
        cfg: Supplies the task-cost weights.

    Returns:
        The scalar objective (lower is better).
    """
    task = _task_cost(theta, theta_prior, cfg)
    lag = 0.0
    for v in report.violations:
        g = _severity_residual(v)
        if g <= 0.0:
            continue  # satisfied: exerts no force on the solution
        lam = multipliers.get(v.constraint_id, 0.0)
        rho = penalties.get(v.constraint_id, cfg.al_rho0)
        # a hard constraint costs more than a soft one, so the optimizer spends
        # its budget on physical impossibilities before cosmetic imperfections
        weight = _HARD_WEIGHT if v.hardness is Hardness.HARD else 1.0
        lag += weight * (lam * g + 0.5 * rho * g * g)
    return float(task + lag)


def _task_cost(theta: np.ndarray, prior: np.ndarray, cfg: PGConfig) -> float:
    """Regularisers only: control effort and a prior pulling theta to its intent."""
    w = cfg.task_weights
    effort = w.get("effort", 0.05) * float(theta @ theta)
    intent = w.get("prior", 0.02) * float((theta - prior) @ (theta - prior))
    return effort + intent


def _severity_residual(v) -> float:
    """The report severity a violation contributes, 0 when it passes."""
    return v.severity if v.status is not Status.PASS else 0.0


# ==========================================================================
# restoration by projection
# ==========================================================================


def restore(
    X: StateTrajectory, report: ViolationReport, cg: ConstraintGraph, cfg: PGConfig
) -> StateTrajectory | None:
    """Project the trajectory onto the violated geometric constraints.

    For each failing constraint that admits a closed-form projection, snap the
    offending frames onto its constraint set. Alternating projection over a few
    sweeps approximates the projection onto the intersection; for the convex
    constraints here it converges, and for non-penetration (non-convex) only
    local convergence is claimed. Every projection records a velocity change that
    reduces confidence — projections are never free.

    Args:
        X: The trajectory to repair.
        report: The violations to repair.
        cg: The constraint graph, for residuals and projections.
        cfg: Supplies the projection sweep count.

    Returns:
        A repaired trajectory, or ``None`` when no failing constraint is
        projectable (so the caller falls through to MPPI).
    """
    projectable = [
        v for v in report.failing() if v.projectable
    ]
    if not projectable:
        return None

    ctx = cg.context()
    out = X.model_copy(deep=True)
    by_id = {c.id: c for c in cg.constraints}

    for _ in range(max(1, cfg.projection_iters)):
        moved = False
        for v in projectable:
            c = by_id.get(v.constraint_id)
            if c is None:
                continue
            for t in c.support.frames(out.num_frames):
                if t >= len(out.frames):
                    continue
                before = out.frames[t]
                projected = project(c, before, ctx)
                if projected is None:
                    continue
                _debit(before, projected, c.scope, cfg)
                out.frames[t] = projected
                moved = True
        if not moved:
            break
    out.stage = "optimized"
    return out


def _debit(before: WorldState, after: WorldState, scope: list[str], cfg: PGConfig) -> None:
    """Charge a projection's position change against the scoped bodies' confidence."""
    scale = max(cfg.max_speed, 1e-6)
    for name in scope:
        b0, b1 = before.bodies.get(name), after.bodies.get(name)
        if b0 is None or b1 is None:
            continue
        shift = float(np.linalg.norm(np.asarray(b1.position) - np.asarray(b0.position)))
        b1.confidence = float(b1.confidence * np.exp(-shift / scale))


# ==========================================================================
# MPPI on theta
# ==========================================================================


def _mppi_step(
    theta: np.ndarray,
    x0: WorldState,
    graph: MotionGraph,
    cg: ConstraintGraph,
    schedule: Schedule,
    cfg: PGConfig,
    multipliers: dict[str, float],
    penalties: dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """One model-predictive path-integral update of the parameter vector.

    Samples ``M`` perturbations from the schema's sampling scale, rolls each out,
    scores it by the augmented Lagrangian, and forms the softmax-weighted mean
    update. Derivative-free is the right choice because the rollout is non-smooth
    at contact events, exactly where the interesting constraints live. The
    sampling scale shrinks geometrically with a patience-based floor.

    Args:
        theta: Current parameters.
        x0, graph, cg, schedule, cfg: The rollout and verification context.
        multipliers, penalties: Current augmented-Lagrangian state.
        rng: Seeded generator, so the step is reproducible.

    Returns:
        The updated (and bound-clipped) parameter vector.
    """
    schema = cg.parameters
    if schema.dim == 0:
        return theta
    lo, hi = schema.bounds()
    prior = schema.prior_vector()
    sigma = np.maximum(schema.sigma_vector(), 1e-6)

    scale = 1.0
    best_theta = theta.copy()
    best_cost = _al_cost(theta, x0, graph, cg, schedule, cfg, multipliers, penalties, prior)
    patience = 0

    for _ in range(cfg.mppi_iters):
        eps = rng.normal(size=(cfg.mppi_samples, schema.dim)) * (sigma * scale)
        thetas = np.clip(theta + eps, lo, hi)
        costs = np.array([
            _al_cost(th, x0, graph, cg, schedule, cfg, multipliers, penalties, prior)
            for th in thetas
        ])
        finite = np.isfinite(costs)
        if not finite.any():
            break
        c = costs.copy()
        c[~finite] = np.max(costs[finite]) + 1.0
        weights = _softmax(-(c - c.min()) / max(cfg.mppi_temperature, 1e-6))
        theta = np.clip(theta + weights @ (thetas - theta), lo, hi)

        cost = _al_cost(theta, x0, graph, cg, schedule, cfg, multipliers, penalties, prior)
        if cost < best_cost - 1e-9:
            best_cost, best_theta, patience = cost, theta.copy(), 0
        else:
            patience += 1
        scale = max(cfg.mppi_sigma_floor, scale * cfg.mppi_sigma_decay)
        if patience >= cfg.mppi_patience:
            break

    return best_theta


def _al_cost(
    theta: np.ndarray,
    x0: WorldState,
    graph: MotionGraph,
    cg: ConstraintGraph,
    schedule: Schedule,
    cfg: PGConfig,
    multipliers: dict[str, float],
    penalties: dict[str, float],
    prior: np.ndarray,
) -> float:
    """Roll out ``theta``, verify, and return its augmented-Lagrangian value."""
    rollout = state_rollout.rollout(x0, graph, cg, theta, cfg)
    if not rollout.ok:
        return float("inf")
    report = constraint_verifier.verify(cg, rollout, schedule, cfg)
    return augmented_lagrangian(report, theta, prior, multipliers, penalties, cfg)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    s = e.sum()
    return e / s if s > 0 else np.full_like(x, 1.0 / len(x))


# ==========================================================================
# the multiplier update — the feedback loop
# ==========================================================================


def _update_multipliers(
    report: ViolationReport,
    cg: ConstraintGraph,
    multipliers: dict[str, float],
    penalties: dict[str, float],
    cfg: PGConfig,
) -> None:
    """Update multipliers and penalties from the report — the method of multipliers.

    ``lambda_c <- max(0, lambda_c + rho_c ghat_c)`` and ``rho_c`` grows by a
    factor when the violation failed to shrink. A satisfied constraint has
    ``ghat_c = 0``, so its multiplier and penalty are untouched and it exerts no
    pressure — which is precisely what makes "repair only the violated
    constraints" an algorithm rather than a heuristic.
    """
    prev = getattr(_update_multipliers, "_prev", {})
    for v in report.violations:
        g = _severity_residual(v)
        lam = multipliers.get(v.constraint_id, 0.0)
        multipliers[v.constraint_id] = max(0.0, lam + penalties[v.constraint_id] * g)
        if g > cfg.al_progress * prev.get(v.constraint_id, g) and g > 0.0:
            penalties[v.constraint_id] = min(
                cfg.al_rho_max, penalties[v.constraint_id] * cfg.al_rho_growth
            )
    _update_multipliers._prev = {v.constraint_id: _severity_residual(v) for v in report.violations}


# ==========================================================================
# candidate bookkeeping
# ==========================================================================


class _Candidate:
    """A parameter vector with the trajectory and report it produced."""

    __slots__ = ("theta", "trajectory", "report")

    def __init__(self, theta: np.ndarray, trajectory: StateTrajectory, report: ViolationReport) -> None:
        self.theta = theta
        self.trajectory = trajectory
        self.report = report


def _evaluate(
    theta: np.ndarray,
    x0: WorldState,
    graph: MotionGraph,
    cg: ConstraintGraph,
    schedule: Schedule,
    cfg: PGConfig,
) -> _Candidate:
    """Roll out and verify one parameter vector."""
    rollout = state_rollout.rollout(x0, graph, cg, theta, cfg)
    report = constraint_verifier.verify(cg, rollout, schedule, cfg)
    return _Candidate(theta.copy(), rollout.trajectory, report)


def _reverify(
    X: StateTrajectory,
    x0: WorldState,
    graph: MotionGraph,
    cg: ConstraintGraph,
    schedule: Schedule,
    cfg: PGConfig,
    base: _Candidate,
) -> _Candidate:
    """Re-verify a projected trajectory, keeping the base parameters and realised graph."""
    from . import interaction_graph

    interactions = interaction_graph.detect_series(X, cg.scene, cfg)
    report = constraint_verifier.verify(
        cg, RolloutResult(trajectory=X, interactions=interactions), schedule, cfg
    )
    return _Candidate(base.theta.copy(), X, report)


def _accept(cand: _Candidate, best: _Candidate, best_key: tuple[int, float]):
    """Accept a candidate only if it improves the lexicographic key.

    Monotone acceptance on ``(hard failures, total severity)`` over a finite
    budget guarantees termination and that the result is never worse than where
    it started.
    """
    key = cand.report.key()
    if key < best_key:
        return cand, key
    return best, best_key
