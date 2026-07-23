"""Stage 7 — Trajectory Optimization by MPPI.

The initial trajectory expresses the right intent but is not physically exact:
it overshoots surfaces, its contacts land a frame early or late, its motion is
not as smooth as it should be. This stage refines it. It never invents new
behaviour -- the phases, targets and dynamics are fixed by the program -- it only
moves the trajectory to a lower-cost point in the basin the program chose.

**Why sampling rather than gradients.** The cost is full of discontinuities that
matter: a contact either happens on a frame or it does not, one box either
penetrates another or it does not, an object is either on a surface or has run
off its end. Gradients through these are zero or misleading exactly where the
interesting behaviour lives. MPPI needs only cost *evaluations*, handles the
discontinuities natively, and parallelises trivially on a GPU. The problem is
small (a few objects x 20 frames), so thousands of rollouts per iteration cost
milliseconds.

**What is optimized.** Object centre positions, ``P`` of shape ``(N, T, 2)``.
Sizes are held at their frame-0 footprint (no test scene deforms), which makes
the shrink-to-satisfy exploit *structurally* impossible: there is no size
variable to abuse. Perturbations are drawn as temporally-correlated noise -- white
noise smoothed along time -- so every sampled trajectory is smooth by
construction rather than by penalty.

**Hard vs soft.** Manifold confinement, the frame-0 pin and causal ordering are
projections applied inside every rollout (see ``dynamics.project``); they cannot
be traded away. Smoothness, boundary, contact timing and program adherence are
costs. Keeping the hard constraints hard is the lesson from the sibling project's
write-up, where a soft causality penalty let a struck box creep before contact.
"""
from __future__ import annotations

import numpy as np
import torch

from .config import MPGConfig
from .contracts import (
    GeometryConstraints,
    MotionProgram,
    SceneGraph,
    Timeline,
    TrajectoryProposal,
    box_from_centre,
)
from .dynamics import compile_scene, project, to_torch, _box_gap_series


def _smoothing_matrix(T: int, corr_len: float, device) -> torch.Tensor:
    """Row-normalized Gaussian over frame indices: smooths noise along time."""
    t = torch.arange(T, dtype=torch.float32, device=device)
    d2 = (t[:, None] - t[None, :]) ** 2
    K = torch.exp(-d2 / (2.0 * corr_len * corr_len))
    return K / K.sum(dim=1, keepdim=True)


def _dct_weights(T: int, cutoff: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """DCT-II basis and per-frequency weights for the intent prior.

    Low temporal frequencies carry the program's intent (which way, how far, in
    what phase); high frequencies carry the LLM/initializer's errors (jitter,
    wrong curvature). Weighting deviation by ``1/(1+(k/cutoff)^2)`` makes the
    optimizer cheap to de-jitter and expensive to redirect, so it refines the
    plan instead of overwriting it.
    """
    k = torch.arange(T, dtype=torch.float32, device=device)
    n = torch.arange(T, dtype=torch.float32, device=device)
    basis = torch.cos(np.pi / T * (n[None, :] + 0.5) * k[:, None])  # (T, T)
    weights = 1.0 / (1.0 + (k / cutoff) ** 2)
    return basis, weights


class _Cost:
    """The weighted cost table, evaluated over a batch of trajectories."""

    def __init__(self, cfg: MPGConfig, ts, cs, device):
        self.w = cfg.cost_weights
        self.ts = ts
        self.cs = cs
        self.unit = max(cs.unit_px, 1e-6)
        self.canvas = cs.canvas
        self.device = device
        self.dct_basis, self.dct_w = _dct_weights(cs.num_frames, cfg.intent_freq_cutoff, device)
        self.priority = torch.as_tensor(cs.priority, dtype=torch.float32, device=device)

    def __call__(self, P: torch.Tensor) -> torch.Tensor:
        """Total cost per sample. P: (M, N, T, 2) -> (M,)."""
        M = P.shape[0]
        total = torch.zeros(M, device=P.device)

        vel = P[:, :, 1:] - P[:, :, :-1]
        acc = vel[:, :, 1:] - vel[:, :, :-1]
        jerk = acc[:, :, 1:] - acc[:, :, :-1]

        total = total + self.w["smooth"] * (acc**2).sum(-1).mean((1, 2)) / self.unit**2
        total = total + self.w["jerk"] * (jerk**2).sum(-1).mean((1, 2)) / self.unit**2

        # Program adherence, DCT-frequency-weighted (the degeneracy breaker).
        disp = P - self.ts.p_init[None]                         # (M, N, T, 2)
        coeff = torch.einsum("kt,mntd->mnkd", self.dct_basis, disp)
        intent = (coeff**2).sum(-1) * self.dct_w[None, None, :]  # (M, N, T)
        intent = (intent * self.priority[None]).mean((1, 2)) / self.unit**2
        total = total + self.w["intent"] * intent

        # Boundary: centre kept inside the canvas by its FIXED half-extent.
        half = self.ts.half[None, :, None, :]                   # (1, N, 1, 2)
        lo = torch.relu(half - P)                                # left/top
        hi = torch.relu(P + half - torch.tensor(
            [self.canvas[0], self.canvas[1]], device=P.device))  # right/bottom
        total = total + self.w["boundary"] * (lo**2 + hi**2).sum(-1).mean((1, 2)) / self.unit**2

        # Contact and non-penetration between declared pairs.
        contact = torch.zeros(M, device=P.device)
        for i, j, t0, t1, margin, attract in self.cs.contact_pairs:
            gap = _box_gap_series(P[:, i], self.ts.half[i], P[:, j], self.ts.half[j])  # (M, T)
            win = gap[:, t0 : t1 + 1]
            if attract:
                # Reward the pair getting to within margin at their closest.
                contact = contact + (torch.relu(win.min(dim=1).values - margin) ** 2)
            else:
                contact = contact + (torch.relu(-win) ** 2).mean(dim=1)
        total = total + self.w["nopenetrate"] * contact / self.unit**2

        return total


def optimize(
    cfg: MPGConfig,
    scene: SceneGraph,
    program: MotionProgram,
    timeline: Timeline,
    geometry: GeometryConstraints,
    proposal: TrajectoryProposal,
) -> TrajectoryProposal:
    """Refine the initial trajectory with MPPI. Returns a new proposal."""
    device = torch.device(
        cfg.mppi_device if (cfg.mppi_device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    cs = compile_scene(scene, program, timeline, geometry, proposal, cfg.num_frames)
    if cs.n == 0:
        return proposal
    ts = to_torch(cs, device)
    cost = _Cost(cfg, ts, cs, device)

    N, T = cs.n, cfg.num_frames
    S = _smoothing_matrix(T, cfg.mppi_corr_len, device)

    P = project(ts.p_init[None].clone(), ts)          # (1, N, T, 2)
    base_cost = float(cost(P)[0])
    history = [base_cost]

    # Standard MPPI: each iteration steps the nominal trajectory by the
    # importance-weighted mean of the sampled perturbations. Per-iteration cost
    # is expected to wobble -- that is sampling, not divergence -- so the nominal
    # always steps, while a separate best-so-far is what we keep and what patience
    # watches. An earlier version required strict improvement every iteration and
    # throttled itself to a stop after four steps.
    best_P = P.clone()
    best_cost = base_cost

    sigma = cfg.mppi_sigma_frac * cs.unit_px
    sigma0 = sigma
    M = cfg.mppi_samples if device.type == "cuda" else min(cfg.mppi_samples, 128)
    stale = 0

    for _ in range(cfg.mppi_iters):
        white = torch.randn(M, N, T, 2, generator=gen, device=device) * sigma
        eps = torch.einsum("ts,mnsd->mntd", S, white)
        eps[:, :, 0, :] = 0.0                          # frame 0 is pinned

        cand = project(P + eps, ts)
        J = cost(cand)                                 # (M,)

        j_min = J.min()
        lam = torch.clamp(torch.quantile(J, 0.9) - j_min, min=1e-3)
        w = torch.softmax(-(J - j_min) / lam, dim=0)   # (M,)

        update = torch.einsum("m,mntd->ntd", w, eps)[None]
        P = project(P + update, ts)
        step_cost = float(cost(P)[0])
        history.append(step_cost)

        if step_cost < best_cost - 1e-9:
            best_cost = step_cost
            best_P = P.clone()
            stale = 0
        else:
            stale += 1
            if stale >= cfg.mppi_patience:
                break
        sigma = max(sigma * cfg.mppi_sigma_decay, cfg.mppi_sigma_floor * sigma0)

    P = best_P
    centres = P[0].detach().cpu().numpy()              # (N, T, 2)
    boxes: dict[str, list[list[float]]] = {}
    for i, name in enumerate(cs.names):
        w0, h0 = cs.wh0[i]
        boxes[name] = [
            box_from_centre(float(centres[i, t, 0]), float(centres[i, t, 1]), float(w0), float(h0))
            for t in range(T)
        ]
    # Objects with no optimizable presence (shouldn't happen) keep their input.
    for name, frames in proposal.boxes_px.items():
        boxes.setdefault(name, [list(b) for b in frames])

    meta = dict(proposal.meta)
    meta.update(
        cost_before=round(history[0], 5),
        cost_after=round(history[-1], 5),
        iters=len(history) - 1,
        device=1.0 if device.type == "cuda" else 0.0,
    )
    return TrajectoryProposal(
        sketch=proposal.sketch,
        num_frames=T,
        segments=proposal.segments,
        boxes_px=boxes,
        breakpoints=proposal.breakpoints,
        stage="optimized",
        meta=meta,
    )
