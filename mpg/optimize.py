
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

    t = torch.arange(T, dtype=torch.float32, device=device)
    d2 = (t[:, None] - t[None, :]) ** 2
    K = torch.exp(-d2 / (2.0 * corr_len * corr_len))
    return K / K.sum(dim=1, keepdim=True)

def _dct_weights(T: int, cutoff: float, device) -> tuple[torch.Tensor, torch.Tensor]:

    k = torch.arange(T, dtype=torch.float32, device=device)
    n = torch.arange(T, dtype=torch.float32, device=device)
    basis = torch.cos(np.pi / T * (n[None, :] + 0.5) * k[:, None])
    weights = 1.0 / (1.0 + (k / cutoff) ** 2)
    return basis, weights

class _Cost:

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

        M = P.shape[0]
        total = torch.zeros(M, device=P.device)

        vel = P[:, :, 1:] - P[:, :, :-1]
        acc = vel[:, :, 1:] - vel[:, :, :-1]
        jerk = acc[:, :, 1:] - acc[:, :, :-1]

        total = total + self.w["smooth"] * (acc**2).sum(-1).mean((1, 2)) / self.unit**2
        total = total + self.w["jerk"] * (jerk**2).sum(-1).mean((1, 2)) / self.unit**2

        disp = P - self.ts.p_init[None]
        coeff = torch.einsum("kt,mntd->mnkd", self.dct_basis, disp)
        intent = (coeff**2).sum(-1) * self.dct_w[None, None, :]
        intent = (intent * self.priority[None]).mean((1, 2)) / self.unit**2
        total = total + self.w["intent"] * intent

        half = self.ts.half[None, :, None, :]
        lo = torch.relu(half - P)
        hi = torch.relu(P + half - torch.tensor(
            [self.canvas[0], self.canvas[1]], device=P.device))
        total = total + self.w["boundary"] * (lo**2 + hi**2).sum(-1).mean((1, 2)) / self.unit**2

        contact = torch.zeros(M, device=P.device)
        for i, j, t0, t1, margin, attract in self.cs.contact_pairs:
            gap = _box_gap_series(P[:, i], self.ts.half[i], P[:, j], self.ts.half[j])
            win = gap[:, t0 : t1 + 1]
            if attract:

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

    P = project(ts.p_init[None].clone(), ts)
    base_cost = float(cost(P)[0])
    history = [base_cost]

    best_P = P.clone()
    best_cost = base_cost

    sigma = cfg.mppi_sigma_frac * cs.unit_px
    sigma0 = sigma
    M = cfg.mppi_samples if device.type == "cuda" else min(cfg.mppi_samples, 128)
    stale = 0

    for _ in range(cfg.mppi_iters):
        white = torch.randn(M, N, T, 2, generator=gen, device=device) * sigma
        eps = torch.einsum("ts,mnsd->mntd", S, white)
        eps[:, :, 0, :] = 0.0

        cand = project(P + eps, ts)
        J = cost(cand)

        j_min = J.min()
        lam = torch.clamp(torch.quantile(J, 0.9) - j_min, min=1e-3)
        w = torch.softmax(-(J - j_min) / lam, dim=0)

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
    centres = P[0].detach().cpu().numpy()
    boxes: dict[str, list[list[float]]] = {}
    for i, name in enumerate(cs.names):
        w0, h0 = cs.wh0[i]
        boxes[name] = [
            box_from_centre(float(centres[i, t, 0]), float(centres[i, t, 1]), float(w0), float(h0))
            for t in range(T)
        ]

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
