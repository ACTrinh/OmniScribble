from __future__ import annotations

import torch
import torch.nn as nn
from math import comb, log
import numpy as np


class BernsteinBasis(nn.Module):
    def __init__(self, degree: int, n_frames: int, use_log_space: bool = False):
        super().__init__()
        self.degree = degree
        self.n_frames = n_frames

        t = torch.linspace(0.0, 1.0, n_frames)

        if use_log_space or degree > 50:
            # Log-space computation theo DMT Section 4.5.1
            B = self._bernstein_log_space(t, degree)
        else:
            B = torch.stack([
                comb(degree, k) * (t ** k) * ((1 - t) ** (degree - k))
                for k in range(degree + 1)
            ], dim=1)  # [n_frames, degree+1]

        self.register_buffer('B', B)

    def _bernstein_log_space(self, t, n):
        eps = 1e-7
        t_safe = t.clamp(eps, 1 - eps)
        log_t = torch.log(t_safe)
        log_1mt = torch.log(1 - t_safe)

        B = []
        for k in range(n + 1):
            # log C(n,k) + k*log(t) + (n-k)*log(1-t)
            log_comb = sum(log(n - i) - log(i + 1) for i in range(k)) if k > 0 else 0.0
            log_bk = log_comb + k * log_t + (n - k) * log_1mt
            B.append(torch.exp(log_bk))

        # t=0: only k=0 is nonzero; t=1: only k=n is nonzero
        B = torch.stack(B, dim=1)  # [n_frames, n+1]
        B[0] = 0.0;  B[0, 0]  = 1.0
        B[-1] = 0.0; B[-1, -1] = 1.0
        return B

    def forward(self, ctrl_pts):
        """
        ctrl_pts: [..., degree+1, D]
        returns:  [..., n_frames,  D]
        """
        return torch.einsum('fk, ...kd -> ...fd', self.B, ctrl_pts)


def _stack_frame_points(points_per_frame):
    if not points_per_frame:
        raise ValueError("points_per_frame must contain at least one frame")
    return torch.stack([
        torch.stack(frame_points, dim=0)
        for frame_points in points_per_frame
    ], dim=0)


def arap_loss(new_points_g, reference_points=None):
    """Penalize acceleration introduced by refinement, not planned motion."""
    frames = _stack_frame_points(new_points_g)
    if reference_points is not None:
        reference = _stack_frame_points(reference_points).detach()
        if reference.shape != frames.shape:
            raise ValueError("reference_points must match new_points_g")
        frames = frames - reference
    if frames.shape[0] < 3:
        return frames.sum() * 0.0

    st_delta = frames.permute(1, 0, 2, 3)
    velocity = st_delta[:, 1:] - st_delta[:, :-1]
    acceleration = velocity[:, 1:] - velocity[:, :-1]
    return acceleration.square().mean()


def trajectory_preservation_loss(new_points_g, reference_points, canvas_size):
    """Keep optimized control points close to the complete motion plan."""
    frames = _stack_frame_points(new_points_g)
    reference = _stack_frame_points(reference_points).detach()
    if reference.shape != frames.shape:
        raise ValueError("reference_points must match new_points_g")
    return ((frames - reference) / float(canvas_size)).square().mean()


def endpoint_preservation_loss(new_points_g, reference_points, semantic_index,
                               semantic_names, canvas_size):
    """Strongly preserve endpoints for rope/string/cable/wire strokes."""
    frames = _stack_frame_points(new_points_g)
    reference = _stack_frame_points(reference_points).detach()
    keywords = ('string', 'rope', 'cable', 'wire')
    losses = []
    for name, stroke_ids in zip(semantic_names, semantic_index):
        if not stroke_ids or not any(key in name.lower() for key in keywords):
            continue
        current_endpoints = frames[:, stroke_ids][:, :, [0, -1], :]
        reference_endpoints = reference[:, stroke_ids][:, :, [0, -1], :]
        losses.append(((current_endpoints - reference_endpoints)
                       / float(canvas_size)).square().mean())
    if not losses:
        return frames.sum() * 0.0
    return torch.stack(losses).mean()


def _normalized_pairwise(points, eps):
    distances = torch.cdist(points, points)
    mean_distance = distances.mean(dim=(-2, -1), keepdim=True).clamp_min(eps)
    return distances / mean_distance


def shape_preservation_loss(new_points_g, semantic_index,
                            reference_points=None, eps=1e-6):
    """Preserve each object relative to its planned geometry at every frame."""
    frames = _stack_frame_points(new_points_g)
    if frames.shape[0] < 2:
        return frames.sum() * 0.0
    reference_frames = (
        _stack_frame_points(reference_points).detach()
        if reference_points is not None else frames[:1].detach()
    )
    losses = []

    for stroke_ids in semantic_index:
        if not stroke_ids:
            continue
        points = frames[:, stroke_ids].reshape(frames.shape[0], -1, 2)
        reference = reference_frames[:, stroke_ids].reshape(
            reference_frames.shape[0], -1, 2)
        normalized = _normalized_pairwise(points, eps)
        normalized_reference = _normalized_pairwise(reference, eps)
        if reference_points is None:
            losses.append((normalized[1:] - normalized_reference).square().mean())
        else:
            losses.append((normalized - normalized_reference).square().mean())

    if not losses:
        return frames.sum() * 0.0
    return torch.stack(losses).mean()


def get_lambda_arap(step, cfg):
    """
    Values in [0, 1] are fractions of num_iter. Values greater than 1 remain
    absolute step counts for backward compatibility.
    """
    total_steps = max(int(getattr(cfg, 'num_iter', 1)), 1)
    warmup_cfg = float(getattr(cfg, 'arap_warmup_steps', 0.1))
    ramp_cfg = float(getattr(cfg, 'arap_ramp_steps', 0.15))
    lam = float(getattr(cfg, 'lambda_arap', 0.005))

    warmup = warmup_cfg * total_steps if 0.0 <= warmup_cfg <= 1.0 else warmup_cfg
    ramp = ramp_cfg * total_steps if 0.0 <= ramp_cfg <= 1.0 else ramp_cfg

    if step < warmup:
        return 0.0
    if ramp > 0.0 and step < warmup + ramp:
        alpha = (step - warmup) / ramp   # 0 → 1
        return lam * alpha
    return lam
