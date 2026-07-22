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


def arap_loss(new_points_g):
    """
    new_points_g: list[f] of list[n_st] of Tensor[4, 2]
    """
    frames = torch.stack([
        torch.stack(frame_pts, dim=0)
        for frame_pts in new_points_g
    ], dim=0)                              # [f, n_st, 4, 2]
    st_delta = frames.permute(1, 0, 2, 3) # [n_st, f, 4, 2]

    vel   = st_delta[:, 1:,  :, :] - st_delta[:, :-1, :, :]  # [n_st, f-1, 4, 2]
    accel = vel[:,    1:,  :, :] - vel[:,    :-1, :, :]        # [n_st, f-2, 4, 2]
    return (accel ** 2).mean()


def get_lambda_arap(step, cfg):
    """
    Warmup schedule theo tinh thần DMT:
    - 0..warmup_steps:        lambda = 0   (model học motion tự do)
    - warmup..warmup+ramp:    linear ramp  (siết dần)
    - sau ramp:               lambda_max   (full regularization)
    """
    warmup = getattr(cfg, 'arap_warmup_steps', 420)
    ramp   = getattr(cfg, 'arap_ramp_steps',   50)
    lam    = getattr(cfg, 'lambda_arap',       0.005)

    if step < warmup:
        return 0.0
    elif step < warmup + ramp:
        alpha = (step - warmup) / ramp   # 0 → 1
        return lam * alpha
    else:
        return lam