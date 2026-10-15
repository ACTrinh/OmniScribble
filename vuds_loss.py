from __future__ import annotations

from losses import SDSLossBase, SpecifyGradient
import torch

class TWGADPLoss(SDSLossBase):
    def __init__(self, cfg, device, reuse_pipe=True,
                 mu_0=0.02,       # drift penalty strength
                 alpha=0.7,      # EMA blend weight
                 ema_beta=0.95,  # EMA decay
                 reference_decay_floor=1.0):
        super().__init__(cfg, device, reuse_pipe)
        if not 0.0 <= reference_decay_floor <= 1.0:
            raise ValueError("reference_decay_floor must be in [0, 1]")
        self.mu_0      = mu_0
        self.alpha     = alpha
        self.reference_decay_floor = float(reference_decay_floor)
        self.ema_beta  = ema_beta
        self._ema_grad = {}

    def update_ema_grad(self, grad_z, key):
        previous = self._ema_grad.get(key)
        if previous is None or previous.shape != grad_z.shape:
            ema_grad = grad_z.clone()
        else:
            ema_grad = (
                self.ema_beta * previous
                + (1.0 - self.ema_beta) * grad_z
            )
        self._ema_grad[key] = ema_grad
        return ema_grad

    def forward(self, x_aug, prompt, grad_scale=1.0, step=0,
                reference_x=None, ema_key=None):
        # Deterministic VAE latents make the preservation term stable.
        latent_z = self.prepare_latents(x_aug, sample_posterior=False)

        with torch.no_grad():
            # Standard SDS gradient
            grad_z = self.sds_grads(latent_z, prompt)

            # EMA gradient smoothing
            key = prompt if ema_key is None else ema_key
            ema_g = self.update_ema_grad(grad_z, key)
            ema_weight = min(max(float(self.alpha), 0.0), 1.0)
            grad_z = (1.0 - ema_weight) * grad_z + ema_weight * ema_g

            if reference_x is not None:
                z_ref = self.prepare_latents(
                    reference_x, sample_posterior=False
                ).detach()
                if z_ref.shape == latent_z.shape:
                    total_steps = max(int(self.cfg.num_iter), 1)
                    progress = min(max(float(step) / total_steps, 0.0), 1.0)
                    decay = (
                        self.reference_decay_floor
                        + (1.0 - self.reference_decay_floor) * (1.0 - progress)
                    )
                    mu = self.mu_0 * decay
                    drift = latent_z.detach() - z_ref
                    grad_z = grad_z + 2.0 * mu * drift

            grad_z = grad_scale * self.drop_nans(grad_z)

        return SpecifyGradient.apply(latent_z, grad_z)
