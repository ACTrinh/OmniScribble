from __future__ import annotations

from losses import SDSLossBase, SpecifyGradient
import torch

class TWGADPLoss(SDSLossBase):
    def __init__(self, cfg, device, reuse_pipe=True,
                 mu_0=0.02,       # drift penalty strength
                 alpha=0.7,      # EMA blend weight
                 ema_beta=0.95):  # EMA decay
        super().__init__(cfg, device, reuse_pipe)
        self.mu_0      = mu_0
        self.alpha     = alpha
        self.ema_beta  = ema_beta
        self._ema_grad = None
        self._z_ref    = None

    def update_ema_grad(self, grad_z):
        if self._ema_grad is None:
            self._ema_grad = grad_z.clone()
        else:
            self._ema_grad = (self.ema_beta * self._ema_grad
                              + (1 - self.ema_beta) * grad_z)
        return self._ema_grad

    def forward(self, x_aug, prompt, grad_scale=1.0, step=0):
        latent_z = self.prepare_latents(x_aug)

        with torch.no_grad():
            # Standard SDS gradient
            grad_z = self.sds_grads(latent_z, prompt)

            # EMA gradient smoothing
            ema_g  = self.update_ema_grad(grad_z)
            grad_z = grad_z + self.alpha * ema_g

            if (self._z_ref is not None
                    and self._z_ref.shape == latent_z.shape):
                mu     = self.mu_0 * (1.0 - step / self.cfg.num_iter)
                drift  = latent_z.detach() - self._z_ref
                grad_z = grad_z - 2.0 * mu * drift

            grad_z = grad_scale * self.drop_nans(grad_z)

        return SpecifyGradient.apply(latent_z, grad_z)
