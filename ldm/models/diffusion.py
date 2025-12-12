import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np


# ---------------------------------------------------------
#  Helper: cosine beta schedule (Stable Diffusion default)
# ---------------------------------------------------------
def cosine_beta_schedule(timesteps, s=0.008):
    """
    Cosine schedule from Improved DDPM.
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


# ---------------------------------------------------------
#  DDPM + DDIM core
# ---------------------------------------------------------
class Diffusion(nn.Module):
    def __init__(
        self,
        timesteps=1000,
        beta_schedule="cosine",
        device="cuda",
    ):
        super().__init__()

        self.device = device
        self.timesteps = timesteps

        # --------------------------
        # beta schedule
        # --------------------------
        if beta_schedule == "linear":
            betas = torch.linspace(1e-4, 0.02, timesteps)
        elif beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError("Unknown schedule")

        self.register_buffer("betas", betas.float().to(device))
        self.register_buffer("alphas", (1 - betas).float().to(device))
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, dim=0))

        self.register_buffer(
            "sqrt_alphas_cumprod",
            torch.sqrt(torch.cumprod(1 - betas, dim=0))
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1 - torch.cumprod(1 - betas, dim=0))
        )

    # -----------------------------------------------------
    #  q_sample: forward diffusion  x0 → xt
    # -----------------------------------------------------
    def q_sample(self, x0, t, noise=None):
        """
        x_t = sqrt(alpha_t) * x0 + sqrt(1 - alpha_t) * noise
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_a = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)

        return sqrt_a * x0 + sqrt_om * noise

    # -----------------------------------------------------
    #  Predict x0 from model output (noise prediction)
    # -----------------------------------------------------
    def predict_x0(self, xt, eps, t):
        """
        x0 = (xt - sqrt(1-a) * eps) / sqrt(a)
        """
        sqrt_a = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        return (xt - sqrt_om * eps) / sqrt_a

    # -----------------------------------------------------
    #  p_sample: backward step (DDPM)
    # -----------------------------------------------------
    def p_sample(self, model, xt, t, context=None):
        """
        model predicts noise εθ
        """
        eps_theta = model(xt, t, context)  # (B, C, H, W)

        # compute x0
        x0_pred = self.predict_x0(xt, eps_theta, t)

        # coefficients
        betat = self.betas[t].reshape(-1, 1, 1, 1)
        at = self.alphas[t].reshape(-1, 1, 1, 1)
        act = self.alphas_cumprod[t].reshape(-1, 1, 1, 1)

        mean = (1 / torch.sqrt(at)) * (
            xt - (betat / torch.sqrt(1 - act)) * eps_theta
        )

        if t.cpu().item() == 0:
            return mean

        noise = torch.randn_like(xt)
        return mean + torch.sqrt(betat) * noise

    # -----------------------------------------------------
    #  sample loop  (DDPM)
    # -----------------------------------------------------
    @torch.no_grad()
    def sample(self, model, shape, context=None):
        B = shape[0]
        xt = torch.randn(shape, device=self.device)

        for i in tqdm(reversed(range(self.timesteps)), desc="DDPM sampling"):
            t = torch.tensor([i] * B, device=self.device, dtype=torch.long)
            xt = self.p_sample(model, xt, t, context)

        return xt

    # -----------------------------------------------------
    #  DDIM sampling
    # -----------------------------------------------------
    @torch.no_grad()
    def ddim_sample(
        self,
        model,
        shape,
        context=None,
        eta=0.0,
        steps=50,
    ):
        """
        Deterministic DDIM sampler (or stochastic if eta>0),
        used by Stable Diffusion for fast sampling.
        """
        B = shape[0]
        xt = torch.randn(shape, device=self.device)

        # sampling schedule
        step_indices = np.linspace(0, self.timesteps - 1, steps, dtype=int)

        for i, t_index in enumerate(reversed(step_indices)):
            t = torch.tensor([t_index] * B, device=self.device, dtype=torch.long)

            # predict noise
            eps = model(xt, t, context)

            # reconstruct x0
            x0 = self.predict_x0(xt, eps, t)

            # next step
            if i == steps - 1:
                return x0

            t_next = torch.tensor([step_indices[-(i + 2)]] * B, device=self.device)

            at = self.alphas_cumprod[t].reshape(-1, 1, 1, 1)
            at_next = self.alphas_cumprod[t_next].reshape(-1, 1, 1, 1)

            # DDIM formula
            xt_next = (
                torch.sqrt(at_next) * x0 +
                torch.sqrt(1 - at_next) * eps
            )

            # add noise if eta > 0
            if eta > 0:
                noise = torch.randn_like(xt)
                sigma = (
                    eta
                    * torch.sqrt((1 - at_next) / (1 - at))
                    * torch.sqrt(1 - at / at_next)
                )
                xt_next += sigma * noise

            xt = xt_next

        return xt
