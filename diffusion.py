"""
diffusion.py
------------
Encapsulates everything related to DDPM training and DDPM / DDIM sampling.

Key classes
-----------
GaussianDiffusion
    - Builds the noise schedule (betas, alphas, alpha_bars).
    - Provides a training step (forward + loss computation).
    - Provides full DDPM ancestral sampling (stochastic, T=1000 steps).
    - Provides DDIM sampling (deterministic ODE, arbitrary sub-sequence length).

Mathematical references: see TDD sections 3.3 and 3.4.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianDiffusion(nn.Module):
    """
    Manages the Gaussian diffusion process on top of an arbitrary U-Net.

    The class is responsible for:
      1. Constructing the linear beta schedule.
      2. Computing derived quantities (alpha, alpha_bar, etc.).
      3. Computing the training loss (simplified MSE against predicted noise).
      4. Running full DDPM stochastic sampling.
      5. Running accelerated DDIM deterministic sampling.
    """

    def __init__(
        self,
        model: nn.Module,
        T: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        """
        Args:
            model:      Time-conditioned U-Net that predicts epsilon.
            T:          Total number of diffusion timesteps (T=1000 in the TDD).
            beta_start: Start value of linear variance schedule.
            beta_end:   End value of linear variance schedule.
        """
        super().__init__()
        self.model = model
        self.T = T

        # ---- Build linear noise schedule ----
        # beta_t increases linearly from beta_start to beta_end over T steps
        betas = torch.linspace(beta_start, beta_end, T)          # (T,)

        # alpha_t = 1 - beta_t
        alphas = 1.0 - betas                                       # (T,)

        # alpha_bar_t = product of all alphas up to t  (cumulative product)
        # alpha_bar_t tells us how much signal is left at step t
        alpha_bars = torch.cumprod(alphas, dim=0)                  # (T,)

        # alpha_bar_{t-1}: shifted by one (prepend 1.0 for t=0 edge case)
        alpha_bars_prev = F.pad(alpha_bars[:-1], (1, 0), value=1.0)  # (T,)

        # Register as buffers so they automatically move with .to(device)
        self.register_buffer('betas',          betas)
        self.register_buffer('alphas',         alphas)
        self.register_buffer('alpha_bars',     alpha_bars)
        self.register_buffer('alpha_bars_prev', alpha_bars_prev)

        # Posterior variance: beta_tilde_t = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        # Used as sigma_t in ancestral DDPM sampling
        posterior_var = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)
        self.register_buffer('posterior_var', posterior_var)

    # ------------------------------------------------------------------
    # Helper: extract a schedule value at given timestep indices t
    # ------------------------------------------------------------------

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
        """
        Gathers values from schedule tensor `a` at timestep indices `t`,
        then reshapes to be broadcastable over an image tensor of `x_shape`.

        Args:
            a:       1-D schedule buffer of length T.
            t:       (B,) long tensor of timestep indices.
            x_shape: Shape of the image tensor, e.g. (B, C, H, W).
        Returns:
            out: (B, 1, 1, 1) tensor ready to broadcast with x_shape.
        """
        b = t.shape[0]
        out = a.gather(0, t)                # (B,)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))  # (B,1,1,1)

    # ------------------------------------------------------------------
    # Forward process: add noise to a clean image x_0
    # ------------------------------------------------------------------

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Samples x_t ~ q(x_t | x_0) using the closed-form formula:
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

        Args:
            x0:    (B, 3, H, W) clean images in [-1, 1].
            t:     (B,) long tensor of timestep indices (0-indexed).
            noise: Optional pre-drawn noise; if None, sampled from N(0, I).
        Returns:
            x_t:   (B, 3, H, W) noisy images at timestep t.
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha_bar   = self._extract(self.alpha_bars.sqrt(),           t, x0.shape)
        sqrt_one_m_alpha = self._extract((1.0 - self.alpha_bars).sqrt(),   t, x0.shape)

        return sqrt_alpha_bar * x0 + sqrt_one_m_alpha * noise

    # ------------------------------------------------------------------
    # Training loss: simplified MSE on predicted noise
    # ------------------------------------------------------------------

    def training_loss(self, x0: torch.Tensor) -> torch.Tensor:
        """
        Computes the simplified DDPM training loss:
            L_t = || epsilon - epsilon_theta(x_t, t) ||^2

        Steps:
            1. Sample a random timestep t for each image in the batch.
            2. Sample Gaussian noise epsilon.
            3. Construct x_t via the closed-form forward process.
            4. Predict epsilon with the U-Net.
            5. Return MSE loss.

        Args:
            x0: (B, 3, H, W) batch of clean images.
        Returns:
            loss: scalar MSE loss.
        """
        B = x0.shape[0]
        device = x0.device

        # Sample random timesteps uniformly in [0, T-1]
        t = torch.randint(0, self.T, (B,), device=device).long()

        # Sample noise
        noise = torch.randn_like(x0)

        # Create noisy image at timestep t
        x_t = self.q_sample(x0, t, noise)

        # Predict the noise that was added  (U-Net output = epsilon_theta)
        pred_noise = self.model(x_t, t.float())

        # Simplified loss: MSE between true and predicted noise
        return F.mse_loss(pred_noise, noise)

    # ------------------------------------------------------------------
    # DDPM Sampling: stochastic ancestral sampling (T=1000 steps)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def ddpm_sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Full stochastic DDPM reverse process.
        Loops from t=T-1 down to t=0 applying the ancestral update:

            x_{t-1} = (1/sqrt(alpha_t)) * (x_t - (1-alpha_t)/sqrt(1-alpha_bar_t) * eps_theta)
                      + sigma_t * z,   where z ~ N(0,I) for t>0, else 0.

        Args:
            batch_size: Number of images to generate.
            device:     Torch device (cuda / mps / cpu).
        Returns:
            x: (B, 3, 32, 32) generated images in [-1, 1].
        """
        shape = (batch_size, 3, 32, 32)

        # Start from pure Gaussian noise x_T ~ N(0, I)
        x = torch.randn(shape, device=device)

        # Reverse diffusion loop: T-1 down to 0
        for t_idx in reversed(range(self.T)):
            # Batch of identical timestep indices
            t = torch.full((batch_size,), t_idx, device=device, dtype=torch.long)

            # Predict noise epsilon_theta(x_t, t)
            pred_noise = self.model(x, t.float())

            # Extract schedule values for this timestep
            alpha_t     = self._extract(self.alphas,         t, x.shape)
            alpha_bar_t = self._extract(self.alpha_bars,     t, x.shape)
            sigma_t     = self._extract(self.posterior_var.sqrt(), t, x.shape)

            # Compute the mean of p(x_{t-1} | x_t)
            coeff = (1.0 - alpha_t) / (1.0 - alpha_bar_t).sqrt()
            mean  = (x - coeff * pred_noise) / alpha_t.sqrt()

            # Add stochastic noise (skip for t=0 to avoid noise at last step)
            if t_idx > 0:
                z    = torch.randn_like(x)
                x    = mean + sigma_t * z
            else:
                x    = mean

        return x  # (B, 3, 32, 32) in [-1, 1]

    # ------------------------------------------------------------------
    # DDIM Sampling: deterministic ODE on a sub-sequence of timesteps
    # ------------------------------------------------------------------

    @torch.no_grad()
    def ddim_sample(
        self,
        batch_size: int,
        device: torch.device,
        num_steps: int = 50,
    ) -> torch.Tensor:
        """
        Deterministic DDIM sampling over a sub-sequence of `num_steps` timesteps
        chosen uniformly from the full T=1000 schedule.

        For each pair (tau_i, tau_{i-1}) in the sub-sequence:
            1. Predict x_0: pred_x0 = (x_t - sqrt(1-alpha_bar_t)*eps) / sqrt(alpha_bar_t)
            2. Update:      x_{t-1} = sqrt(alpha_bar_{t-1}) * pred_x0
                                     + sqrt(1 - alpha_bar_{t-1}) * eps

        No random noise is added — this is a deterministic ODE trajectory.

        Args:
            batch_size: Number of images to generate.
            device:     Torch device.
            num_steps:  Length of the sub-sequence (e.g., 100, 50, 20).
        Returns:
            x: (B, 3, 32, 32) generated images in [-1, 1].
        """
        shape = (batch_size, 3, 32, 32)

        # Build a uniformly-spaced sub-sequence of timestep indices
        # e.g. for num_steps=50, T=1000: [980, 960, ..., 20, 0]
        step_ratio = self.T // num_steps
        timesteps  = list(reversed(range(0, self.T, step_ratio)))  # high → low

        # Start from pure Gaussian noise
        x = torch.randn(shape, device=device)

        for i, t_idx in enumerate(timesteps):
            t     = torch.full((batch_size,), t_idx, device=device, dtype=torch.long)

            # Current alpha_bar_t
            alpha_bar_t = self._extract(self.alpha_bars, t, x.shape)

            # alpha_bar_{t-1}: use the *next* timestep in the sub-sequence
            if i + 1 < len(timesteps):
                t_prev       = timesteps[i + 1]
                t_prev_idx   = torch.full((batch_size,), t_prev, device=device, dtype=torch.long)
                alpha_bar_prev = self._extract(self.alpha_bars, t_prev_idx, x.shape)
            else:
                # Last step: t-1 is step 0, alpha_bar = 1 (clean image)
                alpha_bar_prev = torch.ones_like(alpha_bar_t)

            # Predict noise epsilon_theta(x_t, t)
            pred_noise = self.model(x, t.float())

            # Predict x_0 from current x_t and predicted noise
            pred_x0 = (x - (1.0 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()

            # Clamp pred_x0 to [-1, 1] for numerical stability (optional but common)
            pred_x0 = pred_x0.clamp(-1.0, 1.0)

            # DDIM deterministic update (eta=0, no noise)
            x = alpha_bar_prev.sqrt() * pred_x0 + (1.0 - alpha_bar_prev).sqrt() * pred_noise

        return x  # (B, 3, 32, 32) in [-1, 1]
