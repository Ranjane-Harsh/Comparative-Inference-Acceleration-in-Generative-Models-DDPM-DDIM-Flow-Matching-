"""
flow_matching.py
----------------
Implements Conditional Flow Matching (CFM) training and Euler-method ODE
sampling, as described in TDD section 3.5.

Key idea (Flow Matching)
------------------------
Instead of learning to reverse a stochastic diffusion process, we learn a
*deterministic vector field* u_theta(x_t, t) that transports samples from a
simple noise distribution (N(0, I)) to the data distribution.

The interpolation path is a straight line:
    x_t = t * x_1 + (1 - t) * x_0,   t ∈ [0, 1]
where x_0 ~ N(0, I) is noise and x_1 ~ p_data is a real image.

The target velocity is simply:
    v_target = x_1 - x_0   (constant along the straight-line path)

Sampling integrates the learned vector field from t=0 to t=1 using the
Euler method with N steps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowMatching(nn.Module):
    """
    Wraps a Time-Conditioned U-Net for Conditional Flow Matching.

    The U-Net here predicts *velocity* (not noise). The two use-cases
    (DDPM vs FM) share exactly the same network architecture; only the
    training objective and sampling procedure differ.
    """

    def __init__(self, model: nn.Module):
        """
        Args:
            model: A TimeConditionedUNet that will be trained to predict
                   velocity u_theta(x_t, t).
        """
        super().__init__()
        self.model = model

    # ------------------------------------------------------------------
    # Training loss: Conditional Flow Matching (CFM) MSE loss
    # ------------------------------------------------------------------

    def training_loss(self, x1: torch.Tensor) -> torch.Tensor:
        """
        Computes the CFM training loss:
            L_CFM = || v_target - u_theta(x_t, t) ||^2

        Steps:
            1. Sample noise x_0 ~ N(0, I) with the same shape as x_1.
            2. Sample a random continuous time t ~ Uniform(0, 1).
            3. Interpolate: x_t = t * x_1 + (1 - t) * x_0   (straight line).
            4. Compute target velocity: v_target = x_1 - x_0.
            5. Predict velocity with the U-Net.
            6. Return MSE loss between prediction and target.

        Args:
            x1: (B, 3, H, W) batch of real images in [-1, 1]  (data samples).
        Returns:
            loss: scalar CFM loss.
        """
        B      = x1.shape[0]
        device = x1.device

        # -- Step 1: sample noise x_0 ~ N(0, I) --
        x0 = torch.randn_like(x1)   # same shape and device as x1

        # -- Step 2: sample random time t ∈ (0, 1) per sample in the batch --
        # Shape (B, 1, 1, 1) allows broadcasting with (B, C, H, W)
        t = torch.rand(B, 1, 1, 1, device=device)   # uniform in [0, 1)

        # -- Step 3: compute interpolated image at time t --
        # Straight-line path from x_0 (noise) to x_1 (data)
        x_t = t * x1 + (1.0 - t) * x0  # (B, 3, H, W)

        # -- Step 4: target velocity is constant along the straight line --
        v_target = x1 - x0  # (B, 3, H, W)

        # -- Step 5: predict velocity with the U-Net --
        # Flatten t to (B,) for the U-Net's time embedding layer
        t_flat = t.view(B)                           # (B,)
        pred_v = self.model(x_t, t_flat)             # (B, 3, H, W)

        # -- Step 6: MSE loss --
        return F.mse_loss(pred_v, v_target)

    # ------------------------------------------------------------------
    # Sampling: Euler-method ODE integration from t=0 to t=1
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        device: torch.device,
        num_steps: int = 20,
    ) -> torch.Tensor:
        """
        Generates images by integrating the learned vector field using the
        forward Euler method:

            x_{t + dt} = x_t + u_theta(x_t, t) * dt

        Starting from x_0 ~ N(0, I) and stepping from t=0 to t=1.

        Args:
            batch_size: Number of images to generate.
            device:     Torch device (cuda / mps / cpu).
            num_steps:  Number of Euler integration steps N (e.g., 20, 10, 5).
                        Fewer steps = faster but potentially lower quality.
        Returns:
            x: (B, 3, 32, 32) generated images approximately in [-1, 1].
        """
        shape = (batch_size, 3, 32, 32)

        # Step size for Euler integration
        dt = 1.0 / num_steps

        # Initialize at t=0: pure Gaussian noise (the "source" distribution)
        x = torch.randn(shape, device=device)
        t = 0.0   # current time, scalar

        # Euler ODE loop: N steps from t=0 to t=1
        for _ in range(num_steps):
            # Broadcast scalar t to a (B,) tensor matching the batch
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.float32)

            # Predict velocity u_theta(x_t, t)
            v = self.model(x, t_tensor)  # (B, 3, H, W)

            # Euler step: move along the vector field
            x = x + v * dt

            # Advance time
            t = t + dt

        # At t=1, x should approximate a sample from the data distribution
        return x  # (B, 3, 32, 32) in approximately [-1, 1]
