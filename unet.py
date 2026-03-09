"""
unet.py
-------
Time-Conditioned U-Net used as the backbone for both DDPM/DDIM (noise prediction)
and Flow Matching (velocity prediction).

The model is intentionally agnostic to the *interpretation* of its output —
it simply takes a noisy/interpolated image tensor and a timestep, and returns
a tensor of the same spatial shape. What that tensor *means* (epsilon vs velocity)
is decided by the calling framework (diffusion.py or flow_matching.py).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Sinusoidal Time Embedding
# ---------------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    """
    Converts a scalar timestep t into a rich vector representation using
    sinusoidal positional encodings (identical in spirit to Transformer PE).

    The embedding is later projected to 'embed_dim' via two linear layers
    and injected into every resolution level of the U-Net.
    """

    def __init__(self, dim: int):
        """
        Args:
            dim: Dimensionality of the raw sinusoidal embedding.
                 Must be even so we can split into sin/cos halves.
        """
        super().__init__()
        assert dim % 2 == 0, "Sinusoidal embedding dim must be even."
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) float tensor of timesteps in [0, T] (DDPM) or [0, 1] (FM).
        Returns:
            emb: (B, dim) sinusoidal embedding tensor.
        """
        device = t.device
        half = self.dim // 2

        # Frequencies: 1 / (10000 ^ (2i / dim)) for i in [0, half)
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(half, device=device) / (half - 1)
        )  # (half,)

        # Outer product: (B, half)
        angles = t[:, None] * frequencies[None, :]  # broadcast over batch

        # Concatenate sin and cos to form the full embedding
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)  # (B, dim)
        return emb


# ---------------------------------------------------------------------------
# 2. Building-block layers
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """
    A residual convolutional block that also conditions on the time embedding.

    Structure:
        Conv -> GroupNorm -> SiLU -> (add projected time emb) -> Conv -> GroupNorm
        + skip connection (1x1 conv if channel dims differ)
    """

    def __init__(self, in_channels: int, out_channels: int, time_embed_dim: int,
                 num_groups: int = 8):
        super().__init__()

        # First conv + norm + activation
        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Project time embedding to out_channels (added after first conv)
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, out_channels)
        )

        # Second conv + norm
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.act = nn.SiLU()

        # Skip connection — identity if channels match, else 1x1 conv
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:        (B, in_channels, H, W)
            time_emb: (B, time_embed_dim)
        Returns:
            out: (B, out_channels, H, W)
        """
        # --- first half ---
        h = self.act(self.norm1(x))
        h = self.conv1(h)

        # Inject time information: project & reshape to (B, out_channels, 1, 1)
        t = self.time_proj(time_emb)[:, :, None, None]
        h = h + t

        # --- second half ---
        h = self.act(self.norm2(h))
        h = self.conv2(h)

        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """
    Single-head self-attention at a given spatial resolution.
    Applied at the bottleneck (and optionally mid-level) to capture global context.
    """

    def __init__(self, channels: int, num_groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, channels)
        # QKV projection in one shot
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)

        # Compute Q, K, V
        qkv = self.qkv(h)                          # (B, 3C, H, W)
        q, k, v = qkv.chunk(3, dim=1)              # each (B, C, H, W)

        # Flatten spatial dims for attention: (B, C, H*W)
        q = q.view(B, C, -1)
        k = k.view(B, C, -1)
        v = v.view(B, C, -1)

        # Scaled dot-product attention
        scale = C ** -0.5
        attn = torch.bmm(q.permute(0, 2, 1), k) * scale  # (B, HW, HW)
        attn = attn.softmax(dim=-1)

        # Aggregate values
        out = torch.bmm(v, attn.permute(0, 2, 1))  # (B, C, HW)
        out = out.view(B, C, H, W)
        out = self.proj_out(out)

        return x + out  # residual


class Downsample(nn.Module):
    """Strided 2x2 convolution to halve spatial resolution."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=2, stride=2)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """2x nearest-neighbor upsample followed by a conv to clean up artifacts."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


# ---------------------------------------------------------------------------
# 3. Main U-Net
# ---------------------------------------------------------------------------

class TimeConditionedUNet(nn.Module):
    """
    A Time-Conditioned U-Net designed for 32x32 images (CIFAR-10).

    Architecture summary
    --------------------
    Encoder (3 resolution levels):
        32x32 → 16x16 → 8x8

    Bottleneck (8x8):
        ResBlock → Attention → ResBlock

    Decoder (3 resolution levels, with skip connections from encoder):
        8x8 → 16x16 → 32x32

    Final head:
        GroupNorm → SiLU → Conv2d(3) → output same shape as input

    The model is fully agnostic to whether it predicts epsilon or velocity.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_mults: tuple = (1, 2, 2),   # multipliers per resolution level
        time_embed_dim: int = 256,
        num_res_blocks: int = 2,
        attention_resolutions: tuple = (2,), # apply attention at level indices
        num_groups: int = 8,
    ):
        super().__init__()

        # ---- Time embedding MLP ----
        # Raw sinusoidal embedding → two linear layers with SiLU
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # ---- Initial projection ----
        # Map input image channels to base_channels
        self.input_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # Track channel widths at each level for skip connections
        channel_list = [base_channels]  # running list of skip-connection channels

        # ---- Encoder ----
        self.encoder_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()

        current_channels = base_channels
        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult

            # num_res_blocks residual blocks per level
            level_blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                level_blocks.append(
                    ResidualBlock(current_channels, out_ch, time_embed_dim, num_groups)
                )
                current_channels = out_ch
                channel_list.append(current_channels)

                # Optional attention at this level
                if level in attention_resolutions:
                    level_blocks.append(AttentionBlock(current_channels, num_groups))
                else:
                    level_blocks.append(nn.Identity())

            self.encoder_blocks.append(level_blocks)

            # Downsample after each level (except the last)
            if level < len(channel_mults) - 1:
                self.downsamplers.append(Downsample(current_channels))
                # record a "cross-resolution" skip produced by the downsample operation
                # this extra entry ensures the decoder has one more skip per level than
                # there are residual blocks.  without it the bookkeeping was off and
                # channel_list would run empty, causing the IndexError observed.
                channel_list.append(current_channels)
            else:
                self.downsamplers.append(nn.Identity())  # no-op for last level

        # ---- Bottleneck ----
        self.bottleneck = nn.ModuleList([
            ResidualBlock(current_channels, current_channels, time_embed_dim, num_groups),
            AttentionBlock(current_channels, num_groups),
            ResidualBlock(current_channels, current_channels, time_embed_dim, num_groups),
        ])

        # ---- Decoder ----
        self.decoder_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()

        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult

            level_blocks = nn.ModuleList()
            # we expect one residual block *plus* one extra skip at each level.  the
            # extra skip is produced by either the initial conv (for the finest
            # resolution) or the downsample operation from the previous encoder level.
            # this mirrors the bookkeeping in the encoder above where we append an
            # additional channel width after each downsample.  as a result the decoder
            # must consume num_res_blocks + 1 skip channels per level.
            for i in range(num_res_blocks + 1):
                # Pop the matching skip connection channel width
                skip_ch = channel_list.pop()
                level_blocks.append(
                    ResidualBlock(current_channels + skip_ch, out_ch, time_embed_dim, num_groups)
                )
                current_channels = out_ch

                if level in attention_resolutions:
                    level_blocks.append(AttentionBlock(current_channels, num_groups))
                else:
                    level_blocks.append(nn.Identity())

            self.decoder_blocks.append(level_blocks)

            # Upsample before moving to coarser level (except at bottom)
            if level > 0:
                self.upsamplers.append(Upsample(current_channels))
            else:
                self.upsamplers.append(nn.Identity())

        # ---- Output head ----
        self.out_norm = nn.GroupNorm(num_groups, current_channels)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(current_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (B, 3, H, W) — noisy image (noise prediction) or interpolated
                               image (flow matching velocity prediction).
            t: (B,)          — continuous timestep in [0, T] or [0, 1].

        Returns:
            out: (B, 3, H, W) — predicted noise epsilon OR predicted velocity v.
                                Interpretation is left to the calling module.
        """
        # ---- Embed timestep ----
        t_emb = self.time_embed(t)  # (B, time_embed_dim)

        # ---- Initial conv ----
        h = self.input_conv(x)      # (B, base_channels, H, W)

        # ---- Encoder: collect skip connections ----
        skips = [h]  # first skip is from the initial conv

        for idx, (level_blocks, downsample) in enumerate(zip(self.encoder_blocks, self.downsamplers)):
            # Each level has pairs of (ResBlock, Attention/Identity)
            it = iter(level_blocks)
            for res_block, attn in zip(it, it):
                h = res_block(h, t_emb)
                h = attn(h) if not isinstance(attn, nn.Identity) else h
                skips.append(h)

            h = downsample(h)
            # mirror __init__ bookkeeping: after every downsample except the last we
            # stored an extra channel width so we need to keep a corresponding tensor
            # in the skips list.  this skip has the same number of channels as the
            # feature map *after* downsampling and will be consumed by the decoder at
            # the next coarser resolution.
            if idx < len(self.downsamplers) - 1:
                skips.append(h)

        # ---- Bottleneck ----
        h = self.bottleneck[0](h, t_emb)   # ResBlock
        h = self.bottleneck[1](h)           # Attention
        h = self.bottleneck[2](h, t_emb)   # ResBlock

        # ---- Decoder: consume skip connections in reverse ----
        for level_blocks, upsample in zip(self.decoder_blocks, self.upsamplers):
            it = iter(level_blocks)
            for res_block, attn in zip(it, it):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)   # concatenate skip
                h = res_block(h, t_emb)
                h = attn(h) if not isinstance(attn, nn.Identity) else h

            h = upsample(h)

        # ---- Output head ----
        h = self.out_act(self.out_norm(h))
        return self.out_conv(h)
