# Comparative Inference Acceleration in Generative Models

Benchmarks **DDPM → DDIM → Flow Matching** on CIFAR-10 (32×32), measuring the
trade-off between Number of Function Evaluations (NFE) and image quality (FID).

---

## Project Structure

```
.
├── unet.py            # Time-Conditioned U-Net (shared backbone)
├── diffusion.py       # DDPM training + DDPM / DDIM sampling
├── flow_matching.py   # Conditional Flow Matching training + Euler ODE sampling
├── train.py           # Main script (argparse, training loop, FID evaluation)
└── README.md
```

---

## Installation

```bash
pip install torch torchvision torchmetrics[image]
```

GPU (CUDA) is strongly recommended. The code auto-selects **CUDA → MPS → CPU**.

---

## Quick-Start

### Phase 1 — Train DDPM (stochastic SDE baseline)

```bash
python train.py --phase ddpm --epochs 100 --batch_size 128
```

Checkpoint saved to `checkpoints/ddpm_final.pt`.  
FID is computed using full 1000-step DDPM ancestral sampling.

---

### Phase 2 — DDIM (deterministic ODE, reuses DDPM weights)

No retraining. Just point to the saved checkpoint and choose a step budget:

```bash
# 50 DDIM steps
python train.py --phase ddim \
                --ddpm_ckpt checkpoints/ddpm_final.pt \
                --ddim_steps 50

# 20 DDIM steps
python train.py --phase ddim \
                --ddpm_ckpt checkpoints/ddpm_final.pt \
                --ddim_steps 20
```

---

### Phase 3 — Flow Matching (continuous vector field)

```bash
# Train a fresh U-Net for velocity prediction, evaluate at 20 Euler steps
python train.py --phase fm --epochs 100 --batch_size 128 --fm_steps 20

# Evaluate a saved FM checkpoint at 5 steps (ultra-fast)
python train.py --phase fm \
                --fm_ckpt checkpoints/fm_final.pt \
                --epochs 0 \
                --fm_steps 5
```

---

## Key Hyperparameters

| Flag              | Default | Description                                  |
|-------------------|---------|----------------------------------------------|
| `--phase`         | ddpm    | Which paradigm to run: ddpm / ddim / fm      |
| `--epochs`        | 100     | Training epochs (set 0 to skip training)     |
| `--batch_size`    | 128     | Training batch size                          |
| `--lr`            | 2e-4    | Adam learning rate                           |
| `--T`             | 1000    | DDPM diffusion timesteps                     |
| `--ddim_steps`    | 50      | DDIM sub-sequence length                     |
| `--fm_steps`      | 20      | Flow Matching Euler steps                    |
| `--fid_samples`   | 1000    | Images used for FID computation              |
| `--base_channels` | 128     | U-Net base channel width                     |

---

## Expected NFE vs FID Trade-off

| Method   | NFE  | Expected FID (rough guide) |
|----------|------|---------------------------|
| DDPM     | 1000 | ~3–5 (with long training) |
| DDIM     | 100  | ~4–7                      |
| DDIM     | 50   | ~5–9                      |
| DDIM     | 20   | ~8–15                     |
| FM       | 20   | ~4–8                      |
| FM       | 10   | ~5–10                     |
| FM       | 5    | ~7–15                     |

*Exact values depend heavily on training duration and model size.*

---

## Architecture Overview

```
Input (B,3,32,32)  +  Timestep t (B,)
         │                    │
    input_conv           SinusoidalEmbedding
         │                    │
         └──────────┬─────────┘
                    │ time embedding injected at every ResBlock
         ┌──────────▼──────────┐
         │   Encoder           │  32×32 → 16×16 → 8×8
         │   (ResBlock+Attn)   │
         ├──────────────────── │
         │   Bottleneck        │  8×8 (ResBlock+Attn+ResBlock)
         ├──────────────────── │
         │   Decoder           │  8×8 → 16×16 → 32×32
         │   (ResBlock+Attn    │  with skip connections from encoder
         │    + skip concat)   │
         └──────────┬──────────┘
                    │
               Output (B,3,32,32)
         ← epsilon (DDPM/DDIM) or velocity v (FM) →
```

The U-Net is **completely agnostic** to what its output represents — the
`GaussianDiffusion` and `FlowMatching` classes decide the interpretation.
