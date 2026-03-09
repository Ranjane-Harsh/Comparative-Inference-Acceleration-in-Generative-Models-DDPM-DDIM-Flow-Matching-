"""
train.py
--------
Main entry-point for training and evaluating all three paradigms:
    • Phase 1 – DDPM  (stochastic SDE, T=1000)
    • Phase 2 – DDIM  (deterministic ODE using DDPM weights, T=100/50/20)
    • Phase 3 – Flow Matching (continuous ODE, N=20/10/5)

Usage examples
--------------
# Train DDPM for 100 epochs then evaluate with full 1000-step sampling:
python train.py --phase ddpm --epochs 100

# Evaluate a saved DDPM checkpoint with DDIM at 50 steps:
python train.py --phase ddim --ddpm_ckpt checkpoints/ddpm_final.pt --ddim_steps 50

# Train Flow Matching for 100 epochs and evaluate at 10 ODE steps:
python train.py --phase fm --epochs 100 --fm_steps 10

# Evaluate a saved FM checkpoint:
python train.py --phase fm --fm_ckpt checkpoints/fm_final.pt --fm_steps 5 --train_epochs 0
"""

import os
import argparse
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance

# Local modules (must be in the same directory or on PYTHONPATH)
from unet import TimeConditionedUNet
from diffusion import GaussianDiffusion
from flow_matching import FlowMatching


# ===========================================================================
# 1. Argument Parsing
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    """
    Defines all command-line arguments with sensible defaults matching the TDD.
    """
    p = argparse.ArgumentParser(
        description="Comparative Inference Acceleration: DDPM / DDIM / Flow Matching"
    )

    # ---- General ----
    p.add_argument("--phase", type=str, default="ddpm",
                   choices=["ddpm", "ddim", "fm"],
                   help="Which phase to run: ddpm | ddim | fm")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducibility")
    p.add_argument("--data_root", type=str, default="./data",
                   help="Root directory for CIFAR-10 download")
    p.add_argument("--checkpoints_dir", type=str, default="./checkpoints",
                   help="Directory to save/load model checkpoints")

    # ---- Training ----
    p.add_argument("--epochs", type=int, default=100,
                   help="Number of training epochs")
    p.add_argument("--batch_size", type=int, default=128,
                   help="Training batch size")
    p.add_argument("--lr", type=float, default=2e-4,
                   help="Adam learning rate")
    p.add_argument("--num_workers", type=int, default=4,
                   help="DataLoader worker threads")
    p.add_argument("--save_every", type=int, default=10,
                   help="Save a checkpoint every N epochs")

    # ---- U-Net architecture ----
    p.add_argument("--base_channels", type=int, default=128,
                   help="Base channel width of the U-Net")
    p.add_argument("--time_embed_dim", type=int, default=256,
                   help="Dimension of time embedding MLP output")

    # ---- DDPM hyperparameters ----
    p.add_argument("--T", type=int, default=1000,
                   help="Number of DDPM diffusion timesteps")
    p.add_argument("--beta_start", type=float, default=1e-4,
                   help="Start of linear beta schedule")
    p.add_argument("--beta_end", type=float, default=0.02,
                   help="End of linear beta schedule")

    # ---- DDIM hyperparameters ----
    p.add_argument("--ddim_steps", type=int, default=50,
                   help="DDIM sampling sub-sequence length (e.g., 100, 50, 20)")
    p.add_argument("--ddpm_ckpt", type=str, default=None,
                   help="Path to a saved DDPM checkpoint (required for --phase ddim)")

    # ---- Flow Matching hyperparameters ----
    p.add_argument("--fm_steps", type=int, default=20,
                   help="Number of Euler ODE steps for Flow Matching (e.g., 20, 10, 5)")
    p.add_argument("--fm_ckpt", type=str, default=None,
                   help="Path to a saved FM checkpoint (optional; skips training if given)")

    # ---- Evaluation ----
    p.add_argument("--fid_samples", type=int, default=1000,
                   help="Number of fake + real images for FID computation")
    p.add_argument("--eval_batch_size", type=int, default=64,
                   help="Batch size when generating images for FID")
    p.add_argument("--skip_eval", action="store_true",
                   help="Skip FID evaluation (useful for quick training runs)")

    return p


# ===========================================================================
# 2. Dataset / DataLoader
# ===========================================================================

def get_cifar10_loaders(args) -> tuple:
    """
    Returns (train_loader, test_loader) for CIFAR-10.

    Images are converted to tensors and normalized to [-1, 1] as specified
    in TDD section 3.1.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),                          # [0, 1]
        transforms.Normalize((0.5, 0.5, 0.5),          # map to [-1, 1]
                             (0.5, 0.5, 0.5)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=args.data_root, train=True,  download=True, transform=transform
    )
    test_set  = torchvision.datasets.CIFAR10(
        root=args.data_root, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,      # keeps batch sizes uniform during training
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


# ===========================================================================
# 3. Model / Framework factory
# ===========================================================================

def build_unet(args) -> TimeConditionedUNet:
    """Instantiates a U-Net with the configured hyperparameters."""
    return TimeConditionedUNet(
        in_channels=3,
        base_channels=args.base_channels,
        channel_mults=(1, 2, 2),
        time_embed_dim=args.time_embed_dim,
        num_res_blocks=2,
        attention_resolutions=(2,),
        num_groups=8,
                                )


def build_diffusion_framework(args, model: TimeConditionedUNet) -> GaussianDiffusion:
    """Wraps the U-Net in a GaussianDiffusion framework."""
    return GaussianDiffusion(
        model=model,
        T=args.T,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
    )


def build_fm_framework(model: TimeConditionedUNet) -> FlowMatching:
    """Wraps the U-Net in a FlowMatching framework."""
    return FlowMatching(model=model)


# ===========================================================================
# 4. Training loop (generic — works for both DDPM and FM)
# ===========================================================================

def train(framework, train_loader, optimizer, device, epochs: int,
          save_every: int, checkpoints_dir: str, phase_name: str):
    """
    Generic training loop.

    Args:
        framework:        GaussianDiffusion or FlowMatching instance.
        train_loader:     DataLoader yielding (images, labels) batches.
        optimizer:        torch.optim optimizer.
        device:           Torch device.
        epochs:           Number of full passes over the training data.
        save_every:       Checkpoint frequency (in epochs).
        checkpoints_dir:  Where to save .pt files.
        phase_name:       String identifier for checkpoint filenames.
    """
    os.makedirs(checkpoints_dir, exist_ok=True)
    framework.train()   # put model in training mode

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        num_batches = 0

        for batch_idx, (images, _) in enumerate(train_loader):
            images = images.to(device)

            optimizer.zero_grad()

            # Both GaussianDiffusion and FlowMatching expose .training_loss(x)
            loss = framework.training_loss(images)
            loss.backward()

            # Gradient clipping helps stabilise training
            torch.nn.utils.clip_grad_norm_(framework.model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

            # Print progress every 100 batches
            if (batch_idx + 1) % 100 == 0:
                print(
                    f"[{phase_name.upper()}] "
                    f"Epoch {epoch}/{epochs} | "
                    f"Batch {batch_idx + 1}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = epoch_loss / num_batches
        print(f"[{phase_name.upper()}] Epoch {epoch}/{epochs} complete — "
              f"avg loss: {avg_loss:.4f}")

        # Save checkpoint periodically
        if epoch % save_every == 0 or epoch == epochs:
            ckpt_path = os.path.join(checkpoints_dir, f"{phase_name}_epoch{epoch}.pt")
            torch.save(framework.model.state_dict(), ckpt_path)
            print(f"  → Checkpoint saved: {ckpt_path}")

    # Always save the final model
    final_path = os.path.join(checkpoints_dir, f"{phase_name}_final.pt")
    torch.save(framework.model.state_dict(), final_path)
    print(f"[{phase_name.upper()}] Final model saved: {final_path}")


# ===========================================================================
# 5. Evaluation pipeline (FID computation)
# ===========================================================================

@torch.no_grad()
def evaluate_fid(
    framework,
    test_loader: DataLoader,
    device: torch.device,
    fid_samples: int,
    eval_batch_size: int,
    phase: str,
    ddim_steps: int = 50,
    fm_steps: int = 20,
) -> float:
    """
    Computes the FID score between generated and real CIFAR-10 images.

    Pipeline (TDD section 4 / Evaluation Pipeline):
        1. Generate M fake images using the appropriate sampler.
        2. Collect M real images from the test DataLoader.
        3. Un-normalize from [-1, 1] to [0, 255] uint8.
        4. Feed both sets to FrechetInceptionDistance.
        5. Return the FID score.

    Args:
        framework:      GaussianDiffusion or FlowMatching framework (in eval mode).
        test_loader:    DataLoader for real CIFAR-10 images.
        device:         Torch device.
        fid_samples:    Total number of images to use for FID (M).
        eval_batch_size: Images generated per forward pass.
        phase:          One of 'ddpm', 'ddim', 'fm'.
        ddim_steps:     DDIM sub-sequence length.
        fm_steps:       Number of Euler steps for Flow Matching.
    Returns:
        fid_value: FID score (lower = better quality / diversity match).
    """

    print(f"\n[EVAL] Computing FID with {fid_samples} samples ({phase.upper()})...")

    # Initialise FID metric (feature_layer=2048 uses InceptionV3's pool layer)
    fid_metric = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

    # Helper: convert [-1, 1] float tensor → [0, 255] uint8 tensor
    def to_uint8(t: torch.Tensor) -> torch.Tensor:
        """Un-normalizes image tensor from [-1,1] to uint8 [0,255]."""
        t = (t.clamp(-1.0, 1.0) + 1.0) / 2.0   # → [0, 1]
        t = (t * 255.0).to(torch.uint8)           # → [0, 255]
        return t

    framework.eval()  # ensure batchnorm / dropout in eval mode

    # ------------------------------------------------------------------
    # 5a. Generate fake images in batches
    # ------------------------------------------------------------------
    num_generated = 0
    while num_generated < fid_samples:
        current_batch = min(eval_batch_size, fid_samples - num_generated)

        # Select sampler based on phase
        if phase == "ddpm":
            fake = framework.ddpm_sample(current_batch, device)
        elif phase == "ddim":
            fake = framework.ddim_sample(current_batch, device, num_steps=ddim_steps)
        elif phase == "fm":
            fake = framework.sample(current_batch, device, num_steps=fm_steps)
        else:
            raise ValueError(f"Unknown phase: {phase}")

        fake_uint8 = to_uint8(fake)  # (B, 3, 32, 32) uint8
        fid_metric.update(fake_uint8, real=False)
        num_generated += current_batch
        print(f"  Generated {num_generated}/{fid_samples} fake images...")

    # ------------------------------------------------------------------
    # 5b. Collect real images from the test DataLoader
    # ------------------------------------------------------------------
    num_real = 0
    for real_images, _ in test_loader:
        if num_real >= fid_samples:
            break
        real_images = real_images.to(device)
        real_uint8  = to_uint8(real_images)
        fid_metric.update(real_uint8, real=True)
        num_real += real_images.shape[0]

    # ------------------------------------------------------------------
    # 5c. Compute and return FID
    # ------------------------------------------------------------------
    fid_value = fid_metric.compute().item()
    print(f"[EVAL] FID ({phase.upper()}, steps={ddim_steps if phase=='ddim' else fm_steps}): "
          f"{fid_value:.4f}\n")
    return fid_value


# ===========================================================================
# 6. Phase runners
# ===========================================================================

def run_ddpm(args, device, train_loader, test_loader):
    """
    Phase 1: Train a U-Net for DDPM noise prediction, then evaluate with full
    1000-step ancestral sampling.
    """
    print("=" * 60)
    print("PHASE 1: DDPM (Stochastic SDE baseline, T=1000)")
    print("=" * 60)

    model     = build_unet(args).to(device)
    diffusion = build_diffusion_framework(args, model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Optional: load from checkpoint to resume training ----
    if args.ddpm_ckpt and os.path.isfile(args.ddpm_ckpt):
        print(f"Loading DDPM weights from: {args.ddpm_ckpt}")
        model.load_state_dict(torch.load(args.ddpm_ckpt, map_location=device))

    # ---- Training ----
    if args.epochs > 0:
        train(
            framework=diffusion,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epochs=args.epochs,
            save_every=args.save_every,
            checkpoints_dir=args.checkpoints_dir,
            phase_name="ddpm",
        )

    # ---- Evaluation ----
    if not args.skip_eval:
        fid = evaluate_fid(
            framework=diffusion,
            test_loader=test_loader,
            device=device,
            fid_samples=args.fid_samples,
            eval_batch_size=args.eval_batch_size,
            phase="ddpm",
            ddim_steps=args.ddim_steps,
            fm_steps=args.fm_steps,
        )
        print(f"[DDPM] Final FID: {fid:.4f}")


def run_ddim(args, device, train_loader, test_loader):
    """
    Phase 2: Load DDPM weights (no retraining!) and evaluate with
    deterministic DDIM sampling at multiple NFE budgets.
    """
    print("=" * 60)
    print("PHASE 2: DDIM (Deterministic ODE, reusing DDPM weights)")
    print("=" * 60)

    if args.ddpm_ckpt is None:
        raise ValueError(
            "--ddpm_ckpt must be specified for phase 'ddim'. "
            "Train DDPM first with --phase ddpm, then point --ddpm_ckpt to the saved file."
        )

    model     = build_unet(args).to(device)
    diffusion = build_diffusion_framework(args, model).to(device)

    # Load DDPM weights — no additional training needed
    print(f"Loading DDPM weights from: {args.ddpm_ckpt}")
    model.load_state_dict(torch.load(args.ddpm_ckpt, map_location=device))

    # ---- Evaluate across multiple step budgets ----
    ddim_step_configs = [args.ddim_steps]  # user-specified; or sweep over [100, 50, 20]
    results = {}

    for steps in ddim_step_configs:
        if not args.skip_eval:
            fid = evaluate_fid(
                framework=diffusion,
                test_loader=test_loader,
                device=device,
                fid_samples=args.fid_samples,
                eval_batch_size=args.eval_batch_size,
                phase="ddim",
                ddim_steps=steps,
            )
            results[steps] = fid
            print(f"[DDIM] Steps={steps} → FID: {fid:.4f}")

    if results:
        print("\n[DDIM] Summary:")
        for s, f in results.items():
            print(f"  Steps={s:4d} → FID={f:.4f}")


def run_fm(args, device, train_loader, test_loader):
    """
    Phase 3: Train a new U-Net for velocity prediction (Flow Matching),
    then evaluate with Euler ODE sampling at multiple step budgets.
    """
    print("=" * 60)
    print("PHASE 3: Flow Matching (Continuous ODE)")
    print("=" * 60)

    model     = build_unet(args).to(device)
    fm_module = build_fm_framework(model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Optional: load from checkpoint ----
    if args.fm_ckpt and os.path.isfile(args.fm_ckpt):
        print(f"Loading FM weights from: {args.fm_ckpt}")
        model.load_state_dict(torch.load(args.fm_ckpt, map_location=device))

    # ---- Training (skip if checkpoint provided and epochs=0) ----
    if args.epochs > 0:
        train(
            framework=fm_module,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epochs=args.epochs,
            save_every=args.save_every,
            checkpoints_dir=args.checkpoints_dir,
            phase_name="fm",
        )

    # ---- Evaluate across multiple step budgets ----
    fm_step_configs = [args.fm_steps]  # user-specified; or sweep over [20, 10, 5]
    results = {}

    for steps in fm_step_configs:
        if not args.skip_eval:
            fid = evaluate_fid(
                framework=fm_module,
                test_loader=test_loader,
                device=device,
                fid_samples=args.fid_samples,
                eval_batch_size=args.eval_batch_size,
                phase="fm",
                fm_steps=steps,
            )
            results[steps] = fid
            print(f"[FM] Steps={steps} → FID: {fid:.4f}")

    if results:
        print("\n[FM] Summary:")
        for s, f in results.items():
            print(f"  Steps={s:3d} → FID={f:.4f}")


# ===========================================================================
# 7. Main entry-point
# ===========================================================================

def main():
    parser = build_parser()
    args   = parser.parse_args()

    # ---- Reproducibility ----
    torch.manual_seed(args.seed)

    # ---- Device selection: CUDA > MPS > CPU ----
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # ---- Data ----
    train_loader, test_loader = get_cifar10_loaders(args)

    # ---- Dispatch to the appropriate phase ----
    if args.phase == "ddpm":
        run_ddpm(args, device, train_loader, test_loader)
    elif args.phase == "ddim":
        run_ddim(args, device, train_loader, test_loader)
    elif args.phase == "fm":
        run_fm(args, device, train_loader, test_loader)
    else:
        raise ValueError(f"Unknown phase: {args.phase}")


if __name__ == "__main__":
    main()
