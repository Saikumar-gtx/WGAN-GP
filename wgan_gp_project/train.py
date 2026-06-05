# ─────────────────────────────────────────────────────────────────────────────
# train.py — WGAN-GP Training Script
# ─────────────────────────────────────────────────────────────────────────────
#
# Run: python train.py
#
# What happens each iteration:
#   1. Train Critic N_CRITIC (=5) times:
#        critic_loss = E[C(fake)] - E[C(real)] + λ * GradientPenalty
#   2. Train Generator once:
#        gen_loss = -E[C(G(z))]
#
# Outputs:
#   outputs/epoch_XXX.png   — grid of generated images
#   outputs/loss_curves.png — critic & generator loss over time
#   checkpoints/*.pt        — saved model weights
# ─────────────────────────────────────────────────────────────────────────────

import os
import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all OS)
import matplotlib.pyplot as plt
from tqdm import tqdm

import config
from model import Generator, Critic


# ─────────────────────────────────────────────────────────────────────────────
# Gradient Penalty
# ─────────────────────────────────────────────────────────────────────────────

def compute_gradient_penalty(critic, real_imgs, fake_imgs, device):
    """
    WGAN-GP gradient penalty.

    Penalises the critic when ||∇C(x̂)||₂ ≠ 1, where
    x̂ = ε·real + (1-ε)·fake  with ε ~ Uniform[0,1].

    Returns a scalar penalty value.
    """
    batch_size = real_imgs.size(0)

    # Random interpolation coefficient — one per sample in the batch
    epsilon = torch.rand(batch_size, 1, 1, 1, device=device)

    # Interpolated samples (on the straight line between real and fake)
    x_hat = (epsilon * real_imgs + (1.0 - epsilon) * fake_imgs).requires_grad_(True)

    # Critic score on interpolated samples
    critic_x_hat = critic(x_hat)

    # Gradient of critic output w.r.t. the interpolated input
    gradients = torch.autograd.grad(
        outputs=critic_x_hat,
        inputs=x_hat,
        grad_outputs=torch.ones_like(critic_x_hat),
        create_graph=True,    # needed so penalty can be backpropagated
        retain_graph=True,
        only_inputs=True,
    )[0]

    # Flatten each sample's gradient, compute L2 norm
    gradients = gradients.view(batch_size, -1)
    grad_norm = gradients.norm(2, dim=1)

    # Penalty: squared deviation of gradient norm from 1
    gp = ((grad_norm - 1.0) ** 2).mean()
    return gp


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Loading
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloader():
    """Returns a DataLoader for MNIST or CIFAR-10, normalised to [-1, 1]."""

    if config.DATASET == "MNIST":
        transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),        # → [-1, 1]
        ])
        dataset = torchvision.datasets.MNIST(
            root=config.DATA_DIR, train=True, download=True, transform=transform
        )

    elif config.DATASET == "CIFAR10":
        transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # → [-1, 1]
        ])
        dataset = torchvision.datasets.CIFAR10(
            root=config.DATA_DIR, train=True, download=True, transform=transform
        )

    else:
        raise ValueError(f"Unknown DATASET in config: '{config.DATASET}'. Choose 'MNIST' or 'CIFAR10'.")

    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,     # 0 avoids multiprocessing issues on Windows
        drop_last=True,    # keeps batch size constant throughout training
    )


# ─────────────────────────────────────────────────────────────────────────────
# Image Saving
# ─────────────────────────────────────────────────────────────────────────────

def save_sample_images(generator, fixed_noise, epoch, device):
    """Generate 64 images from the fixed noise seed and save as a grid."""
    generator.eval()
    with torch.no_grad():
        fake = generator(fixed_noise)
    generator.train()

    # Rescale from [-1, 1] to [0, 1] for display
    fake = (fake + 1.0) / 2.0

    grid = torchvision.utils.make_grid(fake, nrow=8, normalize=False, padding=2)
    grid_np = grid.cpu().permute(1, 2, 0).numpy()

    plt.figure(figsize=(8, 8))
    if config.CHANNELS == 1:
        plt.imshow(grid_np[:, :, 0], cmap="gray")
    else:
        plt.imshow(grid_np.clip(0, 1))
    plt.axis("off")
    plt.title(f"Generated Images — Epoch {epoch}", fontsize=14)
    plt.tight_layout()

    path = os.path.join(config.OUTPUT_DIR, f"epoch_{epoch:03d}.png")
    plt.savefig(path, dpi=100)
    plt.close()
    return path


def save_loss_plot(critic_losses, gen_losses):
    """Plot and save the critic and generator loss curves."""
    plt.figure(figsize=(10, 5))
    plt.plot(critic_losses, label="Critic Loss", color="steelblue")
    plt.plot(gen_losses,    label="Generator Loss", color="darkorange")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("WGAN-GP Training Loss Curves")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(config.OUTPUT_DIR, "loss_curves.png")
    plt.savefig(path, dpi=100)
    plt.close()
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train():
    # ── Setup ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  WGAN-GP Training")
    print(f"{'='*60}")
    print(f"  Dataset     : {config.DATASET}")
    print(f"  Device      : {device}")
    print(f"  Image size  : {config.IMAGE_SIZE}×{config.IMAGE_SIZE}  ({config.CHANNELS} channel(s))")
    print(f"  Latent dim  : {config.LATENT_DIM}")
    print(f"  Batch size  : {config.BATCH_SIZE}")
    print(f"  Epochs      : {config.NUM_EPOCHS}")
    print(f"  LR          : {config.LEARNING_RATE}  (β1={config.BETA1}, β2={config.BETA2})")
    print(f"  λ (GP)      : {config.LAMBDA_GP}")
    print(f"  N critic    : {config.N_CRITIC}")
    print(f"{'='*60}\n")

    os.makedirs(config.OUTPUT_DIR,     exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # ── Models ─────────────────────────────────────────────────────────────
    G = Generator(config.LATENT_DIM, config.CHANNELS, config.IMAGE_SIZE).to(device)
    C = Critic   (config.CHANNELS,   config.IMAGE_SIZE).to(device)

    # ── Optimisers — Adam with β1=0 as recommended for WGAN-GP ────────────
    opt_G = optim.Adam(G.parameters(), lr=config.LEARNING_RATE, betas=(config.BETA1, config.BETA2))
    opt_C = optim.Adam(C.parameters(), lr=config.LEARNING_RATE, betas=(config.BETA1, config.BETA2))

    # ── Data ───────────────────────────────────────────────────────────────
    dataloader = get_dataloader()

    # Fixed latent vectors → used to visualise the same "faces" every epoch
    fixed_noise = torch.randn(64, config.LATENT_DIM, device=device)

    critic_losses = []
    gen_losses    = []

    # ── Epoch Loop ─────────────────────────────────────────────────────────
    for epoch in range(1, config.NUM_EPOCHS + 1):

        total_c_loss = 0.0
        total_g_loss = 0.0
        num_batches  = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch:>3}/{config.NUM_EPOCHS}", leave=False)

        for real_imgs, _ in pbar:
            real_imgs  = real_imgs.to(device)
            batch_size = real_imgs.size(0)

            # ── Step 1: Train Critic N_CRITIC times ───────────────────────
            for _ in range(config.N_CRITIC):
                # Sample fresh noise and generate fake images
                noise     = torch.randn(batch_size, config.LATENT_DIM, device=device)
                fake_imgs = G(noise).detach()   # detach: no grad flows into G here

                # Scores from the critic
                score_real = C(real_imgs)
                score_fake = C(fake_imgs)

                # Gradient penalty on interpolated samples
                gp = compute_gradient_penalty(C, real_imgs.detach(), fake_imgs.detach(), device)

                # Critic loss:  minimise E[C(fake)] - E[C(real)] + λ·GP
                # (minimising this maximises the Wasserstein distance estimate)
                c_loss = score_fake.mean() - score_real.mean() + config.LAMBDA_GP * gp

                opt_C.zero_grad()
                c_loss.backward()
                opt_C.step()

            # ── Step 2: Train Generator once ──────────────────────────────
            noise     = torch.randn(batch_size, config.LATENT_DIM, device=device)
            fake_imgs = G(noise)

            # Generator loss:  minimise -E[C(G(z))]  (fool the critic)
            g_loss = -C(fake_imgs).mean()

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            # ── Bookkeeping ───────────────────────────────────────────────
            total_c_loss += c_loss.item()
            total_g_loss += g_loss.item()
            num_batches  += 1

            pbar.set_postfix({
                "C": f"{c_loss.item():+.3f}",
                "G": f"{g_loss.item():+.3f}",
            })

        avg_c = total_c_loss / num_batches
        avg_g = total_g_loss / num_batches
        critic_losses.append(avg_c)
        gen_losses.append(avg_g)

        print(f"Epoch {epoch:>3}/{config.NUM_EPOCHS}  |  "
              f"Critic Loss: {avg_c:+.4f}  |  Gen Loss: {avg_g:+.4f}")

        # ── Save generated images ─────────────────────────────────────────
        if epoch % config.SAVE_INTERVAL == 0 or epoch == 1:
            img_path = save_sample_images(G, fixed_noise, epoch, device)
            print(f"             →  Saved image grid : {img_path}")

        # ── Save checkpoint ───────────────────────────────────────────────
        if epoch % config.CHECKPOINT_INTERVAL == 0:
            ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"checkpoint_epoch_{epoch:03d}.pt")
            torch.save({
                "epoch":           epoch,
                "generator":       G.state_dict(),
                "critic":          C.state_dict(),
                "opt_G":           opt_G.state_dict(),
                "opt_C":           opt_C.state_dict(),
                "critic_losses":   critic_losses,
                "gen_losses":      gen_losses,
            }, ckpt_path)
            print(f"             →  Saved checkpoint  : {ckpt_path}")

    # ── Final outputs ──────────────────────────────────────────────────────
    loss_path = save_loss_plot(critic_losses, gen_losses)
    print(f"\nLoss curves saved → {loss_path}")

    # Save final model weights (generator only — all you need for inference)
    final_path = os.path.join(config.CHECKPOINT_DIR, "generator_final.pt")
    torch.save(G.state_dict(), final_path)
    print(f"Final generator  → {final_path}")
    print("\nTraining complete!")


if __name__ == "__main__":
    train()
