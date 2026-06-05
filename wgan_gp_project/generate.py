# ─────────────────────────────────────────────────────────────────────────────
# generate.py — Generate images from a trained WGAN-GP generator
# ─────────────────────────────────────────────────────────────────────────────
#
# Usage (after training):
#   python generate.py                          # uses latest checkpoint
#   python generate.py --checkpoint checkpoints/generator_final.pt
#   python generate.py --num 128               # generate 128 images
#
# Output: outputs/generated_final.png
# ─────────────────────────────────────────────────────────────────────────────

import os
import glob
import argparse
import torch
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from model import Generator


def find_latest_checkpoint():
    """Return path to the most recently saved checkpoint, or None."""
    # Prefer the dedicated final generator file
    final = os.path.join(config.CHECKPOINT_DIR, "generator_final.pt")
    if os.path.exists(final):
        return final, "final"

    # Fall back to any epoch checkpoint
    pattern = os.path.join(config.CHECKPOINT_DIR, "checkpoint_epoch_*.pt")
    ckpts = sorted(glob.glob(pattern))
    if ckpts:
        return ckpts[-1], "epoch"

    return None, None


def generate_images(checkpoint_path: str, is_final: bool, num_images: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device    : {device}")
    print(f"Checkpoint: {checkpoint_path}")

    # Load generator
    G = Generator(config.LATENT_DIM, config.CHANNELS, config.IMAGE_SIZE).to(device)

    if is_final:
        # generator_final.pt stores only the state_dict
        G.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        # checkpoint_epoch_XXX.pt stores a dict with 'generator' key
        ckpt = torch.load(checkpoint_path, map_location=device)
        G.load_state_dict(ckpt["generator"])
        print(f"Epoch     : {ckpt.get('epoch', '?')}")

    G.eval()

    # ── Generate ──────────────────────────────────────────────────────────
    with torch.no_grad():
        noise = torch.randn(num_images, config.LATENT_DIM, device=device)
        images = G(noise)

    # Rescale from [-1, 1] to [0, 1]
    images = (images + 1.0) / 2.0

    # ── Save grid ─────────────────────────────────────────────────────────
    nrow = min(8, num_images)
    grid = torchvision.utils.make_grid(images, nrow=nrow, normalize=False, padding=2)
    grid_np = grid.cpu().permute(1, 2, 0).numpy()

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(config.OUTPUT_DIR, "generated_final.png")

    plt.figure(figsize=(10, 10))
    if config.CHANNELS == 1:
        plt.imshow(grid_np[:, :, 0], cmap="gray")
    else:
        plt.imshow(grid_np.clip(0, 1))
    plt.axis("off")
    plt.title(f"WGAN-GP Generated Samples ({num_images} images)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"Saved     : {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images from trained WGAN-GP")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint file (default: latest)")
    parser.add_argument("--num", type=int, default=64,
                        help="Number of images to generate (default: 64)")
    args = parser.parse_args()

    if args.checkpoint:
        # User supplied an explicit path
        is_final = args.checkpoint.endswith("generator_final.pt")
        generate_images(args.checkpoint, is_final=is_final, num_images=args.num)
    else:
        path, kind = find_latest_checkpoint()
        if path is None:
            print("No checkpoint found. Train the model first:")
            print("  python train.py")
        else:
            generate_images(path, is_final=(kind == "final"), num_images=args.num)
