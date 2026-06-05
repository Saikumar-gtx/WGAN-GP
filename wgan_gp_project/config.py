# ─────────────────────────────────────────────────────────────────────────────
# config.py — WGAN-GP Hyperparameters and Settings
# ─────────────────────────────────────────────────────────────────────────────

# ── Dataset ──────────────────────────────────────────────────────────────────
# Change DATASET to "CIFAR10" for colour images (3 channels)
# Keep "MNIST" for grayscale digits (1 channel) — faster to train
DATASET     = "MNIST"      # "MNIST" or "CIFAR10"
IMAGE_SIZE  = 32           # 32 is plenty for MNIST; change to 64 for better CIFAR-10 quality
CHANNELS    = 1            # 1 for MNIST, 3 for CIFAR10

# ── Training ─────────────────────────────────────────────────────────────────
NUM_EPOCHS  = 10
BATCH_SIZE  = 64
LATENT_DIM  = 128          # Dimension of the noise vector z ~ N(0, I)

# ── WGAN-GP Specific ─────────────────────────────────────────────────────────
LEARNING_RATE = 1e-4       # Same LR for both Generator and Critic
BETA1       = 0.0          # Adam β1 = 0 (no momentum — stabilises WGAN-GP)
BETA2       = 0.9          # Adam β2
LAMBDA_GP   = 10           # Gradient penalty weight (λ), as in original paper
N_CRITIC    = 3            # Critic updates per single Generator update (5 in paper; 3 is faster with minimal quality loss)

# ── Logging & Saving ─────────────────────────────────────────────────────────
SAVE_INTERVAL       = 1    # Save a sample image grid every N epochs
CHECKPOINT_INTERVAL = 10   # Save model weights every N epochs

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR        = "data"
OUTPUT_DIR      = "outputs"
CHECKPOINT_DIR  = "checkpoints"
