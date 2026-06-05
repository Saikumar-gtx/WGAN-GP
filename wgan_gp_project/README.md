# WGAN-GP Implementation in PyTorch

**Wasserstein GAN with Gradient Penalty** — a clean, beginner-friendly implementation
that matches the theoretical report.

---

## What is WGAN-GP?

Standard GANs suffer from **mode collapse** and **training instability** because they minimise
the Jensen–Shannon divergence, which gives zero gradient when real and fake distributions don't overlap.

**WGAN** replaces the JS divergence with the **Wasserstein-1 (Earth Mover's) distance**, which
always provides a meaningful gradient signal. The critic must be 1-Lipschitz; WGAN-GP enforces
this via a **gradient penalty** instead of the brittle weight clipping of vanilla WGAN.

### Key differences from a standard GAN

| Property | Standard GAN | WGAN-GP |
|---|---|---|
| Discriminator output | Probability (Sigmoid) | Unbounded score (no Sigmoid) |
| Loss | Binary cross-entropy | Wasserstein distance |
| Lipschitz constraint | None | Gradient penalty |
| BatchNorm in critic | Yes | **No** |
| Critic updates per G update | 1 | **5** |
| Optimiser β₁ | 0.9 | **0.0** |

### Loss functions

**Critic loss** (minimised):
```
L_C = E[C(fake)] - E[C(real)] + λ · E[(‖∇C(x̂)‖₂ - 1)²]
```

**Generator loss** (minimised):
```
L_G = -E[C(G(z))]
```

where `x̂ = ε·real + (1-ε)·fake`, `ε ~ Uniform[0,1]`, and `λ = 10`.

---

## Project Structure

```
wgan_gp_project/
├── config.py        ← All hyperparameters in one place
├── model.py         ← Generator and Critic network definitions
├── train.py         ← Full training loop
├── generate.py      ← Generate images from a saved checkpoint
├── requirements.txt ← Python dependencies
├── data/            ← Dataset downloaded here automatically
├── outputs/         ← Generated image grids saved here
└── checkpoints/     ← Model weights saved here
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Choose your dataset

Open `config.py` and set:

```python
DATASET  = "MNIST"    # grayscale digits — trains fast (~30 min on CPU)
CHANNELS = 1

# OR

DATASET  = "CIFAR10"  # colour images — better visuals, slower
CHANNELS = 3
```

### 3. Train the model

```bash
python train.py
```

The dataset downloads automatically on first run.

### 4. Generate images after training

```bash
python generate.py                 # uses the latest checkpoint automatically
python generate.py --num 128       # generate 128 images
```

---

## Expected Output

During training you will see:

```
Epoch   1/50  |  Critic Loss: -12.3456  |  Gen Loss: -3.2100
             →  Saved image grid : outputs/epoch_001.png
Epoch   5/50  |  Critic Loss:  -8.7654  |  Gen Loss: -2.8900
             →  Saved image grid : outputs/epoch_005.png
...
```

**In `outputs/`:**
- `epoch_001.png`, `epoch_005.png`, … — 8×8 grid of generated images per save interval
- `loss_curves.png` — critic and generator losses over all epochs

**In `checkpoints/`:**
- `checkpoint_epoch_010.pt`, … — full training state (resume-able)
- `generator_final.pt` — final generator weights (use with `generate.py`)

### What good training looks like

- Critic loss starts large and negative, then gradually decreases toward a smaller negative value
- Generator loss becomes more negative over time (critic assigns higher scores to fakes)
- Generated images progress from random noise → recognisable shapes → sharp digits/objects

---

## Hyperparameters (config.py)

| Parameter | Value | Why |
|---|---|---|
| `LEARNING_RATE` | 1e-4 | From original WGAN-GP paper |
| `BATCH_SIZE` | 64 | Balances speed and gradient quality |
| `LATENT_DIM` | 128 | Enough capacity for MNIST/CIFAR-10 |
| `N_CRITIC` | 5 | Critic must be well-trained before each G update |
| `LAMBDA_GP` | 10 | Gradient penalty weight (paper default) |
| `BETA1` | 0.0 | Disables Adam momentum — stabilises WGAN-GP |
| `BETA2` | 0.9 | Standard Adam second moment |
| `NUM_EPOCHS` | 50 | Good results; increase for sharper images |

---

## References

- Arjovsky, Chintala & Bottou (2017). *Wasserstein GAN.* arXiv:1701.07875
- Gulrajani et al. (2017). *Improved Training of Wasserstein GANs.* NeurIPS 2017.
- Liu et al. (2015). *Deep Learning Face Attributes in the Wild (CelebA).* ICCV 2015.
