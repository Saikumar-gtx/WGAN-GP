# ─────────────────────────────────────────────────────────────────────────────
# model.py — Generator and Critic networks for WGAN-GP
# ─────────────────────────────────────────────────────────────────────────────
#
# Architecture summary:
#
#   Generator:  z(128) → Linear → Reshape(256, S, S)  where S = img_size//16
#               → ConvTranspose ×4 → Image(C, img_size, img_size)
#               Activations: ReLU + BatchNorm (except final layer: Tanh)
#
#   Critic:     Image(C, img_size, img_size) → Conv ×4 → Linear → scalar score
#               Activations: LeakyReLU (NO BatchNorm, NO Sigmoid)
#
#   For IMAGE_SIZE=32: S=2, Critic FC = 512*2*2 = 2048
#   For IMAGE_SIZE=64: S=4, Critic FC = 512*4*4 = 8192
#
# Key WGAN-GP rules enforced here:
#   ✓ Critic outputs an unbounded real number (no Sigmoid)
#   ✓ No BatchNorm in the Critic (would corrupt gradient penalty)
#   ✓ Generator uses BatchNorm for stable training
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Maps a latent noise vector z to a fake image.

    Input:  z of shape (batch, latent_dim)
    Output: image of shape (batch, channels, IMAGE_SIZE, IMAGE_SIZE) in [-1, 1]
    """

    def __init__(self, latent_dim: int, channels: int, img_size: int = 64):
        super().__init__()

        # Starting spatial size: img_size / 2^4 = 4  (for img_size=64)
        self.start = img_size // 16

        # Project noise vector to a 3-D feature map
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * self.start * self.start),
            nn.ReLU(inplace=True),
        )

        # Upsample 4×4 → 8×8 → 16×16 → 32×32 → 64×64
        self.deconv = nn.Sequential(
            # 4×4 → 8×8
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 8×8 → 16×16
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 16×16 → 32×32
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # 32×32 → 64×64  (no BatchNorm on the output layer)
            nn.ConvTranspose2d(32, channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),  # outputs in [-1, 1], matching normalised real images
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.fc(z)
        out = out.view(out.size(0), 256, self.start, self.start)
        return self.deconv(out)


class Critic(nn.Module):
    """
    Scores how 'real' an image looks (higher = more real).

    Input:  image of shape (batch, channels, IMAGE_SIZE, IMAGE_SIZE)
    Output: scalar score of shape (batch, 1)  — NO Sigmoid, NO BatchNorm
    """

    def __init__(self, channels: int, img_size: int = 64):
        super().__init__()

        # After 4 strided-conv layers (stride=2 each), spatial size = img_size // 16
        # e.g. img_size=32 → 2×2,  img_size=64 → 4×4
        self.final_size = img_size // 16

        self.conv = nn.Sequential(
            # img_size → img_size/2
            nn.Conv2d(channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # img_size/2 → img_size/4
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # img_size/4 → img_size/8
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # img_size/8 → img_size/16
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Flatten and produce a single score — size computed dynamically
        self.fc = nn.Linear(512 * self.final_size * self.final_size, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        out = self.conv(img)
        out = out.view(out.size(0), -1)
        return self.fc(out)
