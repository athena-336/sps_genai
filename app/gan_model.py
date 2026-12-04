"""A small convolutional GAN for MNIST digits (Assignment 3, Parts 1 and 2).

Architecture (exactly as specified in the assignment). Images are 1x28x28, scaled to [-1, 1].

Generator       noise (B, 100)
                -> Linear to 7*7*128, reshape to (B, 128, 7, 7)
                -> ConvTranspose2d 128 -> 64, k=4, s=2, p=1   (7x7   -> 14x14), BatchNorm2d, ReLU
                -> ConvTranspose2d  64 ->  1, k=4, s=2, p=1   (14x14 -> 28x28), Tanh

Discriminator   image (B, 1, 28, 28)
                -> Conv2d  1 ->  64, k=4, s=2, p=1   (28x28 -> 14x14), LeakyReLU(0.2)
                -> Conv2d 64 -> 128, k=4, s=2, p=1   (14x14 -> 7x7),   BatchNorm2d, LeakyReLU(0.2)
                -> Flatten, Linear to 1, Sigmoid     (probability that the image is real)
"""
import torch
import torch.nn as nn

LATENT_DIM = 100


class Generator(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc = nn.Linear(latent_dim, 7 * 7 * 128)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 7x7 -> 14x14
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),    # 14x14 -> 28x28
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, 128, 7, 7)
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),             # 28x28 -> 14x14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),           # 14x14 -> 7x7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(7 * 7 * 128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
