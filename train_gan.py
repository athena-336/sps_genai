"""Train the GAN on MNIST (28x28 grayscale digits) and save the generator weights.

    uv run python train_gan.py                # 20 epochs
    uv run python train_gan.py --epochs 5     # quicker, rougher digits

Writes app/gan_mnist.pt (used by /generate_gan) and samples/gan_samples.png
(a grid of generated digits).
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

from app.gan_model import LATENT_DIM, Discriminator, Generator
from app.image_generators import GAN_TRANSFORM, GAN_WEIGHTS, to_png_bytes

SAMPLES_PATH = Path("samples/gan_samples.png")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(loader, epochs, device, weights_path=GAN_WEIGHTS, samples_path=SAMPLES_PATH, lr=2e-4):
    G = Generator().to(device)
    D = Discriminator().to(device)
    criterion = nn.BCELoss()                     # D outputs a probability (Sigmoid)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    print(f"Generator parameters: {sum(p.numel() for p in G.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in D.parameters()):,}")

    for epoch in range(epochs):
        G.train()
        D.train()
        d_total, g_total = 0.0, 0.0
        for real, _ in loader:                   # digit labels are not used
            real = real.to(device)
            n = real.size(0)
            ones = torch.ones(n, 1, device=device)
            zeros = torch.zeros(n, 1, device=device)

            # 1) Discriminator step: real images -> 1, generated images -> 0
            fake = G(torch.randn(n, LATENT_DIM, device=device))
            loss_d = criterion(D(real), ones) + criterion(D(fake.detach()), zeros)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # 2) Generator step: make D call the generated images real (non-saturating loss)
            loss_g = criterion(D(fake), ones)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            d_total += loss_d.item()
            g_total += loss_g.item()
        print(f"epoch {epoch + 1}/{epochs}  D loss={d_total / len(loader):.4f}  G loss={g_total / len(loader):.4f}")

    weights_path = Path(weights_path)
    torch.save({k: v.cpu() for k, v in G.state_dict().items()}, weights_path)
    print(f"saved generator weights to {weights_path}")

    if samples_path is not None:
        G.eval()
        with torch.no_grad():
            samples = G(torch.randn(16, LATENT_DIM, device=device))
        samples_path = Path(samples_path)
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        samples_path.write_bytes(to_png_bytes(samples))
        print(f"saved sample grid to {samples_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}")
    dataset = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=GAN_TRANSFORM)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    train(loader, args.epochs, device)


if __name__ == "__main__":
    main()
