"""Project 07 (Part 1) - Diffusion Model from Scratch (DDPM on 2D "two moons")
===========================================================================
Covers:
  - forward diffusion process (adding noise with a schedule)
  - noise schedule: beta, alpha, alpha_bar
  - sinusoidal time embedding
  - MLP noise predictor: input (x_t, t) -> predicted noise eps
  - training loss: MSE(predicted_noise, true_noise)
  - reverse diffusion sampling (denoise loop)
  - visualization of real / noised / generated data

This is an unconditional diffusion model on 2D points, so it trains in seconds on CPU.
Real image diffusion models (Stable Diffusion) use the same idea with a U-Net on images
(or latents).

Run: python diffusion_from_scratch.py --steps 1500
Output: outputs/diffusion_demo.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import make_moons

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"

# ------------------------------------------------------------
# 1. DATA: two interleaving half-circles
# ------------------------------------------------------------
def make_data(n_samples=2000, seed=0):
    X, _ = make_moons(n_samples=n_samples, noise=0.06, random_state=seed)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)   # standardize
    X = X * 0.9                                          # scale into roughly [-2, 2]
    return torch.tensor(X, dtype=torch.float32)


# ------------------------------------------------------------
# 2. NOISE SCHEDULE (forward diffusion)
# ------------------------------------------------------------
T = 100                                        # number of diffusion steps
betas = torch.linspace(1e-4, 0.02, T)          # variance of noise added at each step
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)      # alpha_bar_t = product of alphas up to t


def q_sample(x0, t, noise):
    """Forward process: add noise to clean data x0 at timestep t (closed form)."""
    ab = alpha_bars[t][:, None]                # (B, 1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


# ------------------------------------------------------------
# 3. MODEL: time embedding + MLP noise predictor
# ------------------------------------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    """Turn integer timestep t into a smooth vector (so the net knows 'how noisy')."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -np.log(10000.0) * torch.arange(half, dtype=torch.float32) / half
        )
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class NoisePredictor(nn.Module):
    """Predicts the noise eps that was added to x0 to get x_t."""

    def __init__(self, data_dim=2, hidden=128, time_dim=32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
        )
        self.net = nn.Sequential(
            nn.Linear(data_dim + hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x, t):
        temb = self.time_mlp(t)                         # (B, hidden)
        h = torch.cat([x, temb], dim=-1)                # (B, data_dim + hidden)
        return self.net(h)                              # (B, data_dim) predicted noise


# ------------------------------------------------------------
# 4. TRAINING
# ------------------------------------------------------------
def train(steps=1500, batch_size=128, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    data = make_data()
    model = NoisePredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"Training diffusion model: {steps} steps, batch_size={batch_size}, T={T}")
    for step in range(steps):
        idx = torch.randint(0, data.shape[0], (batch_size,))
        x0 = data[idx]                                  # clean points
        t = torch.randint(0, T, (batch_size,))          # random timestep for each sample
        noise = torch.randn_like(x0)                    # true noise
        xt = q_sample(x0, t, noise)                     # noised points
        noise_pred = model(xt, t)                       # model tries to recover the noise
        loss = F.mse_loss(noise_pred, noise)            # simple MSE objective

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 200 == 0 or step == steps - 1:
            print(f"step {step:4d} | noise-prediction MSE loss: {loss.item():.4f}")
    return model, data


# ------------------------------------------------------------
# 5. SAMPLING (reverse diffusion)
# ------------------------------------------------------------
@torch.no_grad()
def sample(model, n=1500, seed=0):
    """Start from pure Gaussian noise and denoise step by step T-1 -> 0."""
    torch.manual_seed(seed)
    x = torch.randn(n, 2)                               # x_T ~ N(0, I)
    for t in reversed(range(T)):
        t_batch = torch.full((n,), t, dtype=torch.long)
        eps = model(x, t_batch)                         # predicted noise
        ab = alpha_bars[t]
        a = alphas[t]
        b = betas[t]
        # posterior mean of x_{t-1} given x_t and predicted noise
        mean = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
        if t > 0:
            ab_prev = alpha_bars[t - 1]
            var = b * (1 - ab_prev) / (1 - ab)          # posterior variance
            x = mean + var.sqrt() * torch.randn_like(x)
        else:
            x = mean                                    # last step: no noise added
    return x


# ------------------------------------------------------------
# 6. VISUALIZE
# ------------------------------------------------------------
def plot_results(model, data, extras=None):
    OUT_DIR.mkdir(exist_ok=True)
    torch.manual_seed(1)
    # noised versions for visualization
    t70 = torch.full((data.shape[0],), 70, dtype=torch.long)
    x70 = q_sample(data, t70, torch.randn_like(data))
    t40 = torch.full((data.shape[0],), 40, dtype=torch.long)
    x40 = q_sample(data, t40, torch.randn_like(data))
    generated = sample(model, n=1500, seed=42)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    panels = [
        (data, "Real data (two moons)", "#4C72B0"),
        (x70, "Noised data  x_t  (t=70)", "#C44E52"),
        (x40, "Noised data  x_t  (t=40)", "#DD8452"),
        (generated, "Generated samples (reverse diffusion)", "#55A868"),
    ]
    for ax, (pts, title, color) in zip(axes, panels):
        ax.scatter(pts[:, 0].numpy(), pts[:, 1].numpy(), s=6, alpha=0.5, color=color)
        ax.set_title(title)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = OUT_DIR / "diffusion_demo.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("saved plot:", path)


def main():
    parser = argparse.ArgumentParser(description="DDPM diffusion on 2D two-moons data")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()

    print("Noise schedule check:")
    print(f"  betas[0]={betas[0]:.5f}, betas[-1]={betas[-1]:.5f}")
    print(f"  alpha_bar[0]={alpha_bars[0]:.5f}, alpha_bar[T//2]={alpha_bars[T // 2]:.5f}, alpha_bar[-1]={alpha_bars[-1]:.5f}")
    print("  (alpha_bar goes 1 -> 0: clean data -> pure noise)\n")

    model, data = train(steps=args.steps, batch_size=args.batch_size, lr=args.lr)
    plot_results(model, data)

    if args.save_model:
        for d in [ROOT / "models"]:
            d.mkdir(exist_ok=True)
            torch.save(model.state_dict(), d / "noise_predictor.pt")
        print("saved model to models/noise_predictor.pt")

    print("\nDone. Optional: run hf_image_generation.py for real Stable Diffusion images.")
    print("Next: Project 08 - Agentic AI.")


if __name__ == "__main__":
    main()
