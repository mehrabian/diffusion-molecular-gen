"""toy_diffusion.py — a minimal DDPM on 2D points.

Purpose: make the three diffusion equations concrete before any molecular code.
Run it, then open results/toy_diffusion_result.png and watch pure noise resolve
into a shape. Every block below is labelled with the equation it implements.

    Eq 1 (forward):   x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * eps
    Eq 2 (objective): L   = || eps - eps_theta(x_t, t) ||^2
    Eq 3 (sampling):  start from noise, repeatedly subtract predicted noise

Deps: torch, numpy, matplotlib, scikit-learn
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

from importlib.machinery import SourceFileLoader
from pathlib import Path

_cfg = SourceFileLoader(
    "config",
    str(Path(__file__).resolve().parent / "00-config.py"),
).load_module()

DEVICE = _cfg.DEVICE
T = _cfg.T
BETA_START = _cfg.BETA_START
BETA_END = _cfg.BETA_END
HIDDEN_DIM = _cfg.HIDDEN_DIM
TRAIN_STEPS = _cfg.TRAIN_STEPS
BATCH_SIZE = _cfg.BATCH_SIZE
LR = _cfg.LR
N_SAMPLES = _cfg.N_SAMPLES
SNAPSHOTS = _cfg.SNAPSHOTS
SCATTER_LIM = _cfg.SCATTER_LIM
FIG_DPI = _cfg.FIG_DPI
RESULTS_DIR = _cfg.RESULTS_DIR
OUTPUT_PNG = _cfg.OUTPUT_PNG

print(f"Using device: {DEVICE}")

# ----------------------------------------------------------------------------
# Noise schedule. betas are tiny per-step noise amounts; abar_t is their
# running product, sliding from ~1 (clean) at t=0 to ~0 (pure noise) at t=T.
# ----------------------------------------------------------------------------
betas = torch.linspace(BETA_START, BETA_END, T, device=DEVICE)
alphas = 1.0 - betas
abar = torch.cumprod(alphas, dim=0)


# ----------------------------------------------------------------------------
# The data. x_0 in the math. A 2D "two moons" shape — stand-in for molecule
# coordinates. The model never sees the label, only the points.
# ----------------------------------------------------------------------------
def sample_data(n: int) -> torch.Tensor:
    x, _ = make_moons(n_samples=n, noise=0.05)
    x = (x - x.mean(0)) / x.std(0)
    return torch.tensor(x, dtype=torch.float32)


# ----------------------------------------------------------------------------
# Eq 1 — the forward process, in closed form. Given clean x0 and a chosen
# noise level t, jump straight to x_t. We also RETURN eps because Eq 2 trains
# the network to predict exactly this eps.
# ----------------------------------------------------------------------------
def q_sample(x0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    eps = torch.randn_like(x0)
    a = abar[t].unsqueeze(1)
    x_t = a.sqrt() * x0 + (1 - a).sqrt() * eps  # <-- Eq 1
    return x_t, eps


# ----------------------------------------------------------------------------
# The denoiser eps_theta(x_t, t). A small MLP. CRUCIAL: it takes t as input
# (Eq 2 ablation — without t it can't know how hard to denoise).
# ----------------------------------------------------------------------------
class Denoiser(nn.Module):
    def __init__(self, hidden: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def t_embed(self, t: torch.Tensor) -> torch.Tensor:
        tf = t.float() / T
        return torch.stack(
            [torch.sin(2 * np.pi * tf), torch.cos(2 * np.pi * tf)],
            dim=1,
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, self.t_embed(t)], dim=1))


# ----------------------------------------------------------------------------
# Training. Noise a real point to a random level, ask the net to predict the
# noise, minimize MSE. That's Eq 2 and nothing else.
# ----------------------------------------------------------------------------
def train(steps: int = TRAIN_STEPS, batch: int = BATCH_SIZE) -> Denoiser:
    model = Denoiser().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for step in range(steps):
        x0 = sample_data(batch).to(DEVICE)
        t = torch.randint(0, T, (batch,), device=DEVICE)
        x_t, eps = q_sample(x0, t)  # Eq 1
        eps_pred = model(x_t, t)
        loss = ((eps - eps_pred) ** 2).mean()  # <-- Eq 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print(f"step {step:5d}   loss {loss.item():.4f}")
    return model


# ----------------------------------------------------------------------------
# Eq 3 — sampling. Start from pure noise x_T. Walk t from T-1 down to 0.
# ----------------------------------------------------------------------------
@torch.no_grad()
def sample(
    model: Denoiser,
    n: int = N_SAMPLES,
    snapshots: tuple[int, ...] = SNAPSHOTS,
) -> dict[int, np.ndarray]:
    x = torch.randn(n, 2, device=DEVICE)
    frames: dict[int, np.ndarray] = {}
    for t in reversed(range(T)):
        tt = torch.full((n,), t, device=DEVICE)
        eps_pred = model(x, tt)
        a, b = abar[t], betas[t]
        mean = (1 / alphas[t].sqrt()) * (x - (b / (1 - a).sqrt()) * eps_pred)
        if t > 0:
            x = mean + b.sqrt() * torch.randn_like(x)
        else:
            x = mean
        if t in snapshots:
            frames[t] = x.cpu().numpy()
    return frames


# ----------------------------------------------------------------------------
def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = train()
    frames = sample(model)
    order = sorted(frames.keys(), reverse=True)
    fig, axes = plt.subplots(1, len(order), figsize=(4 * len(order), 4))
    for ax, t in zip(axes, order):
        pts = frames[t]
        ax.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.4)
        suffix = "  (noise)" if t == max(order) else ("  (data)" if t == 0 else "")
        ax.set_title(f"t = {t}{suffix}")
        ax.set_xlim(-SCATTER_LIM, SCATTER_LIM)
        ax.set_ylim(-SCATTER_LIM, SCATTER_LIM)
        ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=FIG_DPI)
    print(f"Saved {OUTPUT_PNG} — read it left (noise) to right (data).")


if __name__ == "__main__":
    main()
