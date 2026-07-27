"""train_conformer.py — DDPM training on GEOM-QM9 coordinates.

Same three equations as toy_diffusion.py; x0 is now heavy-atom 3D coords and
eps_theta is the graph-conditioned EGNN.
"""

from __future__ import annotations

import json
import random
from importlib.machinery import SourceFileLoader
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data_geom import atom_type_to_index, load_split
from egnn import ConformerEGNN, count_parameters

_cfg = SourceFileLoader(
    "config",
    str(Path(__file__).resolve().parent / "00-config.py"),
).load_module()

DEVICE = _cfg.DEVICE
RESULTS_DIR = _cfg.RESULTS_DIR
CHECKPOINTS_DIR = _cfg.CHECKPOINTS_DIR
CHECKPOINT_PATH = _cfg.CHECKPOINT_PATH
TRAIN_LOSS_PNG = _cfg.TRAIN_LOSS_PNG

T = _cfg.T_CONF
BETA_START = _cfg.BETA_START_CONF
BETA_END = _cfg.BETA_END_CONF
N_EPOCHS = _cfg.N_EPOCHS
BATCH_SIZE = _cfg.BATCH_SIZE_CONF
LR = _cfg.LR_CONF
CHECKPOINT_EVERY = _cfg.CHECKPOINT_EVERY
LOG_EVERY = _cfg.LOG_EVERY
NUM_WORKERS = _cfg.NUM_WORKERS


class ConformerDataset(Dataset):
    """One item = one reference conformer of one molecule."""

    def __init__(self, molecules: list[dict]) -> None:
        self.items = []
        for m in molecules:
            atom_idx = atom_type_to_index(m["atom_types"])
            for coords in m["ref_coords"]:
                self.items.append(
                    {
                        "pos": coords.astype(np.float32),
                        "atom_idx": atom_idx.astype(np.int64),
                        "edge_index": m["edge_index"].astype(np.int64),
                        "edge_type": m["edge_type"].astype(np.int64),
                        "smiles": m["smiles"],
                    }
                )
        if len(self.items) == 0:
            raise ValueError("ConformerDataset is empty")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def collate_molecules(batch: list[dict]) -> dict:
    """Pack variable-size molecules into one disconnected graph."""
    xs, atom_idxs, edge_indices, edge_types, batch_index, ts_placeholder = [], [], [], [], [], []
    atom_offset = 0
    for b_id, item in enumerate(batch):
        n = item["pos"].shape[0]
        xs.append(torch.from_numpy(item["pos"]))
        atom_idxs.append(torch.from_numpy(item["atom_idx"]))
        ei = torch.from_numpy(item["edge_index"]) + atom_offset
        edge_indices.append(ei)
        edge_types.append(torch.from_numpy(item["edge_type"]))
        batch_index.append(torch.full((n,), b_id, dtype=torch.long))
        atom_offset += n
    return {
        "pos": torch.cat(xs, dim=0),
        "atom_idx": torch.cat(atom_idxs, dim=0),
        "edge_index": torch.cat(edge_indices, dim=1),
        "edge_type": torch.cat(edge_types, dim=0),
        "batch_index": torch.cat(batch_index, dim=0),
        "n_graphs": len(batch),
    }


def build_schedule(device: torch.device):
    betas = torch.linspace(BETA_START, BETA_END, T, device=device)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)
    return betas, alphas, abar


def q_sample(x0: torch.Tensor, t: torch.Tensor, abar: torch.Tensor, batch_index: torch.Tensor):
    """Eq 1 on atom coords; t is per-molecule, broadcast via batch_index."""
    eps = torch.randn_like(x0)
    a = abar[t][batch_index].unsqueeze(-1)  # (N,1)
    x_t = a.sqrt() * x0 + (1.0 - a).sqrt() * eps
    return x_t, eps


def train() -> ConformerEGNN:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    molecules = load_split("train")
    dataset = ConformerDataset(molecules)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_molecules,
        drop_last=True,
    )
    print(f"Train conformers: {len(dataset)}  batches/epoch: {len(loader)}")

    device = torch.device(DEVICE)
    print(f"Using device: {device}")
    betas, alphas, abar = build_schedule(device)
    model = ConformerEGNN().to(device)
    print(f"Model params: {count_parameters(model):,}")
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    loss_history = []
    global_step = 0
    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        epoch_losses = []
        pbar = tqdm(loader, desc=f"epoch {epoch}/{N_EPOCHS}")
        for batch in pbar:
            pos = batch["pos"].to(device)
            atom_idx = batch["atom_idx"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_type = batch["edge_type"].to(device)
            batch_index = batch["batch_index"].to(device)
            n_graphs = batch["n_graphs"]

            t = torch.randint(0, T, (n_graphs,), device=device)
            x_t, eps = q_sample(pos, t, abar, batch_index)
            eps_pred = model(x_t, atom_idx, edge_index, edge_type, t, batch_index)
            loss = ((eps - eps_pred) ** 2).mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_val = float(loss.item())
            epoch_losses.append(loss_val)
            loss_history.append(loss_val)
            global_step += 1
            if global_step % LOG_EVERY == 0:
                pbar.set_postfix(loss=f"{loss_val:.4f}")

        mean_loss = float(np.mean(epoch_losses))
        print(f"epoch {epoch}  mean_loss={mean_loss:.4f}")

        if epoch % CHECKPOINT_EVERY == 0 or epoch == N_EPOCHS:
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "loss_history": loss_history,
                "config": {
                    "T": T,
                    "hidden_dim": _cfg.HIDDEN_DIM_CONF,
                    "n_layers": _cfg.N_LAYERS_CONF,
                },
            }
            path = CHECKPOINTS_DIR / f"egnn_epoch{epoch:04d}.pt"
            torch.save(ckpt, path)
            torch.save(ckpt, CHECKPOINT_PATH)
            print(f"Saved {path} and {CHECKPOINT_PATH}")

    # Loss curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(loss_history, lw=0.8, alpha=0.7)
    # Smooth
    if len(loss_history) > 50:
        w = 50
        smooth = np.convolve(loss_history, np.ones(w) / w, mode="valid")
        ax.plot(range(w - 1, w - 1 + len(smooth)), smooth, lw=2, label="ma50")
        ax.legend()
    ax.set_xlabel("step")
    ax.set_ylabel("MSE noise loss")
    ax.set_title("Conformer DDPM training loss")
    fig.tight_layout()
    fig.savefig(TRAIN_LOSS_PNG, dpi=_cfg.FIG_DPI)
    plt.close(fig)
    print(f"Saved {TRAIN_LOSS_PNG}")

    with open(RESULTS_DIR / "train_loss_history.json", "w", encoding="utf-8") as f:
        json.dump({"loss_history": loss_history}, f)
    return model


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    train()
