"""egnn.py — E(n) Equivariant Graph Neural Network for coordinate denoising.

Graph-conditioned denoiser for conformer generation:
  inputs:  noisy coords x_t (N,3), atom types, bond graph, diffusion step t
  output:  predicted noise eps (N,3)  — SE(3)-equivariant

Message features use only pairwise distances (invariant); coordinate updates
move along displacement vectors (equivariant). Absolute positions never enter
the message MLP.

Sized for 16–24 GB: hidden_dim=256, n_layers=6 by default (see 00-config.py).
"""

from __future__ import annotations

from importlib.machinery import SourceFileLoader
from pathlib import Path

import torch
import torch.nn as nn

_cfg = SourceFileLoader(
    "config",
    str(Path(__file__).resolve().parent / "00-config.py"),
).load_module()

HIDDEN_DIM_CONF = _cfg.HIDDEN_DIM_CONF
N_LAYERS_CONF = _cfg.N_LAYERS_CONF
EDGE_DIM = _cfg.EDGE_DIM
ATOM_TYPES = _cfg.ATOM_TYPES
T_CONF = _cfg.T_CONF


def unsorted_segment_sum(data: torch.Tensor, index: torch.Tensor, n_segments: int) -> torch.Tensor:
    result = data.new_zeros((n_segments, data.size(1)))
    result.index_add_(0, index, data)
    return result


def unsorted_segment_mean(data: torch.Tensor, index: torch.Tensor, n_segments: int) -> torch.Tensor:
    result = data.new_zeros((n_segments, data.size(1)))
    counts = data.new_zeros((n_segments, 1))
    result.index_add_(0, index, data)
    counts.index_add_(0, index, torch.ones_like(data[:, :1]))
    return result / counts.clamp(min=1.0)


class EGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.act = nn.SiLU()

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row, col = edge_index[0], edge_index[1]
        diff = x[row] - x[col]
        dist = torch.sqrt((diff ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        msg_in = torch.cat([h[row], h[col], dist, edge_attr], dim=-1)
        msg = self.message_mlp(msg_in)

        # Equivariant coordinate update along displacement direction
        coord_msg = diff * self.coord_mlp(msg)
        x = x + unsorted_segment_mean(coord_msg, row, n_segments=x.size(0))

        # Invariant node update
        agg = unsorted_segment_sum(msg, row, n_segments=h.size(0))
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h, x


class ConformerEGNN(nn.Module):
    """Noise-predicting EGNN conditioned on atom types, bonds, and time t."""

    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM_CONF,
        n_layers: int = N_LAYERS_CONF,
        n_atom_types: int = len(ATOM_TYPES),
        edge_dim: int = EDGE_DIM,
        t_max: int = T_CONF,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.t_max = t_max
        self.atom_emb = nn.Embedding(n_atom_types, hidden_dim)
        self.edge_emb = nn.Embedding(8, edge_dim)  # bond type codes 0..7
        self.t_mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [EGNNLayer(hidden_dim, edge_dim) for _ in range(n_layers)]
        )
        # Noise is the equivariant coordinate displacement (x_in - x_out), NOT an
        # MLP on invariant h — that would break rotation equivariance.

    def t_embed(self, t: torch.Tensor, n_nodes: int, batch_index: torch.Tensor) -> torch.Tensor:
        """Sin/cos time features broadcast to every atom via batch_index."""
        if t.dim() == 0:
            t = t.unsqueeze(0)
        tf = t.float() / float(self.t_max)
        feats = torch.stack([torch.sin(2 * torch.pi * tf), torch.cos(2 * torch.pi * tf)], dim=-1)
        emb = self.t_mlp(feats)  # (B, H)
        return emb[batch_index]  # (N, H)

    def forward(
        self,
        x: torch.Tensor,
        atom_idx: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        t: torch.Tensor,
        batch_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (N, 3) noisy coordinates
            atom_idx: (N,) indices into ATOM_TYPES
            edge_index: (2, E)
            edge_type: (E,) integer bond codes
            t: (B,) diffusion steps per molecule in the batch
            batch_index: (N,) molecule id for each atom
        Returns:
            eps_pred: (N, 3) predicted noise (SE(3)-equivariant)
        """
        h = self.atom_emb(atom_idx) + self.t_embed(t, x.size(0), batch_index)
        edge_attr = self.edge_emb(edge_type.clamp(min=0, max=7))
        x_in = x
        x_out = x
        for layer in self.layers:
            h, x_out = layer(h, x_out, edge_index, edge_attr)
        # Equivariant by construction: displacement under rotation R becomes R@disp
        eps = x_in - x_out
        n_graphs = int(batch_index.max().item()) + 1
        means = unsorted_segment_mean(eps, batch_index, n_graphs)
        eps = eps - means[batch_index]
        return eps


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = ConformerEGNN()
    print(f"ConformerEGNN params: {count_parameters(model):,}")
    # Tiny smoke: one methane-like 5-atom graph
    n = 5
    x = torch.randn(n, 3)
    atom_idx = torch.tensor([1, 0, 0, 0, 0])  # C + 4H indices into ATOM_TYPES
    # But ATOM_TYPES includes H=1 at index 0, C=6 at index 1
    atom_idx = torch.tensor([1, 0, 0, 0, 0], dtype=torch.long)
    edge_index = torch.tensor(
        [[0, 1, 0, 2, 0, 3, 0, 4], [1, 0, 2, 0, 3, 0, 4, 0]], dtype=torch.long
    )
    edge_type = torch.ones(edge_index.size(1), dtype=torch.long)
    t = torch.tensor([100], dtype=torch.long)
    batch_index = torch.zeros(n, dtype=torch.long)
    out = model(x, atom_idx, edge_index, edge_type, t, batch_index)
    assert out.shape == (n, 3), out.shape
    print("smoke forward OK", out.shape)
