"""test_equivariance.py — SE(3) checks for ConformerEGNN.

1. Rotation: eps(R @ x) ≈ R @ eps(x)
2. Translation: eps(x + t) ≈ eps(x)   (noise is translation-invariant after CoM subtract)
"""

from __future__ import annotations

import torch

from egnn import ConformerEGNN


def random_rotation(dtype=torch.float32) -> torch.Tensor:
    a = torch.randn(3, 3, dtype=dtype)
    q, _ = torch.linalg.qr(a)
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _toy_batch(device: torch.device):
    # Two small molecules packed into one batch
    # mol0: 4 atoms, mol1: 3 atoms
    x0 = torch.randn(4, 3, device=device)
    x1 = torch.randn(3, 3, device=device)
    x = torch.cat([x0, x1], dim=0)
    atom_idx = torch.tensor([1, 0, 0, 0, 1, 0, 0], device=device)
    # Fully connected within each mol (undirected)
    edges0 = [(i, j) for i in range(4) for j in range(4) if i != j]
    edges1 = [(i + 4, j + 4) for i in range(3) for j in range(3) if i != j]
    edges = edges0 + edges1
    edge_index = torch.tensor(edges, device=device, dtype=torch.long).t().contiguous()
    edge_type = torch.ones(edge_index.size(1), dtype=torch.long, device=device)
    t = torch.tensor([50, 200], device=device, dtype=torch.long)
    batch_index = torch.tensor([0, 0, 0, 0, 1, 1, 1], device=device, dtype=torch.long)
    return x, atom_idx, edge_index, edge_type, t, batch_index


def test_rotation_equivariance(tol: float = 1e-4) -> None:
    device = torch.device("cpu")
    torch.manual_seed(0)
    model = ConformerEGNN(hidden_dim=64, n_layers=3).to(device)
    model.eval()
    x, atom_idx, edge_index, edge_type, t, batch_index = _toy_batch(device)
    R = random_rotation().to(device)

    with torch.no_grad():
        eps = model(x, atom_idx, edge_index, edge_type, t, batch_index)
        eps_rot_in = model(x @ R.T, atom_idx, edge_index, edge_type, t, batch_index)
        eps_rot_out = eps @ R.T

    err = (eps_rot_in - eps_rot_out).abs().max().item()
    print(f"rotation equivariance max|err|={err:.2e} (tol={tol})")
    if err > tol:
        raise AssertionError(f"Rotation equivariance failed: max err {err} > {tol}")


def test_translation_invariance(tol: float = 1e-4) -> None:
    device = torch.device("cpu")
    torch.manual_seed(1)
    model = ConformerEGNN(hidden_dim=64, n_layers=3).to(device)
    model.eval()
    x, atom_idx, edge_index, edge_type, t, batch_index = _toy_batch(device)
    shift = torch.tensor([1.5, -2.0, 0.7], device=device)

    with torch.no_grad():
        eps = model(x, atom_idx, edge_index, edge_type, t, batch_index)
        eps_shifted = model(x + shift, atom_idx, edge_index, edge_type, t, batch_index)

    err = (eps - eps_shifted).abs().max().item()
    print(f"translation invariance max|err|={err:.2e} (tol={tol})")
    if err > tol:
        raise AssertionError(f"Translation invariance failed: max err {err} > {tol}")


if __name__ == "__main__":
    test_rotation_equivariance()
    test_translation_invariance()
    print("All equivariance tests passed.")
