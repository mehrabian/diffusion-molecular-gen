"""sample_conformers.py — Eq 3 sampling + COV/MAT vs RDKit baseline.

Loads the trained EGNN checkpoint, generates 2x reference conformers for each
GEOM-QM9 test molecule, scores with eval_covmat, and writes a comparison table.
"""

from __future__ import annotations

import json
import pickle
from importlib.machinery import SourceFileLoader
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from data_geom import atom_type_to_index, load_split
from egnn import ConformerEGNN
from eval_covmat import evaluate

_cfg = SourceFileLoader(
    "config",
    str(Path(__file__).resolve().parent / "00-config.py"),
).load_module()

DEVICE = _cfg.DEVICE
RESULTS_DIR = _cfg.RESULTS_DIR
CHECKPOINT_PATH = _cfg.CHECKPOINT_PATH
BASELINE_JSON = _cfg.BASELINE_JSON
SAMPLE_PKL = _cfg.SAMPLE_PKL
COVMAT_COMPARISON_PNG = _cfg.COVMAT_COMPARISON_PNG
DELTA_QM9 = _cfg.DELTA_QM9
GEN_MULTIPLIER = _cfg.GEN_MULTIPLIER
T = _cfg.T_CONF
BETA_START = _cfg.BETA_START_CONF
BETA_END = _cfg.BETA_END_CONF
FIG_DPI = _cfg.FIG_DPI

# GeoDiff-C on GEOM-QM9, no FF (Xu et al. ICLR 2022, arXiv:2203.02923 Table 5).
# Paper reports COV as percent; stored here as fractions to match evaluate().
GEODIFF_PUBLISHED = {
    "COV-R": {"mean": 0.9007, "median": 0.9339},
    "MAT-R": {"mean": 0.2090, "median": 0.1988},
    "COV-P": {"mean": 0.5279, "median": 0.5029},
    "MAT-P": {"mean": 0.4448, "median": 0.4267},
}


def build_schedule(device: torch.device):
    betas = torch.linspace(BETA_START, BETA_END, T, device=device)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)
    return betas, alphas, abar


@torch.no_grad()
def sample_molecule(
    model: ConformerEGNN,
    atom_idx: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    n_confs: int,
    betas: torch.Tensor,
    alphas: torch.Tensor,
    abar: torch.Tensor,
) -> list[np.ndarray]:
    """Generate n_confs conformers for one molecule (batched as n_confs graphs)."""
    device = atom_idx.device
    n_atoms = atom_idx.size(0)
    # Tile graph n_confs times
    xs = torch.randn(n_confs * n_atoms, 3, device=device)
    atom_idx_b = atom_idx.repeat(n_confs)
    edge_indices = []
    edge_types = []
    batch_index = []
    for c in range(n_confs):
        edge_indices.append(edge_index + c * n_atoms)
        edge_types.append(edge_type)
        batch_index.append(torch.full((n_atoms,), c, dtype=torch.long, device=device))
    edge_index_b = torch.cat(edge_indices, dim=1)
    edge_type_b = torch.cat(edge_types, dim=0)
    batch_index = torch.cat(batch_index, dim=0)

    for t_step in reversed(range(T)):
        t = torch.full((n_confs,), t_step, device=device, dtype=torch.long)
        eps_pred = model(xs, atom_idx_b, edge_index_b, edge_type_b, t, batch_index)
        a = abar[t_step]
        b = betas[t_step]
        alpha = alphas[t_step]
        mean = (1.0 / alpha.sqrt()) * (xs - (b / (1.0 - a).sqrt()) * eps_pred)
        if t_step > 0:
            xs = mean + b.sqrt() * torch.randn_like(xs)
        else:
            xs = mean

    coords = []
    for c in range(n_confs):
        coords.append(xs[c * n_atoms : (c + 1) * n_atoms].cpu().numpy().astype(np.float64))
    return coords


def load_model(device: torch.device) -> ConformerEGNN:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint missing: {CHECKPOINT_PATH}\n"
            "Run train_conformer.py first."
        )
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = ConformerEGNN().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint epoch={ckpt.get('epoch')} from {CHECKPOINT_PATH}")
    return model


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(DEVICE)
    print(f"Using device: {device}")
    model = load_model(device)
    betas, alphas, abar = build_schedule(device)

    molecules = load_split("test")
    per_mol = []
    generated = []
    for mol_i, mol_dict in enumerate(tqdm(molecules, desc="sampling")):
        atom_idx = torch.from_numpy(atom_type_to_index(mol_dict["atom_types"])).to(device)
        edge_index = torch.from_numpy(mol_dict["edge_index"]).to(device)
        edge_type = torch.from_numpy(mol_dict["edge_type"]).to(device)
        n_gen = GEN_MULTIPLIER * mol_dict["n_ref"]
        gen = sample_molecule(
            model, atom_idx, edge_index, edge_type, n_gen, betas, alphas, abar
        )
        per_mol.append((gen, mol_dict["ref_coords"]))
        generated.append(
            {
                "test_index": mol_i,
                "smiles": mol_dict["smiles"],
                "n_heavy": int(len(mol_dict["atom_types"])),
                "gen_coords": gen,
                "n_ref": mol_dict["n_ref"],
            }
        )

    with open(SAMPLE_PKL, "wb") as f:
        pickle.dump(generated, f)
    print(f"Saved {SAMPLE_PKL}")

    summary = evaluate(per_mol, delta=DELTA_QM9)
    out_json = RESULTS_DIR / "model_covmat.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}")
    print("Model COV/MAT:")
    for k, v in summary.items():
        if k.startswith("_"):
            continue
        print(f"  {k:6s} mean={v['mean']:.4f}  median={v['median']:.4f}")

    # Comparison bar chart vs baseline + GeoDiff published
    if not BASELINE_JSON.is_file():
        raise FileNotFoundError(
            f"Baseline missing: {BASELINE_JSON}\nRun run_baseline.py first."
        )
    with open(BASELINE_JSON, encoding="utf-8") as f:
        baseline = json.load(f)

    metrics = ["COV-R", "MAT-R", "COV-P", "MAT-P"]
    methods = ["ETKDG", "GeoDiff (pub)", "Ours"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, metric in zip(axes, metrics):
        vals = [
            baseline[metric]["mean"],
            GEODIFF_PUBLISHED[metric]["mean"],
            summary[metric]["mean"],
        ]
        ax.bar(methods, vals, color=["#4c78a8", "#f58518", "#54a24b"])
        ax.set_title(f"{metric} (mean)")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("GEOM-QM9 COV/MAT comparison (δ=0.5 Å)")
    fig.tight_layout()
    fig.savefig(COVMAT_COMPARISON_PNG, dpi=FIG_DPI)
    plt.close(fig)
    print(f"Saved {COVMAT_COMPARISON_PNG}")

    comparison = {
        "ETKDG": {k: baseline[k] for k in metrics},
        "GeoDiff_published": GEODIFF_PUBLISHED,
        "ours": {k: summary[k] for k in metrics},
        "delta": DELTA_QM9,
    }
    with open(RESULTS_DIR / "covmat_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)


if __name__ == "__main__":
    main()
