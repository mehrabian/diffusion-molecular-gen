"""validate_energy.py — MMFF relaxation energy gaps for generated vs reference.

Physical validation beyond pure geometry (COV/MAT):
  for a subset of test molecules, take generated + reference conformers,
  compute MMFF energy before/after local relaxation, plot ΔE histograms.
"""

from __future__ import annotations

import json
import pickle
from importlib.machinery import SourceFileLoader
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

from data_geom import load_split

_cfg = SourceFileLoader(
    "config",
    str(Path(__file__).resolve().parent / "00-config.py"),
).load_module()

RESULTS_DIR = _cfg.RESULTS_DIR
SAMPLE_PKL = _cfg.SAMPLE_PKL
ENERGY_GAP_PNG = _cfg.ENERGY_GAP_PNG
ENERGY_N_MOLS = _cfg.ENERGY_N_MOLS
ENERGY_N_CONFS_PER_MOL = _cfg.ENERGY_N_CONFS_PER_MOL
ENERGY_SEED = _cfg.ENERGY_SEED
FIG_DPI = _cfg.FIG_DPI


def _mol_with_coords(mol_template: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    mol = Chem.Mol(mol_template)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        x, y, z = map(float, coords[i])
        conf.SetAtomPosition(i, (x, y, z))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    return mol


def _sanitize_for_mmff(mol: Chem.Mol) -> Chem.Mol | None:
    """Copy mol and initialize RingInfo for MMFF (no full kekulize required).

    Full SanitizeMol often fails on heavy-atom-only templates after H-stripping
    (kekulization). MMFF only needs ring membership, so FastFindRings is enough.
    """
    mol = Chem.Mol(mol)
    Chem.FastFindRings(mol)
    return mol


def mmff_energy_and_relax(mol: Chem.Mol) -> tuple[float, float]:
    """Return (energy_before, energy_after) in kcal/mol using MMFF94."""
    mol = _sanitize_for_mmff(mol)
    if mol is None:
        raise RuntimeError("Cannot prepare molecule for MMFF")
    mol_h = Chem.AddHs(mol, addCoords=True)
    Chem.FastFindRings(mol_h)
    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94")
    if props is None:
        raise RuntimeError("MMFFGetMoleculeProperties returned None — unsupported molecule")
    ff = AllChem.MMFFGetMoleculeForceField(mol_h, props)
    if ff is None:
        raise RuntimeError("MMFFGetMoleculeForceField returned None")
    e_before = float(ff.CalcEnergy())
    ff.Minimize(maxIts=200)
    e_after = float(ff.CalcEnergy())
    return e_before, e_after


def _mmff_available(mol: Chem.Mol) -> bool:
    mol = _sanitize_for_mmff(mol)
    if mol is None:
        return False
    mol_h = Chem.AddHs(mol, addCoords=True)
    Chem.FastFindRings(mol_h)
    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94")
    if props is None:
        return False
    ff = AllChem.MMFFGetMoleculeForceField(mol_h, props)
    return ff is not None


def collect_gaps(
    mol_template: Chem.Mol,
    coords_list: list[np.ndarray],
    n_take: int,
    rng: np.random.Generator,
) -> list[float]:
    if len(coords_list) == 0:
        return []
    n_take = min(n_take, len(coords_list))
    idxs = rng.choice(len(coords_list), size=n_take, replace=False)
    gaps = []
    n_unavailable = 0
    for i in idxs:
        mol = _mol_with_coords(mol_template, coords_list[int(i)])
        if not _mmff_available(mol):
            n_unavailable += 1
            continue
        e0, e1 = mmff_energy_and_relax(mol)
        gaps.append(e0 - e1)
    if len(gaps) == 0:
        print(
            f"  MMFF unavailable for all {len(idxs)} sampled conformers "
            f"(skipped molecule)"
        )
    return gaps


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not SAMPLE_PKL.is_file():
        raise FileNotFoundError(
            f"Generated conformers missing: {SAMPLE_PKL}\n"
            "Run sample_conformers.py first."
        )
    with open(SAMPLE_PKL, "rb") as f:
        generated = pickle.load(f)
    test_mols = load_split("test")
    if len(generated) != len(test_mols):
        raise ValueError(
            f"generated has {len(generated)} entries but test split has {len(test_mols)}. "
            "Re-run sample_conformers.py so they align by index."
        )

    rng = np.random.default_rng(ENERGY_SEED)
    n = min(ENERGY_N_MOLS, len(generated), len(test_mols))
    gen_gaps_all = []
    ref_gaps_all = []
    n_ok = 0

    for i, item in enumerate(tqdm(generated[:n], desc="MMFF energy")):
        # Prefer explicit test_index from sampler; else fall back to list position.
        if "test_index" in item:
            mol_i = int(item["test_index"])
        else:
            mol_i = i
        if mol_i < 0 or mol_i >= len(test_mols):
            raise IndexError(f"test_index={mol_i} out of range for test split n={len(test_mols)}")
        mol_dict = test_mols[mol_i]
        n_heavy = len(mol_dict["atom_types"])
        if "n_heavy" in item and int(item["n_heavy"]) != n_heavy:
            raise ValueError(
                f"Atom-count mismatch at test_index={mol_i}: "
                f"generated n_heavy={item['n_heavy']} vs test {n_heavy}"
            )
        for g in item["gen_coords"]:
            if g.shape != (n_heavy, 3):
                raise ValueError(
                    f"gen coord shape {g.shape} != ({n_heavy}, 3) at test_index={mol_i}"
                )
        gen_gaps = collect_gaps(
            mol_dict["mol"], item["gen_coords"], ENERGY_N_CONFS_PER_MOL, rng
        )
        ref_gaps = collect_gaps(
            mol_dict["mol"], mol_dict["ref_coords"], ENERGY_N_CONFS_PER_MOL, rng
        )
        if len(gen_gaps) == 0 and len(ref_gaps) == 0:
            continue
        gen_gaps_all.extend(gen_gaps)
        ref_gaps_all.extend(ref_gaps)
        n_ok += 1

    if n_ok == 0:
        raise RuntimeError("No molecules produced MMFF energies — check RDKit MMFF support.")

    gen_gaps_all = np.asarray(gen_gaps_all, dtype=np.float64)
    ref_gaps_all = np.asarray(ref_gaps_all, dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(gen_gaps_all, bins=30, color="#54a24b", alpha=0.85)
    axes[0].set_title("Generated: E_init − E_MMFF")
    axes[0].set_xlabel("kcal/mol")
    axes[0].set_ylabel("count")
    axes[1].hist(ref_gaps_all, bins=30, color="#4c78a8", alpha=0.85)
    axes[1].set_title("Reference: E_init − E_MMFF")
    axes[1].set_xlabel("kcal/mol")
    fig.suptitle("Physical validation — MMFF relaxation energy gap")
    fig.tight_layout()
    fig.savefig(ENERGY_GAP_PNG, dpi=FIG_DPI)
    plt.close(fig)
    print(f"Saved {ENERGY_GAP_PNG}")

    summary = {
        "n_molecules": n_ok,
        "generated": {
            "n": int(gen_gaps_all.size),
            "mean": float(gen_gaps_all.mean()) if gen_gaps_all.size else None,
            "median": float(np.median(gen_gaps_all)) if gen_gaps_all.size else None,
        },
        "reference": {
            "n": int(ref_gaps_all.size),
            "mean": float(ref_gaps_all.mean()) if ref_gaps_all.size else None,
            "median": float(np.median(ref_gaps_all)) if ref_gaps_all.size else None,
        },
    }
    with open(RESULTS_DIR / "energy_gap_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
