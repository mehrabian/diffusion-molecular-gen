"""eval_covmat.py — the conformer-generation evaluation harness.

Build this BEFORE any model. It lets you score RDKit's ETKDG baseline on day
one, so "did my model beat the tool people actually use?" is answerable.

Implements the standard protocol (GeoMol / GeoDiff / Torsional Diffusion):
  - align two conformers with the Kabsch algorithm, compute heavy-atom RMSD
  - generate 2x as many conformers as references, per molecule
  - COV-R / MAT-R (recall  -> diversity): over REFERENCE conformers
  - COV-P / MAT-P (precision -> quality): over GENERATED conformers
  - threshold delta = 0.5 A for GEOM-QM9, 1.25 A for GEOM-Drugs
  - report mean and median across the test molecules

Deps: numpy, rdkit
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


# ---------------------------------------------------------------------------
# RMSD with Kabsch alignment. P, Q are (N, 3) heavy-atom coordinate arrays
# with matched atom ordering. Kabsch finds the optimal rotation (after
# centering) that minimizes RMSD, so global orientation/position don't count.
# ---------------------------------------------------------------------------
def kabsch_rmsd(P, Q):
    P = P - P.mean(axis=0)
    Q = Q - Q.mean(axis=0)
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    P_aligned = P @ R.T
    return np.sqrt(np.mean(np.sum((P_aligned - Q) ** 2, axis=1)))


# ---------------------------------------------------------------------------
# RMSD matrix between a set of generated and reference conformers.
# rmsd[i, j] = RMSD(generated_i, reference_j).  Shape (n_gen, n_ref).
# ---------------------------------------------------------------------------
def rmsd_matrix(gen_coords, ref_coords):
    n_gen, n_ref = len(gen_coords), len(ref_coords)
    M = np.zeros((n_gen, n_ref))
    for i in range(n_gen):
        for j in range(n_ref):
            M[i, j] = kabsch_rmsd(gen_coords[i], ref_coords[j])
    return M


# ---------------------------------------------------------------------------
# COV / MAT for a SINGLE molecule, from its RMSD matrix.
#   COV-R = fraction of REFERENCES that have some generated within delta
#   MAT-R = mean over REFERENCES of the closest generated RMSD
#   COV-P / MAT-P: same but roles swapped (over generated)
# ---------------------------------------------------------------------------
def cov_mat_single(M, delta):
    min_over_gen = M.min(axis=0)
    min_over_ref = M.min(axis=1)
    cov_r = float((min_over_gen < delta).mean())
    mat_r = float(min_over_gen.mean())
    cov_p = float((min_over_ref < delta).mean())
    mat_p = float(min_over_ref.mean())
    return cov_r, mat_r, cov_p, mat_p


# ---------------------------------------------------------------------------
# Aggregate over all test molecules. `per_mol` is a list of (gen, ref) pairs,
# each a list of (N, 3) heavy-atom coordinate arrays for one molecule.
# ---------------------------------------------------------------------------
def evaluate(per_mol, delta):
    rows = []
    for gen_coords, ref_coords in per_mol:
        if len(gen_coords) == 0 or len(ref_coords) == 0:
            continue
        M = rmsd_matrix(gen_coords, ref_coords)
        rows.append(cov_mat_single(M, delta))
    if len(rows) == 0:
        raise ValueError(
            "evaluate() received no valid (gen, ref) pairs — "
            "check that every molecule has both generated and reference conformers."
        )
    rows = np.array(rows)
    names = ["COV-R", "MAT-R", "COV-P", "MAT-P"]
    summary = {}
    for k, name in enumerate(names):
        summary[name] = {
            "mean": float(rows[:, k].mean()),
            "median": float(np.median(rows[:, k])),
        }
    return summary


# ---------------------------------------------------------------------------
# RDKit ETKDG baseline. Given a molecule and how many references it has,
# generate 2x conformers, optionally MMFF-optimize, and return heavy-atom
# coordinate arrays ready for evaluate().
# ---------------------------------------------------------------------------
def etkdg_conformers(mol, n_confs, optimize_mmff=False, seed=42):
    if n_confs <= 0:
        raise ValueError(f"n_confs must be > 0, got {n_confs}")
    mol = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params)
    if len(ids) == 0:
        raise RuntimeError(
            "ETKDG EmbedMultipleConfs produced 0 conformers — "
            "check that the molecule is valid and sanitizable."
        )
    if optimize_mmff:
        AllChem.MMFFOptimizeMoleculeConfs(mol)
    mol = Chem.RemoveHs(mol)
    coords = []
    for conf in mol.GetConformers():
        coords.append(np.asarray(conf.GetPositions(), dtype=np.float64))
    return coords


def heavy_atom_coords(mol, conf_id=0):
    """Extract heavy-atom coordinates from one conformer of an RDKit mol."""
    mol_noh = Chem.RemoveHs(mol)
    return np.asarray(mol_noh.GetConformer(conf_id).GetPositions(), dtype=np.float64)


# ---------------------------------------------------------------------------
# Smoke test on a toy molecule so you can confirm the harness runs.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    smiles = "CC(=O)Oc1ccccc1C(=O)O"  # aspirin
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise RuntimeError(f"RDKit failed to parse SMILES: {smiles}")

    ref = etkdg_conformers(mol, n_confs=10, optimize_mmff=True, seed=1)
    gen = etkdg_conformers(mol, n_confs=20, optimize_mmff=False, seed=2)

    summary = evaluate([(gen, ref)], delta=1.25)
    print("Smoke-test COV/MAT (aspirin, one molecule):")
    for k, v in summary.items():
        print(f"  {k:6s} mean={v['mean']:.4f}  median={v['median']:.4f}")
    print(
        "\nHarness works. Now wire in GEOM-QM9 and run the ETKDG baseline "
        "over all 200 test molecules with delta=0.5."
    )
