"""run_baseline.py — ETKDG (+ optional MMFF) COV/MAT on GEOM-QM9 test set.

Eval-first: produces results/baseline_etkdg.json before any model training.
"""

from __future__ import annotations

import json
from importlib.machinery import SourceFileLoader
from pathlib import Path

from tqdm import tqdm

from data_geom import load_split
from eval_covmat import etkdg_conformers, evaluate

_cfg = SourceFileLoader(
    "config",
    str(Path(__file__).resolve().parent / "00-config.py"),
).load_module()

RESULTS_DIR = _cfg.RESULTS_DIR
BASELINE_JSON = _cfg.BASELINE_JSON
BASELINE_MMFF_JSON = _cfg.BASELINE_MMFF_JSON
DELTA_QM9 = _cfg.DELTA_QM9
GEN_MULTIPLIER = _cfg.GEN_MULTIPLIER
BASELINE_SEED = _cfg.BASELINE_SEED
N_TEST_MOLS = _cfg.N_TEST_MOLS


def run_etkdg_baseline(
    molecules: list[dict],
    *,
    optimize_mmff: bool,
    delta: float,
    gen_multiplier: int,
    seed: int,
) -> dict:
    per_mol = []
    skipped = 0
    for i, mol_dict in enumerate(tqdm(molecules, desc="ETKDG" + ("+MMFF" if optimize_mmff else ""))):
        ref = mol_dict["ref_coords"]
        n_gen = gen_multiplier * len(ref)
        try:
            gen = etkdg_conformers(
                mol_dict["mol"],
                n_confs=n_gen,
                optimize_mmff=optimize_mmff,
                seed=seed + i,
            )
        except RuntimeError as exc:
            print(f"  skip idx={i} smiles={mol_dict['smiles']}: {exc}")
            skipped += 1
            continue
        # Ensure atom count matches (heavy-atom only)
        n_heavy = len(mol_dict["atom_types"])
        gen = [g for g in gen if g.shape == (n_heavy, 3)]
        if len(gen) == 0:
            print(f"  skip idx={i} smiles={mol_dict['smiles']}: no valid gen coords")
            skipped += 1
            continue
        per_mol.append((gen, ref))

    if len(per_mol) == 0:
        raise RuntimeError("Baseline produced 0 scored molecules — check RDKit / data.")

    summary = evaluate(per_mol, delta=delta)
    summary["_meta"] = {
        "n_molecules_scored": len(per_mol),
        "n_skipped": skipped,
        "delta": delta,
        "gen_multiplier": gen_multiplier,
        "optimize_mmff": optimize_mmff,
        "seed": seed,
    }
    return summary


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    molecules = load_split("test")
    if len(molecules) < N_TEST_MOLS:
        print(
            f"WARNING: test split has {len(molecules)} molecules, "
            f"config N_TEST_MOLS={N_TEST_MOLS}"
        )
    # Score all available test molecules (standard protocol uses the official 200)
    summary = run_etkdg_baseline(
        molecules,
        optimize_mmff=False,
        delta=DELTA_QM9,
        gen_multiplier=GEN_MULTIPLIER,
        seed=BASELINE_SEED,
    )
    with open(BASELINE_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {BASELINE_JSON}")
    for k in ("COV-R", "MAT-R", "COV-P", "MAT-P"):
        v = summary[k]
        print(f"  {k:6s} mean={v['mean']:.4f}  median={v['median']:.4f}")

    # Optional MMFF-polished baseline (same protocol)
    summary_mmff = run_etkdg_baseline(
        molecules,
        optimize_mmff=True,
        delta=DELTA_QM9,
        gen_multiplier=GEN_MULTIPLIER,
        seed=BASELINE_SEED,
    )
    with open(BASELINE_MMFF_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_mmff, f, indent=2)
    print(f"Saved {BASELINE_MMFF_JSON}")
    for k in ("COV-R", "MAT-R", "COV-P", "MAT-P"):
        v = summary_mmff[k]
        print(f"  {k:6s} mean={v['mean']:.4f}  median={v['median']:.4f}")


if __name__ == "__main__":
    main()
