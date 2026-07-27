## CHANGELOG

- What: Expanded toy DDPM repo into full GEOM-QM9 conformer generation stack
  (eval harness, data loader, EGNN, train/sample/validate scripts, config).
  Downloaded Zenodo GEOM-QM9 and ran ETKDG / ETKDG+MMFF baselines on all 200
  test molecules (δ=0.5 Å).
- Why: Eval-first conformer generation project — RDKit baseline before any
  model, then graph-conditioned diffusion on coordinates.
- Files: 00-config.py, eval_covmat.py, data_geom.py, download_geom_data.py,
  run_baseline.py, egnn.py, test_equivariance.py, train_conformer.py,
  sample_conformers.py, validate_energy.py, requirements.txt, README.md,
  results/baseline_etkdg.json, results/baseline_etkdg_mmff.json

- What: Audit pass — ran toy_diffusion + equivariance tests; pinned
  requirements.txt to env versions; corrected GeoDiff-C GEOM-QM9 numbers
  in sample_conformers.py to Xu et al. ICLR 2022 Table 5 (no FF).
- Why: Close gaps found in goal audit before training/sampling.
- Files: requirements.txt, sample_conformers.py, results/toy_diffusion_result.png,
  results/equivariance_test.log

- What: Fixed data_geom.py train/val GeoDiff parse — use pickle Z!=1 mask +
  remapped edges instead of RDKit RemoveHs (which keeps explicit H on radicals,
  causing n_heavy mismatch and train crash).
- Why: train_conformer.py failed on molecules like CC[C@]12C[C@H]1O[C]([NH])O2.
- Files: data_geom.py

- What: Group GeoDiff entries by smiles+atom_type signature so identical SMILES
  with different atomizations do not merge (2 such collisions in train).
- Why: Second train-load crash after heavy-atom fix.
- Files: data_geom.py

- What: Completed full train→sample→validate pipeline on RTX 4090 (300 epochs,
  final loss 0.227). Fixed validate_energy RingInfo via FastFindRings; match
  generated/test by index (not SMILES). Wrote model COV/MAT + energy-gap plots.
- Why: Audit plan — run remaining phases after scaffolding/baselines.
- Files: data_geom.py, sample_conformers.py, validate_energy.py,
  checkpoints/egnn_conformer.pt, results/model_covmat.json,
  results/covmat_comparison.{json,png}, results/energy_gap.png,
  results/energy_gap_summary.json, results/train_loss.png,
  results/generated_conformers.pkl
