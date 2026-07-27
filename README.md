# Diffusion Molecular Gen — Toy DDPM → GEOM-QM9 Conformers

Learn the three diffusion equations on 2D points, then generate molecular
conformers with a graph-conditioned EGNN and score them against RDKit ETKDG
using the standard COV/MAT protocol.

## Layout

| File | Role |
|------|------|
| `toy_diffusion.py` | Phase 0 — 2D DDPM on two-moons |
| `eval_covmat.py` | Kabsch RMSD + COV/MAT harness |
| `data_geom.py` | GEOM-QM9 loader |
| `run_baseline.py` | ETKDG / ETKDG+MMFF baseline table |
| `egnn.py` | E(n) equivariant coordinate denoiser |
| `test_equivariance.py` | Rotation / translation checks |
| `train_conformer.py` | DDPM training on GEOM-QM9 |
| `sample_conformers.py` | Generate 2× conformers + COV/MAT |
| `validate_energy.py` | MMFF energy-gap plot |
| `00-config.py` | All tunables |

## Data

```bash
cd /mnt/c/mnt/00-diffusion-molecular-gen
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python download_geom_data.py
```

Places Zenodo Align-Your-Structures GEOM-QM9 pickles under `data/GEOM/QM9/`.
(Alternatively: GeoDiff Google Drive linked from https://github.com/MinkaiXu/GeoDiff)

## Run order

```bash
cd /mnt/c/mnt/00-diffusion-molecular-gen
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python toy_diffusion.py
```

```bash
cd /mnt/c/mnt/00-diffusion-molecular-gen
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python eval_covmat.py
```

```bash
cd /mnt/c/mnt/00-diffusion-molecular-gen
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python test_equivariance.py
```

```bash
cd /mnt/c/mnt/00-diffusion-molecular-gen
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python run_baseline.py
```

```bash
cd /mnt/c/mnt/00-diffusion-molecular-gen
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python train_conformer.py
```

```bash
cd /mnt/c/mnt/00-diffusion-molecular-gen
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python sample_conformers.py
```

```bash
cd /mnt/c/mnt/00-diffusion-molecular-gen
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python validate_energy.py
```

Outputs land in `results/`. Tunables in `00-config.py`.
