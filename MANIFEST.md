# MANIFEST — diffusion-molecular-gen

**Original path:** `C:\mnt\00-diffusion-molecular-gen`

Trimmed copy for public GitHub. Originals were not modified.

## Kept

- Source / docs / config under this tree (~36 files, ~11 source)
- README, requirements/pyproject when present
- Small results / figures within the 10 MB / file and 20 MB results caps

## Dropped (this packaging pass or prior staging)

- `results/generated_conformers.pkl` (11.2 MB) — over 10 MB cap
- `results/train_conformer.log` (13.9 MB) — over 10 MB cap
- `results/train_loss_history.json` (18.4 MB) — over 10 MB cap

## Policy

- Max 10 MB per file
- No model weights / large pkl / archives unless explicitly kept
- No `.git` from originals (fresh `git init` here)
