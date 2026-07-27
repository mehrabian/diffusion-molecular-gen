"""Tunable parameters for toy DDPM + GEOM-QM9 conformer generation."""

from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"
GEOM_DATA_DIR = DATA_DIR / "GEOM" / "QM9"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Toy 2D DDPM outputs
OUTPUT_PNG = RESULTS_DIR / "toy_diffusion_result.png"

# Conformer-gen outputs
BASELINE_JSON = RESULTS_DIR / "baseline_etkdg.json"
BASELINE_MMFF_JSON = RESULTS_DIR / "baseline_etkdg_mmff.json"
TRAIN_LOSS_PNG = RESULTS_DIR / "train_loss.png"
COVMAT_COMPARISON_PNG = RESULTS_DIR / "covmat_comparison.png"
ENERGY_GAP_PNG = RESULTS_DIR / "energy_gap.png"
SAMPLE_PKL = RESULTS_DIR / "generated_conformers.pkl"
CHECKPOINT_PATH = CHECKPOINTS_DIR / "egnn_conformer.pt"

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Toy 2D DDPM (Phase 0)
# ---------------------------------------------------------------------------
T_TOY = 200
BETA_START_TOY = 1e-4
BETA_END_TOY = 0.02
HIDDEN_DIM_TOY = 128
TRAIN_STEPS_TOY = 6000
BATCH_SIZE_TOY = 512
LR_TOY = 2e-3
N_SAMPLES_TOY = 2000
SNAPSHOTS = (199, 150, 100, 50, 0)
SCATTER_LIM = 2.5
FIG_DPI = 110

# Backward-compatible aliases used by toy_diffusion.py
T = T_TOY
BETA_START = BETA_START_TOY
BETA_END = BETA_END_TOY
HIDDEN_DIM = HIDDEN_DIM_TOY
TRAIN_STEPS = TRAIN_STEPS_TOY
BATCH_SIZE = BATCH_SIZE_TOY
LR = LR_TOY
N_SAMPLES = N_SAMPLES_TOY

# ---------------------------------------------------------------------------
# GEOM-QM9 data / eval
# ---------------------------------------------------------------------------
# Expected files under GEOM_DATA_DIR (GeoDiff / ConfGF preprocessed, or
# Zenodo Align-Your-Structures dict pickles):
#   train.pkl  (or GEOM-QM9_Train.pkl)
#   val.pkl    (or GEOM-QM9_Val.pkl)
#   test.pkl   (or GEOM-QM9_Test_Actual_compat.pkl)
N_TEST_MOLS = 200
DELTA_QM9 = 0.5          # Angstrom — COV threshold for GEOM-QM9
DELTA_DRUGS = 1.25       # Angstrom — COV threshold for GEOM-Drugs
GEN_MULTIPLIER = 2       # generate 2x as many conformers as references
BASELINE_SEED = 42
BASELINE_OPTIMIZE_MMFF = False

# Atom types present in GEOM-QM9 (atomic numbers)
ATOM_TYPES = (1, 6, 7, 8, 9)  # H, C, N, O, F — heavy-atom eval drops H

# ---------------------------------------------------------------------------
# Conformer EGNN + DDPM (Phases 2–3) — sized for 16–24 GB VRAM
# ---------------------------------------------------------------------------
T_CONF = 1000
BETA_START_CONF = 1e-4
BETA_END_CONF = 0.02
HIDDEN_DIM_CONF = 256
N_LAYERS_CONF = 6
EDGE_DIM = 4             # bond-type embedding size
N_EPOCHS = 300
BATCH_SIZE_CONF = 64
LR_CONF = 1e-4
CHECKPOINT_EVERY = 10
LOG_EVERY = 50
NUM_WORKERS = 0

# ---------------------------------------------------------------------------
# Physical validation (Phase 4)
# ---------------------------------------------------------------------------
ENERGY_N_MOLS = 50
ENERGY_N_CONFS_PER_MOL = 5
ENERGY_SEED = 0
