"""data_geom.py — GEOM-QM9 loader for conformer generation.

Expects GeoDiff / ConfGF-style preprocessed pickles (or the Zenodo
Align-Your-Structures dict pickles) under GEOM_DATA_DIR from 00-config.py.

Accepted filenames per split (first match wins):
  train: train.pkl | GEOM-QM9_Train.pkl | qm9_train.pkl
  val:   val.pkl   | GEOM-QM9_Val.pkl   | qm9_val.pkl
  test:  test.pkl  | GEOM-QM9_Test_Actual_compat.pkl | qm9_test.pkl | test_data.pkl

Each entry becomes a molecule dict:
  {
    smiles, mol (RDKit), atom_types (Z,), edge_index (2,E), edge_type (E,),
    ref_coords: list of (N_heavy, 3) float64 arrays,
    n_ref,
  }

Heavy-atom coords only — matches the COV/MAT protocol.
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np
from rdkit import Chem

_cfg = SourceFileLoader(
    "config",
    str(Path(__file__).resolve().parent / "00-config.py"),
).load_module()

GEOM_DATA_DIR = _cfg.GEOM_DATA_DIR
ATOM_TYPES = _cfg.ATOM_TYPES

SPLIT_CANDIDATES = {
    "train": ("train.pkl", "GEOM-QM9_Train.pkl", "qm9_train.pkl"),
    "val": ("val.pkl", "GEOM-QM9_Val.pkl", "qm9_val.pkl"),
    "test": (
        "test.pkl",
        "GEOM-QM9_Test_Actual_compat.pkl",
        "qm9_test.pkl",
        "test_data.pkl",
    ),
}


def _resolve_split_path(split: str) -> Path:
    if split not in SPLIT_CANDIDATES:
        raise ValueError(f"Unknown split {split!r}; expected one of {list(SPLIT_CANDIDATES)}")
    if not GEOM_DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"GEOM data directory missing: {GEOM_DATA_DIR}\n"
            "Download GeoDiff preprocessed GEOM-QM9 (Google Drive linked from "
            "https://github.com/MinkaiXu/GeoDiff) or the Zenodo Align-Your-Structures "
            "pickles, then place train/val/test .pkl files under that directory."
        )
    for name in SPLIT_CANDIDATES[split]:
        path = GEOM_DATA_DIR / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No pickle found for split={split!r} under {GEOM_DATA_DIR}.\n"
        f"Tried: {SPLIT_CANDIDATES[split]}"
    )


def _as_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _get_field(obj, *names):
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            return getattr(obj, n)
    raise KeyError(f"Object missing all of {names}: type={type(obj)}")


def _rdkit_mol(obj):
    for key in ("rdmol", "mol", "molecule"):
        if isinstance(obj, dict) and key in obj and obj[key] is not None:
            return Chem.Mol(obj[key])
        if hasattr(obj, key):
            val = getattr(obj, key)
            if val is not None:
                return Chem.Mol(val)
    smiles = None
    if isinstance(obj, dict) and "smiles" in obj:
        smiles = obj["smiles"]
    elif hasattr(obj, "smiles"):
        smiles = obj.smiles
    if smiles is None:
        raise KeyError("Entry has neither rdmol/mol nor smiles")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles}")
    return mol


def _heavy_mask_from_atom_types(atom_types: np.ndarray) -> np.ndarray:
    return atom_types != 1  # drop hydrogens


def _heavy_coords_from_pos(pos: np.ndarray, atom_types: np.ndarray) -> np.ndarray:
    mask = _heavy_mask_from_atom_types(atom_types)
    heavy = pos[mask]
    if heavy.ndim != 2 or heavy.shape[1] != 3:
        raise ValueError(f"Expected (N,3) heavy coords, got shape {heavy.shape}")
    return np.asarray(heavy, dtype=np.float64)


def _bond_graph_from_mol(mol_heavy: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    """Build undirected bond edge_index / edge_type from a heavy-atom-only mol."""
    src, dst, etypes = [], [], []
    for bond in mol_heavy.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = int(bond.GetBondTypeAsDouble())  # 1,2,3,1.5->1
        # Map aromatic (1.5) to code 4; single/double/triple stay 1/2/3
        if abs(bond.GetBondTypeAsDouble() - 1.5) < 1e-6:
            bt = 4
        else:
            bt = int(round(bond.GetBondTypeAsDouble()))
        src.extend([i, j])
        dst.extend([j, i])
        etypes.extend([bt, bt])
    if len(src) == 0:
        # disconnected single-atom molecules: self-loop so message passing works
        n = mol_heavy.GetNumAtoms()
        if n == 0:
            raise ValueError("Molecule has 0 heavy atoms")
        edge_index = np.stack([np.arange(n), np.arange(n)], axis=0).astype(np.int64)
        edge_type = np.ones(n, dtype=np.int64)
        return edge_index, edge_type
    edge_index = np.stack([np.asarray(src), np.asarray(dst)], axis=0).astype(np.int64)
    edge_type = np.asarray(etypes, dtype=np.int64)
    return edge_index, edge_type


def _group_key(obj) -> str:
    """Group conformers of the same molecule.

    Prefer SMILES. When GeoDiff atom_type is present, append its signature so
    identical SMILES with different atomizations (e.g. charge/H layout) do not
    get merged — that mismatch previously crashed train loading.
    """
    if isinstance(obj, dict):
        if "smiles" in obj:
            base = str(obj["smiles"])
        elif "idx" in obj:
            base = f"idx:{obj['idx']}"
        else:
            raise KeyError("Cannot group entry: no smiles or idx")
    elif hasattr(obj, "smiles") and obj.smiles is not None:
        base = str(obj.smiles)
    elif hasattr(obj, "idx"):
        base = f"idx:{obj.idx}"
    else:
        raise KeyError("Cannot group entry: no smiles or idx")

    z = _try_atom_types_full(obj)
    if z is not None:
        sig = ",".join(str(int(v)) for v in z.tolist())
        return f"{base}||z:{sig}"
    return base


def _strip_all_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    """Remove every Z==1 atom (including explicit H that RemoveHs keeps)."""
    rw = Chem.RWMol(mol)
    to_del = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1]
    for idx in sorted(to_del, reverse=True):
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    if out.GetNumAtoms() == 0:
        raise ValueError("Molecule has 0 heavy atoms after stripping hydrogens")
    # Rebuild ring info after atom deletion (needed for MMFF later)
    Chem.FastFindRings(out)
    return out


def _heavy_mol_matching_mask(mol: Chem.Mol, mask: np.ndarray) -> Chem.Mol:
    """Delete atoms where mask is False, preserving relative order of survivors.

    Used so RDKit mol atom order matches GeoDiff pickle heavy-atom order
    (Z!=1 mask on atom_type), which Chem.RemoveHs does not guarantee when
    explicit hydrogens remain after RemoveHs.
    """
    if mask.ndim != 1:
        raise ValueError(f"mask must be 1-D, got shape {mask.shape}")
    if mol.GetNumAtoms() != len(mask):
        raise ValueError(
            f"mol has {mol.GetNumAtoms()} atoms but mask length is {len(mask)}"
        )
    rw = Chem.RWMol(mol)
    for i in reversed(range(len(mask))):
        if not bool(mask[i]):
            rw.RemoveAtom(i)
    out = rw.GetMol()
    if out.GetNumAtoms() != int(mask.sum()):
        raise ValueError(
            f"After mask delete, mol has {out.GetNumAtoms()} atoms, "
            f"expected {int(mask.sum())}"
        )
    Chem.FastFindRings(out)
    return out


def _remap_edges_to_heavy(
    edge_index: np.ndarray,
    edge_type: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep edges with both endpoints heavy; remap indices into heavy-only space."""
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must be (2, E), got {edge_index.shape}")
    if edge_type.ndim != 1 or edge_type.shape[0] != edge_index.shape[1]:
        raise ValueError(
            f"edge_type length {edge_type.shape} != n_edges {edge_index.shape[1]}"
        )
    src, dst = edge_index[0], edge_index[1]
    keep = mask[src] & mask[dst]
    old_to_new = {int(o): n for n, o in enumerate(np.where(mask)[0])}
    if int(keep.sum()) == 0:
        n = int(mask.sum())
        if n == 0:
            raise ValueError("No heavy atoms for edge remap")
        # Single-atom (or fully disconnected after H drop): self-loops
        ei = np.stack([np.arange(n), np.arange(n)], axis=0).astype(np.int64)
        et = np.ones(n, dtype=np.int64)
        return ei, et
    src_h = np.asarray([old_to_new[int(s)] for s in src[keep]], dtype=np.int64)
    dst_h = np.asarray([old_to_new[int(d)] for d in dst[keep]], dtype=np.int64)
    et_h = edge_type[keep].astype(np.int64)
    return np.stack([src_h, dst_h], axis=0), et_h


def _try_atom_types_full(obj) -> np.ndarray | None:
    try:
        atom_types_full = _as_numpy(
            _get_field(obj, "atom_type", "atom_types", "z")
        ).astype(np.int64)
        if atom_types_full.ndim != 1:
            atom_types_full = atom_types_full.reshape(-1)
        return atom_types_full
    except KeyError:
        return None


def _heavy_coords_from_rdmol(mol: Chem.Mol) -> list[np.ndarray]:
    """Extract heavy-atom coords from every conformer on an RDKit mol."""
    mol_h = Chem.Mol(mol)
    if mol_h.GetNumConformers() == 0:
        return []
    # Strip ALL Z==1 (RemoveHs can leave explicit H on radicals / odd valence)
    mol_noh = _strip_all_hydrogens(mol_h)
    out = []
    for conf in mol_noh.GetConformers():
        out.append(np.asarray(conf.GetPositions(), dtype=np.float64))
    return out


def _coords_from_entry(obj, atom_types_full: np.ndarray | None) -> list[np.ndarray]:
    """Return list of heavy-atom (N,3) coords from one pickle entry."""
    # Explicit position tensors (GeoDiff / train format)
    has_pos = (isinstance(obj, dict) and ("pos" in obj or "pos_ref" in obj)) or hasattr(obj, "pos")
    if has_pos and atom_types_full is not None:
        if (isinstance(obj, dict) and "pos_ref" in obj) or hasattr(obj, "pos_ref"):
            poses = _as_numpy(_get_field(obj, "pos_ref"))
        else:
            poses = _as_numpy(_get_field(obj, "pos", "positions", "coords"))
        if poses.ndim == 3:
            return [_heavy_coords_from_pos(poses[k], atom_types_full) for k in range(poses.shape[0])]
        return [_heavy_coords_from_pos(poses, atom_types_full)]

    # Test-compat format: only smiles + rdmol (conformers live on the mol)
    mol = _rdkit_mol(obj)
    coords = _heavy_coords_from_rdmol(mol)
    if len(coords) == 0:
        raise ValueError("Entry has neither pos tensors nor RDKit conformers")
    return coords


def _parse_geodiff_group(key: str, items: list) -> dict:
    """Build one molecule dict from GeoDiff-style entries (atom_type + pos + edges)."""
    first = items[0]
    atom_types_full = _try_atom_types_full(first)
    if atom_types_full is None:
        raise KeyError(f"GeoDiff group {key!r} missing atom_type")
    mask = _heavy_mask_from_atom_types(atom_types_full)
    atom_types = atom_types_full[mask].astype(np.int64)
    if atom_types.size == 0:
        raise ValueError(f"GeoDiff group {key!r} has 0 heavy atoms")

    edge_index_full = _as_numpy(_get_field(first, "edge_index")).astype(np.int64)
    edge_type_full = _as_numpy(_get_field(first, "edge_type")).astype(np.int64)
    if edge_index_full.shape[0] != 2 and edge_index_full.shape[1] == 2:
        edge_index_full = edge_index_full.T
    edge_index, edge_type = _remap_edges_to_heavy(edge_index_full, edge_type_full, mask)

    ref_coords: list[np.ndarray] = []
    for obj in items:
        z = _try_atom_types_full(obj)
        if z is None or z.shape != atom_types_full.shape or not np.array_equal(z, atom_types_full):
            raise ValueError(
                f"Inconsistent atom_type within group {key!r}"
            )
        ref_coords.extend(_coords_from_entry(obj, atom_types_full))

    unique: list[np.ndarray] = []
    for c in ref_coords:
        if c.shape[0] != atom_types.shape[0]:
            raise ValueError(
                f"Coord shape {c.shape} != n_heavy={atom_types.shape[0]} for key={key}"
            )
        if not any(np.allclose(c, u, atol=1e-4) for u in unique):
            unique.append(c)
    if len(unique) == 0:
        raise ValueError(f"No reference conformers for molecule key={key}")

    mol = _rdkit_mol(first)
    if mol.GetNumAtoms() == len(mask):
        mol_heavy = _heavy_mol_matching_mask(mol, mask)
    else:
        # Fallback when rdmol atom count != pickle atom_type length
        mol_heavy = _strip_all_hydrogens(mol)
        if mol_heavy.GetNumAtoms() != atom_types.shape[0]:
            raise ValueError(
                f"Cannot align RDKit mol to pickle heavy atoms for key={key}: "
                f"rdkit_heavy={mol_heavy.GetNumAtoms()} pickle_heavy={atom_types.shape[0]}"
            )

    smiles = Chem.MolToSmiles(mol_heavy)
    return {
        "smiles": smiles,
        "mol": mol_heavy,
        "atom_types": atom_types,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "ref_coords": unique,
        "n_ref": len(unique),
    }


def _parse_rdkit_group(key: str, items: list) -> dict:
    """Build one molecule dict from test-compat entries (rdmol conformers only)."""
    first = items[0]
    mol = _rdkit_mol(first)
    mol_heavy = _strip_all_hydrogens(mol)
    atom_types = np.asarray(
        [a.GetAtomicNum() for a in mol_heavy.GetAtoms()], dtype=np.int64
    )
    if np.any(atom_types == 1):
        raise ValueError(f"Explicit H survived strip for key={key}")

    ref_coords: list[np.ndarray] = []
    for obj in items:
        ref_coords.extend(_coords_from_entry(obj, None))

    unique: list[np.ndarray] = []
    for c in ref_coords:
        if c.shape[0] != atom_types.shape[0]:
            continue
        if not any(np.allclose(c, u, atol=1e-4) for u in unique):
            unique.append(c)
    if len(unique) == 0:
        raise ValueError(
            f"No reference conformers for molecule key={key} "
            f"(had {len(ref_coords)} raw coords, n_heavy={atom_types.shape[0]})"
        )

    edge_index, edge_type = _bond_graph_from_mol(mol_heavy)
    smiles = Chem.MolToSmiles(mol_heavy)
    return {
        "smiles": smiles,
        "mol": mol_heavy,
        "atom_types": atom_types,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "ref_coords": unique,
        "n_ref": len(unique),
    }


def _parse_entries(raw) -> list[dict]:
    """Normalize a loaded pickle into a list of molecule dicts with ref_coords."""
    if isinstance(raw, dict):
        if all(k in raw for k in ("train", "val", "test")):
            raise ValueError(
                "Pickle looks like a full split dict; pass the per-split file instead."
            )
        first_val = next(iter(raw.values()), None)
        if isinstance(first_val, list):
            raw = [item for v in raw.values() for item in v]
        else:
            raw = list(raw.values())

    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"Expected list/tuple of molecule entries, got {type(raw)}")

    groups: dict[str, list] = defaultdict(list)
    for obj in raw:
        groups[_group_key(obj)].append(obj)

    molecules = []
    for key, items in groups.items():
        first = items[0]
        has_geodiff = (
            _try_atom_types_full(first) is not None
            and (
                (isinstance(first, dict) and ("pos" in first or "pos_ref" in first))
                or hasattr(first, "pos")
            )
            and (
                (isinstance(first, dict) and "edge_index" in first)
                or hasattr(first, "edge_index")
            )
        )
        if has_geodiff:
            molecules.append(_parse_geodiff_group(key, items))
        else:
            molecules.append(_parse_rdkit_group(key, items))
    return molecules


def load_split(name: str = "test") -> list[dict]:
    """Load a GEOM-QM9 split and return a list of molecule dicts."""
    path = _resolve_split_path(name)
    with open(path, "rb") as f:
        raw = pickle.load(f)
    molecules = _parse_entries(raw)
    if len(molecules) == 0:
        raise ValueError(f"Split {name!r} from {path} produced 0 molecules")
    print(f"Loaded {name}: {len(molecules)} molecules from {path}")
    return molecules


def atom_type_to_index(atom_types: np.ndarray) -> np.ndarray:
    """Map atomic numbers to indices in ATOM_TYPES. Fails on unknown Z."""
    lookup = {z: i for i, z in enumerate(ATOM_TYPES)}
    out = np.empty(len(atom_types), dtype=np.int64)
    for i, z in enumerate(atom_types):
        if int(z) not in lookup:
            raise KeyError(
                f"Atomic number {z} not in ATOM_TYPES={ATOM_TYPES}. "
                "Update 00-config.py ATOM_TYPES if your split includes it."
            )
        out[i] = lookup[int(z)]
    return out


if __name__ == "__main__":
    for split in ("test", "val", "train"):
        try:
            mols = load_split(split)
            n_ref = [m["n_ref"] for m in mols]
            print(
                f"  {split}: n={len(mols)}  "
                f"ref_confs mean={np.mean(n_ref):.1f} max={np.max(n_ref)}"
            )
            m0 = mols[0]
            print(
                f"  example smiles={m0['smiles']}  "
                f"n_heavy={len(m0['atom_types'])}  n_ref={m0['n_ref']}"
            )
        except FileNotFoundError as e:
            print(f"  {split}: NOT FOUND — {e}")
