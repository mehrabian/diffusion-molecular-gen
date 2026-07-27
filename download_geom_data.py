"""download_geom_data.py — fetch Zenodo Align-Your-Structures GEOM-QM9 pickles.

Downloads the public tar (~593 MB), extracts QM9 train/val/test into
data/GEOM/QM9/ as expected by data_geom.py.
"""

from __future__ import annotations

import tarfile
import urllib.request
from importlib.machinery import SourceFileLoader
from pathlib import Path

_cfg = SourceFileLoader(
    "config",
    str(Path(__file__).resolve().parent / "00-config.py"),
).load_module()

GEOM_DATA_DIR = _cfg.GEOM_DATA_DIR
DOWNLOADS = _cfg.DATA_DIR / "downloads"
ZENODO_URL = (
    "https://zenodo.org/api/records/19711753/files/"
    "align-your-structures-conformer-pkls-v1.tar.gz/content"
)
TAR_NAME = "align-your-structures-conformer-pkls-v1.tar.gz"
QM9_MEMBERS = (
    "processed_input_data/GEOM-QM9/GEOM-QM9_Train.pkl",
    "processed_input_data/GEOM-QM9/GEOM-QM9_Val.pkl",
    "processed_input_data/GEOM-QM9/GEOM-QM9_Test_Actual_compat.pkl",
)


def main() -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    GEOM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = DOWNLOADS / TAR_NAME
    if not tar_path.is_file():
        print(f"Downloading {ZENODO_URL}")
        print(f"  -> {tar_path}")
        urllib.request.urlretrieve(ZENODO_URL, tar_path)
    else:
        print(f"Using existing {tar_path}")

    print(f"Extracting QM9 pickles into {GEOM_DATA_DIR}")
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in QM9_MEMBERS:
            info = tar.getmember(member)
            info.name = Path(member).name  # flatten into GEOM_DATA_DIR
            tar.extract(info, path=GEOM_DATA_DIR)
            print(f"  extracted {info.name}")

    for name in (
        "GEOM-QM9_Train.pkl",
        "GEOM-QM9_Val.pkl",
        "GEOM-QM9_Test_Actual_compat.pkl",
    ):
        path = GEOM_DATA_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"Expected file missing after extract: {path}")
        print(f"OK {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
