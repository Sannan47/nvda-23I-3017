"""Restore DVC-tracked data from the packaged local remote without needing the dvc CLI.

Equivalent to `dvc pull` against the `localstore` remote (`dvc-storage/`): reads the md5 from each
`*.dvc` file, copies the content-addressed object to its output path and verifies the md5.
Used in the Docker build and in CI, where a fresh clone has only the .dvc metadata.

Usage: python scripts/materialize_data.py [--dvc-file data/nvda.csv.dvc] [--storage dvc-storage]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path


def _read_md5(dvc_file: Path) -> tuple[str, str]:
    md5 = path = None
    for raw in dvc_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip().lstrip("- ").strip()
        if line.startswith("md5:"):
            md5 = line.split(":", 1)[1].strip()
        elif line.startswith("path:"):
            path = line.split(":", 1)[1].strip()
    if not md5 or not path:
        raise ValueError(f"could not parse md5/path from {dvc_file}")
    return md5, path


def materialize(dvc_file: Path, storage: Path) -> Path:
    md5, rel = _read_md5(dvc_file)
    out = dvc_file.parent / rel
    if out.exists() and hashlib.md5(out.read_bytes()).hexdigest() == md5:
        return out
    obj = storage / "files" / "md5" / md5[:2] / md5[2:]
    if not obj.exists():
        raise FileNotFoundError(f"DVC object {obj} not found")
    shutil.copyfile(obj, out)
    got = hashlib.md5(out.read_bytes()).hexdigest()
    if got != md5:
        raise ValueError(f"md5 mismatch for {out}: expected {md5}, got {got}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dvc-file", default="data/nvda.csv.dvc")
    ap.add_argument("--storage", default="dvc-storage")
    a = ap.parse_args()
    out = materialize(Path(a.dvc_file), Path(a.storage))
    print(f"materialized {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
