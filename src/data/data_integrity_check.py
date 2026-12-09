"""EcoHolo-6G Phase 1, Week 2 — dataset integrity checker.

Verifies the files recorded in ``research/dataset_metadata.csv``:

* file exists, size matches the recorded size;
* checksum matches (SHA-256 for DALES 2 / 8iVFB / SemanticKITTI labels,
  MD5 for TreeSatAI, as published by the distribution APIs);
* header/magic-byte validation (``LASF`` for LAZ/LAS, ``PK`` for ZIP,
  ``%PDF`` for PDF, ``ply`` for PLY);
* ZIP archives open and pass ``testzip`` (CRC check);
* a sample of each LAZ tile loads through ``laspy`` and yields a
  non-empty point cloud with labels in the DALES 2 range (0-14).

Usable as a library (``check_metadata``, ``check_file``) and as a CLI::

    python -m src.data.data_integrity_check
    python -m src.data.data_integrity_check --metadata research/dataset_metadata.csv
    python -m src.data.data_integrity_check --sample-load 2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = PROJECT_ROOT / "research" / "dataset_metadata.csv"

LAS_MAGIC = b"LASF"
ZIP_MAGIC = b"PK"
PDF_MAGIC = b"%PDF"
PLY_MAGIC = b"ply"


def _hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_magic(path: Path) -> str | None:
    """Return an error string if the header/magic bytes are wrong."""
    suffix = path.suffix.lower()
    with open(path, "rb") as fh:
        head = fh.read(16)
    if suffix in (".laz", ".las") and head[:4] != LAS_MAGIC:
        return f"bad LAS magic {head[:4]!r}"
    if suffix == ".zip" and head[:2] != ZIP_MAGIC:
        return f"bad ZIP magic {head[:2]!r}"
    if suffix == ".pdf" and head[:4] != PDF_MAGIC:
        return f"bad PDF magic {head[:4]!r}"
    if suffix == ".ply" and not head.startswith(PLY_MAGIC):
        return f"bad PLY magic {head[:4]!r}"
    return None


def check_zip(path: Path) -> str | None:
    """Return an error string if the ZIP is corrupt."""
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
            if bad is not None:
                return f"CRC failure in member {bad!r}"
            _ = zf.namelist()
    except zipfile.BadZipFile as exc:
        return f"not a valid ZIP: {exc}"
    return None


def check_laz_sample(path: Path) -> str | None:
    """Load a LAZ/LAS header + first chunk; return an error string or None."""
    try:
        import laspy
    except ImportError:
        return "laspy not installed; cannot sample-load"
    try:
        with laspy.open(path) as fh:
            header = fh.header
            if header.point_count == 0:
                return "header reports 0 points"
            las = fh.read()
    except Exception as exc:  # noqa: BLE001 - any load failure is a finding
        return f"laspy load failed: {exc}"
    labels = set(int(v) for v in np.unique(las.classification))
    if not labels.issubset(set(range(15))):
        return f"labels outside DALES 2 range 0-14: {sorted(labels)}"
    if len(las.x) == 0:
        return "loaded 0 points"
    return None


def check_file(path: Path, expected_size: int | None = None,
               expected_checksum: str | None = None,
               checksum_type: str = "sha256",
               sample_load: bool = False) -> list[str]:
    """Check one file; returns a list of problems (empty = OK)."""
    problems: list[str] = []
    if not path.exists():
        return [f"missing: {path}"]
    if expected_size is not None and path.stat().st_size != expected_size:
        problems.append(
            f"size mismatch: got {path.stat().st_size}, "
            f"expected {expected_size}")
    magic_problem = check_magic(path)
    if magic_problem:
        problems.append(magic_problem)
    if expected_checksum:
        actual = _hash(path, checksum_type)
        if actual.lower() != expected_checksum.lower():
            problems.append(
                f"{checksum_type} mismatch: got {actual}, "
                f"expected {expected_checksum}")
    if path.suffix.lower() == ".zip":
        zip_problem = check_zip(path)
        if zip_problem:
            problems.append(zip_problem)
    if sample_load and path.suffix.lower() in (".laz", ".las"):
        laz_problem = check_laz_sample(path)
        if laz_problem:
            problems.append(laz_problem)
    return problems


def read_metadata(metadata_path: Path) -> list[dict]:
    with open(metadata_path, newline="") as fh:
        return list(csv.DictReader(fh))


def check_metadata(metadata_path: Path = DEFAULT_METADATA,
                   sample_load: bool = True) -> dict:
    """Check every row of the metadata CSV.

    Returns ``{"ok": [rows], "failed": [(row, problems)], "missing": [...]}``.
    """
    rows = read_metadata(metadata_path)
    result: dict[str, list] = {"ok": [], "failed": [], "missing": []}
    for row in rows:
        path = PROJECT_ROOT / row["path"]
        problems = check_file(
            path,
            expected_size=int(row["size_bytes"]) if row["size_bytes"] else None,
            expected_checksum=row["checksum"] or None,
            checksum_type=row["checksum_type"] or "sha256",
            sample_load=sample_load,
        )
        if any(p.startswith("missing:") for p in problems):
            result["missing"].append((row, problems))
        elif problems:
            result["failed"].append((row, problems))
        else:
            result["ok"].append(row)
    return result


def main(argv: list[str] | None = None) -> int:
    global PROJECT_ROOT  # noqa: PLW0603 - CLI override for testing
    parser = argparse.ArgumentParser(
        description="Verify EcoHolo-6G downloaded datasets.")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--no-sample-load", action="store_true",
                        help="skip the laspy sample load of LAZ tiles")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT,
                        help="project root (metadata paths are relative to it)")
    args = parser.parse_args(argv)

    PROJECT_ROOT = args.root
    if not args.metadata.exists():
        print(f"metadata file not found: {args.metadata}")
        return 2
    result = check_metadata(args.metadata,
                            sample_load=not args.no_sample_load)
    n_total = (len(result["ok"]) + len(result["failed"])
               + len(result["missing"]))
    for row in result["ok"]:
        print(f"OK      {row['path']}")
    for row, problems in result["failed"]:
        print(f"FAILED  {row['path']}")
        for problem in problems:
            print(f"          - {problem}")
    for row, problems in result["missing"]:
        print(f"MISSING {row['path']}")
        for problem in problems:
            print(f"          - {problem}")
    print(f"\n{n_total} files checked: {len(result['ok'])} OK, "
          f"{len(result['failed'])} failed, {len(result['missing'])} missing")
    return 0 if not result["failed"] and not result["missing"] else 1


if __name__ == "__main__":
    sys.exit(main())
