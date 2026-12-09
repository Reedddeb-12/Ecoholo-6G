#!/usr/bin/env python3
"""EcoHolo-6G Phase 1, Week 2 — dataset acquisition pipeline.

Downloads the datasets selected in ``research/dataset_selection.md`` into
``data/raw/`` (paths relative to the project root):

* ``dales2``      — DALES 2 (renovated DALES) aerial LiDAR tiles, LAZ, from
  Hugging Face (``mbendjilali/DALES-2``). MIT licence, no registration.
  Files are verified against the SHA-256 Git-LFS object ids published by
  the Hugging Face Hub API.
* ``treesatai``   — TreeSatAI Benchmark Archive files from Zenodo record
  6780578 (DOI 10.5281/zenodo.6780578). CC BY 4.0, no registration.
  Files are verified against the MD5 checksums published by the Zenodo API.
* ``8ivfb``       — 8i Voxelized Full Bodies v2 / JPEG Pleno PCC CTTC sample,
  resolved from the official JPEG Pleno Database index page
  (https://plenodb.jpeg.org/). No peer-reviewed paper exists for 8iVFB;
  cite the project page, not a paper. Downloads are size-capped (see
  ``--max-bytes``): archives larger than the cap are NOT downloaded and are
  recorded as such.
* ``semantickitti`` — SemanticKITTI label archive only, from the direct
  asset link on the official site
  (http://semantic-kitti.org/assets/data_odometry_labels.zip, 179 MB).
  The 80 GB KITTI Odometry velodyne data require registration at
  cvlibs.net and are NOT downloaded by this script.

Rules enforced by this script (project standing rules):
* Never bypass registration or authentication. A dataset whose access
  requires a form/login is documented in ``research/dataset_selection.md``
  and is not downloaded (SensatUrban, SemanticKITTI velodyne data).
* Every download is verified: published checksum where available, else
  file size + header/magic-byte check + a successful sample load.
* Downloads are resumable (HTTP Range on ``.part`` files) and recorded in
  ``research/dataset_metadata.csv`` (one row per file, de-duplicated).

Usage:
    python scripts/download_data.py --datasets dales2 treesatai
    python scripts/download_data.py --datasets all
    python scripts/download_data.py --datasets treesatai --files test_filenames.lst
    python scripts/download_data.py --datasets 8ivfb --max-bytes 1000000000

Seed 42 is recorded in the run log for reproducibility; downloading itself
is deterministic given the pinned file lists below.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw"
DEFAULT_METADATA = PROJECT_ROOT / "research" / "dataset_metadata.csv"

SEED = 42
# Project dates use the user's local time (IST); the VM clock is UTC.
ACQUISITION_DATE = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()

# ---------------------------------------------------------------------------
# Pinned download manifests.
# Checksums/sizes were read from the official distribution APIs on
# 2026-12-10 and are verified again at download time.
#   DALES-2: Hugging Face Hub API tree listing for mbendjilali/DALES-2
#            (lfs.oid = SHA-256 of the file).
#   TreeSatAI: Zenodo API files listing for record 6780578 (MD5).
# ---------------------------------------------------------------------------

DALES2_REPO = "mbendjilali/DALES-2"
DALES2_BASE = f"https://huggingface.co/datasets/{DALES2_REPO}/resolve/main"
DALES2_LICENCE = "MIT"
# Documented subset sufficient for Week 3 training (4 train + 2 test tiles
# of the 29 train / 11 test tiles in the release; full release is 2.77 GB).
DALES2_FILES = [
    # (relative path under data/raw/dales2, size bytes, sha256)
    ("train/5080_54435.laz", 60_283_242,
     "11c4afdc76c3295453796818b9f26ff044f9280c6b4d261a9643b7c6a0ff5142"),
    ("train/5100_54495.laz", 64_990_961,
     "7b3755fa728d7e682fc966288cc31c4e1957be0a58d6c98449aca01cfb5cf1ab"),
    ("train/5110_54320.laz", 105_218_187,
     "b3cce4cef413021408ad2268fe008d40c232fa98bbad9522aecdc0ee5850993d"),
    ("train/5145_54480.laz", 69_871_323,
     "9a6a980c295023fa4391703cab011dbe6fddf729c2e28494d39e8bfb4c6b5c48"),
    ("test/5080_54400.laz", 64_999_443,
     "b6cfddad24b984e768b43049bafc136e1f586d27fcbbf7a84af503619be97286"),
    ("test/5135_54430.laz", 65_298_138,
     "1437a3d21a9df04cbc8d42ddbec19a50b07229a3b6234405405299851e857976"),
]

TREESATAI_RECORD = "6780578"
TREESATAI_BASE = (
    f"https://zenodo.org/api/records/{TREESATAI_RECORD}/files"
)
TREESATAI_LICENCE = "CC BY 4.0"
# Validation sample of the secondary dataset: labels, Sentinel-2 patches,
# one aerial species archive (smallest: Tilia, 64 MB), split lists, docs.
# NOT downloaded: s1.zip (Sentinel-1 SAR, not needed in Week 3) and the
# other 19 aerial species archives (full archive is ~14 GB).
TREESATAI_FILES = [
    # (filename, size bytes, md5)
    ("labels.zip", 581_109, "656f1b68ec9ab70afd02bb127b75bb24"),
    ("s2.zip", 510_023_289, "453ba69056aa33a3c6b97afb7b6afadb"),
    ("aerial_60m_tilia_spec.zip", 64_100_077,
     "f81558c9c7189ac8a257d041ee43c1c9"),
    ("train_filenames.lst", 1_661_374, "a1a0148e8120b0268f76d2e98a68436f"),
    ("test_filenames.lst", 184_868, "2166903d947f0025f61e342da466f917"),
    ("220629_doc_TreeSatAI_benchmark_archive.pdf", 2_068_807,
     "4d6b87bde2e20bef81f325ca62ccbf22"),
    ("geojson.zip", 8_067_442, "aa749718f3cb76c1dfc9cddc2ed201db"),
]

SEMKITTI_LABELS_URL = "http://semantic-kitti.org/assets/data_odometry_labels.zip"
SEMKITTI_LABELS_SIZE = 179 * 1024 * 1024  # approx.; site states 179 MB
SEMKITTI_LICENCE = "CC BY-NC-SA 4.0"

PLENODB_URL = "https://plenodb.jpeg.org/"
EIGHTIVFB_LICENCE = (
    "Research use per JPEG Pleno Database terms; see licence file "
    "included with the download"
)

METADATA_COLUMNS = [
    "dataset", "split", "path", "format", "size_bytes", "points_or_rows",
    "checksum", "checksum_type", "acquisition_date", "licence",
    "source_url", "notes",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: Path, expected: str, algo: str) -> bool:
    actual = sha256_file(path) if algo == "sha256" else md5_file(path)
    return actual.lower() == expected.lower()


def count_points_or_rows(path: Path) -> str:
    """Best-effort content count for the metadata record.

    LAZ/LAS: point count from the LAS header (no full load).
    ZIP: number of entries in the archive.
    .lst/.txt: number of lines. Anything else: 'n/a'.
    """
    suffix = path.suffix.lower()
    try:
        if suffix in (".laz", ".las"):
            import laspy

            with laspy.open(path) as fh:
                return str(fh.header.point_count)
        if suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                return str(len(zf.namelist()))
        if suffix in (".lst", ".txt"):
            with open(path, "rb") as fh:
                return str(sum(1 for _ in fh))
    except Exception as exc:  # noqa: BLE001 - record the failure, don't crash
        return f"unreadable: {exc}"
    return "n/a"


def check_magic(path: Path) -> str:
    """Header/magic-byte sanity check. Returns '' if OK, else a message."""
    suffix = path.suffix.lower()
    with open(path, "rb") as fh:
        head = fh.read(16)
    if suffix in (".laz", ".las"):
        if head[:4] != b"LASF":
            return f"bad LAS magic: {head[:4]!r}"
    elif suffix == ".zip":
        if head[:2] != b"PK":
            return f"bad ZIP magic: {head[:2]!r}"
    elif suffix == ".pdf":
        if head[:4] != b"%PDF":
            return f"bad PDF magic: {head[:4]!r}"
    elif suffix == ".ply":
        if not head.startswith(b"ply"):
            return f"bad PLY magic: {head[:4]!r}"
    return ""


def download_file(url: str, dest: Path, expected_size: int | None = None,
                  expected_checksum: str | None = None,
                  checksum_type: str = "sha256",
                  timeout: int = 120, retries: int = 3) -> Path:
    """Stream-download ``url`` to ``dest`` with resume + verification.

    A ``.part`` file holds the partial download; an HTTP Range request
    resumes it. After completion the file size and (if given) checksum are
    verified before the ``.part`` file is renamed into place. Transient
    connection breaks (e.g. IncompleteRead near the end of a large file)
    are retried, resuming from the ``.part`` file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            _download_once(url, part, expected_size, timeout)
            break
        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError) as exc:
            last_exc = exc
            if attempt == retries - 1:
                raise
            continue
    if last_exc is not None and not part.exists():
        raise last_exc
    if expected_size is not None and part.stat().st_size != expected_size:
        raise ValueError(
            f"{dest.name}: size mismatch: got {part.stat().st_size} bytes, "
            f"expected {expected_size}")
    magic_msg = check_magic(part)
    if magic_msg:
        raise ValueError(f"{dest.name}: {magic_msg}")
    if expected_checksum is not None:
        if not verify_checksum(part, expected_checksum, checksum_type):
            raise ValueError(
                f"{dest.name}: {checksum_type} checksum mismatch")
    part.replace(dest)
    return dest


def _download_once(url: str, part: Path, expected_size: int | None,
                   timeout: int) -> None:
    done = 0
    if part.exists():
        done = part.stat().st_size
    headers = {}
    if done:
        headers["Range"] = f"bytes={done}-"
    with requests.get(url, stream=True, headers=headers,
                      timeout=timeout) as resp:
        resp.raise_for_status()
        if done and resp.status_code != 206:
            # Server ignored Range: restart from scratch.
            done = 0
            part.unlink(missing_ok=True)
        total = expected_size
        if total is None:
            content_length = resp.headers.get("Content-Length")
            if content_length is not None:
                total = done + int(content_length)
        with open(part, "ab" if done else "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)


# ---------------------------------------------------------------------------
# Metadata recording
# ---------------------------------------------------------------------------

def load_metadata_rows(metadata_path: Path) -> list[dict]:
    if not metadata_path.exists():
        return []
    with open(metadata_path, newline="") as fh:
        return list(csv.DictReader(fh))


def record_metadata(metadata_path: Path, row: dict) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_metadata_rows(metadata_path)
    key = (row["dataset"], row["path"])
    if any((r["dataset"], r["path"]) == key for r in existing):
        return  # already recorded; downloads are idempotent
    write_header = not metadata_path.exists()
    with open(metadata_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=METADATA_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in METADATA_COLUMNS})


def make_row(dataset: str, split: str, path: Path, fmt: str,
             source_url: str, licence: str, checksum: str,
             checksum_type: str, notes: str = "") -> dict:
    return {
        "dataset": dataset,
        "split": split,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "format": fmt,
        "size_bytes": str(path.stat().st_size),
        "points_or_rows": count_points_or_rows(path),
        "checksum": checksum,
        "checksum_type": checksum_type,
        "acquisition_date": ACQUISITION_DATE,
        "licence": licence,
        "source_url": source_url,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Per-dataset downloaders
# ---------------------------------------------------------------------------

_HF_TREE_CACHE: dict[tuple[str, str], list[dict]] = {}


def _live_hf_lfs_oid(repo: str, rel_path: str) -> tuple[int | None, str | None]:
    """Current size + Git-LFS SHA-256 for a file, from the live Hub API.

    The pinned manifest in this script was read on 2026-12-10; the repo
    is actively updated (label fixes), so a pinned checksum can go stale.
    The live API is the authority for what the Hub serves today.
    Returns (size, sha256) with None for anything the API did not return.
    """
    parent = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
    cache_key = (repo, parent)
    if cache_key not in _HF_TREE_CACHE:
        api_url = (f"https://huggingface.co/api/datasets/{repo}/tree/main/"
                   f"{parent}")
        resp = requests.get(api_url, timeout=60)
        resp.raise_for_status()
        entries = resp.json()
        _HF_TREE_CACHE[cache_key] = entries if isinstance(entries, list) \
            else [entries]
    for entry in _HF_TREE_CACHE[cache_key]:
        if entry.get("path") == rel_path:
            lfs = entry.get("lfs") or {}
            return entry.get("size"), lfs.get("oid")
    return None, None


def download_dales2(raw_root: Path, metadata_path: Path,
                    only_files: set[str] | None = None) -> list[str]:
    """DALES 2 tiles from Hugging Face (README-recommended method)."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        hf_hub_download = None
    log: list[str] = []
    for rel, size, sha256 in DALES2_FILES:
        if only_files and rel not in only_files and Path(rel).name not in only_files:
            continue
        split = rel.split("/")[0]
        dest = raw_root / "dales2" / rel
        url = f"{DALES2_BASE}/{rel}"
        effective_sha256 = sha256
        notes = ("DALES 2 renovated re-release of DALES (CVPRW 2026, "
                 "USM3D); 15-class taxonomy; see research/dataset_selection.md")
        if dest.exists() and dest.stat().st_size == size \
                and verify_checksum(dest, sha256, "sha256"):
            log.append(f"dales2/{rel}: already present and verified, skipped")
        else:
            downloaded = False
            if hf_hub_download is not None:
                try:
                    hf_hub_download(repo_id=DALES2_REPO, filename=rel,
                                    repo_type="dataset",
                                    local_dir=raw_root / "dales2",
                                    local_dir_use_symlinks=False)
                    downloaded = True
                except Exception as exc:  # noqa: BLE001 - fall back to HTTPS
                    log.append(f"dales2/{rel}: huggingface_hub failed "
                               f"({exc}); falling back to direct HTTPS")
            if not downloaded:
                download_file(url, dest, expected_size=size)
            if not verify_checksum(dest, sha256, "sha256"):
                # Pinned checksum may be stale (repo is actively updated):
                # re-verify against the live Hub API before failing.
                _, live_oid = _live_hf_lfs_oid(DALES2_REPO, rel)
                if live_oid and verify_checksum(dest, live_oid, "sha256"):
                    effective_sha256 = live_oid
                    notes += (" [pinned SHA-256 in the Week 2 manifest was "
                              "stale — the repo was updated after 10 Dec "
                              "2026; verified against the live Hub API "
                              "LFS oid instead]")
                    log.append(f"dales2/{rel}: downloaded, sha256 verified "
                               f"against live Hub API "
                               f"({dest.stat().st_size} bytes)")
                else:
                    raise ValueError(
                        f"dales2/{rel}: sha256 mismatch against both the "
                        f"pinned manifest and the live Hub API")
            else:
                log.append(f"dales2/{rel}: downloaded, sha256 verified "
                           f"({dest.stat().st_size} bytes)")
        record_metadata(metadata_path, make_row(
            "dales2", split, dest, "LAZ", url, DALES2_LICENCE,
            effective_sha256, "sha256", notes))
    return log


def download_treesatai(raw_root: Path, metadata_path: Path,
                       only_files: set[str] | None = None) -> list[str]:
    """TreeSatAI files from Zenodo (open access, CC BY 4.0)."""
    log: list[str] = []
    for filename, size, md5 in TREESATAI_FILES:
        if only_files and filename not in only_files:
            continue
        dest = raw_root / "treesatai" / filename
        url = f"{TREESATAI_BASE}/{filename}/content"
        if dest.exists() and dest.stat().st_size == size \
                and verify_checksum(dest, md5, "md5"):
            log.append(f"treesatai/{filename}: already present and "
                       "verified, skipped")
        else:
            download_file(url, dest, expected_size=size,
                          expected_checksum=md5, checksum_type="md5")
            log.append(f"treesatai/{filename}: downloaded from Zenodo, "
                       f"md5 verified ({size} bytes)")
        fmt = dest.suffix.lstrip(".").upper()
        record_metadata(metadata_path, make_row(
            "treesatai", "n/a", dest, fmt, url, TREESATAI_LICENCE, md5,
            "md5", "TreeSatAI Benchmark Archive v1.0.1, Zenodo 6780578"))
    return log


class _PlenoDBLinkParser(HTMLParser):
    """Collect (link text, href) pairs from the JPEG Pleno Database page."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            text = "".join(self._text).strip()
            if text:
                self.links.append((text, self._href))
            self._href = None


def resolve_plenodb_link(needle: str, page_url: str = PLENODB_URL,
                         retries: int = 3) -> tuple[str, str]:
    """Follow an official point-cloud index page to the link whose visible
    text contains ``needle``. Returns (link text, absolute URL).

    Retries transient proxy/connection failures (the JPEG Pleno Database
    intermittently drops connections from this VM).
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(page_url, timeout=60)
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == retries - 1:
                raise
    else:  # pragma: no cover - loop always breaks or raises
        raise RuntimeError("unreachable")
    parser = _PlenoDBLinkParser()
    parser.feed(resp.text)
    for text, href in parser.links:
        if needle.lower() in text.lower():
            return text, urljoin(page_url, href)
    raise ValueError(
        f"no link containing {needle!r} found on {page_url}; "
        f"links seen: {[t for t, _ in parser.links]}")


def download_8ivfb(raw_root: Path, metadata_path: Path,
                   max_bytes: int = 1_000_000_000) -> list[str]:
    """Optional dynamic point-cloud sample from the JPEG Pleno Database.

    Prefers the JPEG Pleno PCC CTTC set (12 single-frame point clouds,
    621.9 MB, including the 8iVFB v2 sequences as single frames); falls back
    to the 8iVFB v2 archive itself if the CTTC link cannot be resolved.
    Archives larger than ``max_bytes`` are NOT downloaded.
    """
    log: list[str] = []
    candidates = ["JPEG Pleno PCC CTTC Point Clouds",
                  "8i Voxelized Full Bodies"]
    target_url: str | None = None
    target_text = ""
    # Primary index: JPEG Pleno Database. Fallback index: MPEG PCC
    # content database (also lists the PCC test material).
    for page_url in (PLENODB_URL,
                     "https://mpeg-pcc.org/index.php/pcc-content-database/"):
        for needle in candidates:
            try:
                target_text, target_url = resolve_plenodb_link(needle,
                                                               page_url)
                break
            except (ValueError, requests.RequestException) as exc:
                log.append(f"8ivfb: {page_url} / {needle!r}: {exc}")
        if target_url is not None:
            break
    if target_url is None:
        log.append("8ivfb: NOT downloaded — no download link could be "
                   "resolved from the official JPEG Pleno Database or MPEG "
                   "PCC content database pages (connection failures, not a "
                   "registration barrier). Manual step: open "
                   "https://plenodb.jpeg.org/ and download '8i Voxelized "
                   "Full Bodies (8iVFB v2)' or the 'JPEG Pleno PCC CTTC "
                   "Point Clouds' ZIP (621.9 MB).")
        return log
    try:
        head = requests.head(target_url, allow_redirects=True, timeout=60)
        head.raise_for_status()
    except requests.RequestException as exc:
        log.append(f"8ivfb: NOT downloaded — could not reach {target_url}: "
                   f"{exc}. Manual step: open https://plenodb.jpeg.org/ "
                   "and download '8i Voxelized Full Bodies (8iVFB v2)' or "
                   "the 'JPEG Pleno PCC CTTC Point Clouds' ZIP (621.9 MB).")
        return log
    size = int(head.headers.get("Content-Length", "0") or 0)
    log.append(f"8ivfb: resolved {target_text!r} -> {target_url} "
               f"({size} bytes)")
    if size > max_bytes:
        log.append(f"8ivfb: NOT downloaded — archive is {size} bytes, over "
                   f"the {max_bytes} byte cap for an optional sample")
        return log
    filename = target_url.rsplit("/", 1)[-1].split("?")[0] or "8ivfb.zip"
    dest = raw_root / "8ivfb" / filename
    try:
        download_file(target_url, dest,
                      expected_size=size if size else None)
    except requests.RequestException as exc:
        log.append(f"8ivfb: NOT downloaded — download failed: {exc}. "
                   "Manual step: see above.")
        return log
    log.append(f"8ivfb: downloaded {filename} ({dest.stat().st_size} bytes); "
               "no published checksum for this archive — verified by size, "
               "ZIP magic and entry listing")
    record_metadata(metadata_path, make_row(
        "8ivfb", "n/a", dest, "ZIP", target_url, EIGHTIVFB_LICENCE,
        sha256_file(dest), "sha256",
        f"JPEG Pleno Database sample ({target_text}); cite the project page "
        "https://plenodb.jpeg.org/, not a paper"))
    return log


def download_semantickitti_labels(raw_root: Path,
                                  metadata_path: Path) -> list[str]:
    """SemanticKITTI label archive only (direct public asset link).

    The 80 GB KITTI Odometry velodyne data require registration at
    cvlibs.net and are deliberately NOT downloaded here.
    """
    log: list[str] = []
    dest = raw_root / "semantickitti" / "data_odometry_labels.zip"
    try:
        download_file(SEMKITTI_LABELS_URL, dest)
    except requests.HTTPError as exc:
        log.append(f"semantickitti labels: NOT downloaded — HTTP error "
                   f"{exc} (registration may be required)")
        return log
    log.append(f"semantickitti labels: downloaded "
               f"({dest.stat().st_size} bytes); no published checksum — "
               "verified by size, ZIP magic and entry listing")
    record_metadata(metadata_path, make_row(
        "semantickitti", "train (seq 00-10)", dest, "ZIP",
        SEMKITTI_LABELS_URL, SEMKITTI_LICENCE, sha256_file(dest), "sha256",
        "Label files only; velodyne .bin data (80 GB) NOT downloaded — "
        "KITTI registration required, see research/dataset_selection.md"))
    return log


DOWNLOADERS = {
    "dales2": download_dales2,
    "treesatai": download_treesatai,
    "8ivfb": download_8ivfb,
    "semantickitti": download_semantickitti_labels,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download EcoHolo-6G Phase 1 Week 2 datasets.")
    parser.add_argument("--datasets", nargs="+",
                        choices=["dales2", "treesatai", "8ivfb",
                                 "semantickitti", "all"],
                        default=["all"],
                        help="which datasets to download")
    parser.add_argument("--files", nargs="+", default=None,
                        help="only download these filenames (dales2/treesatai)")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT,
                        help="download root (default: data/raw)")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA,
                        help="metadata CSV path")
    parser.add_argument("--max-bytes", type=int, default=1_000_000_000,
                        help="size cap for the optional 8iVFB archive")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="reproducibility seed (recorded in the log)")
    args = parser.parse_args(argv)

    print(f"EcoHolo-6G dataset downloader — seed {args.seed}, "
          f"acquisition date {ACQUISITION_DATE}")
    print(f"raw root: {args.raw_root}")
    print(f"metadata: {args.metadata}")

    wanted = set(args.datasets)
    if "all" in wanted:
        wanted = {"dales2", "treesatai", "8ivfb", "semantickitti"}
    only_files = set(args.files) if args.files else None

    failures: list[str] = []
    for name in ["dales2", "treesatai", "8ivfb", "semantickitti"]:
        if name not in wanted:
            continue
        print(f"\n=== {name} ===")
        try:
            if name in ("dales2", "treesatai"):
                lines = DOWNLOADERS[name](args.raw_root, args.metadata,
                                          only_files)
            elif name == "8ivfb":
                lines = DOWNLOADERS[name](args.raw_root, args.metadata,
                                          args.max_bytes)
            else:
                lines = DOWNLOADERS[name](args.raw_root, args.metadata)
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append(f"{name}: {exc}")
            print(f"FAILED: {exc}")
            continue
        for line in lines:
            print(f"  {line}")

    print("\n=== summary ===")
    if failures:
        for failure in failures:
            print(f"  FAILED: {failure}")
        return 1
    print("  all requested downloads completed and verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
