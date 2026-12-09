# Data — EcoHolo-6G

The datasets for this project are **not stored in this repository**.
GitHub rejects any single file over 100 MB, and the downloaded data totals
about 1.1 GB (largest single file 510 MB). The data lives at its public
sources instead, and this repo carries everything needed to fetch the exact
same files again: `scripts/download_data.py`, `src/data/dataset_loader.py`,
`src/data/data_integrity_check.py`, and `research/dataset_metadata.csv`
(source URL, size and checksum for every file).

## What is downloaded (10 Dec 2026)

| Dataset | Files | Size | Source | Licence |
|---|---|---|---|---|
| TreeSatAI (secondary) | s2.zip, labels.zip, aerial_60m_tilia_spec.zip, geojson.zip, train/test filename lists, benchmark PDF | ~587 MB | Zenodo record 6780578 (Benchmark Archive v1.0.1) | CC BY 4.0 |
| SemanticKITTI (validation) | data_odometry_labels.zip (sequences 00–10) | ~179 MB | semantic-kitti.org | CC BY-NC-SA 4.0 |
| DALES 2 (primary) | 6 tiles (.laz): 4 train + 2 test | ~414 MB | Hugging Face `mbendjilali/DALES-2` | MIT |

Notes:

- SemanticKITTI: only the label files were downloaded. The 80 GB velodyne
  `.bin` data was **not** downloaded; it needs a KITTI registration, see
  `research/dataset_selection.md`.
- DALES 2 is the renovated re-release of DALES (CVPRW 2026, USM3D),
  15-class taxonomy. The SHA-256 pinned in the Week 2 manifest went stale
  when the Hub repo was updated after 10 Dec 2026; checksums in
  `research/dataset_metadata.csv` were verified against the live Hub API
  LFS oids instead.
- The full per-file record (path, format, size, points/rows, checksum,
  acquisition date, licence, source URL) is in
  `research/dataset_metadata.csv`.

## Layout

- `data/raw/` — downloaded files, exactly as fetched (git-ignored).
- `data/processed/` — cleaned / voxel-downsampled point clouds (git-ignored).
- `data/synthetic/` — synthetic change pairs, if the Week 2/3 strategy
  needs them (git-ignored).

## Re-downloading

```bash
python scripts/download_data.py
python src/data/data_integrity_check.py
```

The integrity check verifies every file against the checksums in
`research/dataset_metadata.csv` and fails loudly on any mismatch.
Never assume a download succeeded.
