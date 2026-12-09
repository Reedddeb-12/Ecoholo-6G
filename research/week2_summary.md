# EcoHolo-6G — Week 2 Summary (Phase 1)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 2 of Phase 1 (Weeks 1–3) — dataset identification, selection, and acquisition
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, Insight Centre for Data Analytics, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` (21 sections) — §6.1 dataset table, §9 Stage 2, §10 stack, §19 limitations. Followed; not changed.

## Completed tasks

1. **Dataset investigation (all five candidates).** DALES, SensatUrban, TreeSatAI, SemanticKITTI and 8iVFB were each investigated live on their official distribution pages/APIs on 10 Dec 2026 against all eight criteria: environmental relevance, availability, licensing, file size, point-cloud format, annotation quality, temporal availability, change-detection suitability, semantic-communication suitability. Results in `research/dataset_comparison.md` (comparison table + per-dataset notes).
2. **Selection made.** Primary **DALES 2** (renovated DALES, aerial LiDAR, MIT); secondary **TreeSatAI** (forest species + multi-sensor, CC BY 4.0); optional dynamic **8iVFB v2** (MPEG CTC corpus, JPEG Pleno Database). Justification in `research/dataset_selection.md`.
3. **Change-detection data strategy decided — (a) synthetic change.** No temporally paired 3D environmental dataset exists (gap 4, confirmed across all five candidates). Week 3 will apply controlled vegetation removal/degradation to DALES 2 tiles (seed 42, exact ground-truth change mask), clearly labelled synthetic and never presented as real deforestation; TreeSatAI Sentinel-2 multi-year patches are a complementary real 2D temporal signal only. Alternatives (b) SemanticKITTI sequence pairing, (c) Sentinel-only, (d) deferral are rejected with reasons in `research/dataset_selection.md` §4, with four binding rules for Week 3 (synthetic never presented as real; classification and change detection kept as separate experiments; real temporal change claimed only if real temporal data exist; missing/misaligned points never classified as deforestation).
4. **Acquisition pipeline built and run** (`scripts/download_data.py`): per-dataset downloaders, HTTP Range resume, checksum verification (SHA-256 for DALES 2, MD5 for TreeSatAI), metadata recording to `research/dataset_metadata.csv`. Tested first on a small file (TreeSatAI `test_filenames.lst`, 185 KB, MD5 verified), then run for all datasets.
5. **Loader built** (`src/data/dataset_loader.py`): laspy-based DALES 2 loader returning points + labels (+ intensity, instance) as NumPy arrays; 15-class taxonomy; vegetation grouping (classes 1 Vegetation + 5 Tree); release train/test split preserved with validation carved from train tiles (seed 42).
6. **Integrity checker built and run** (`src/data/data_integrity_check.py`): checksums, sizes, header/magic bytes, ZIP CRC, laspy sample load with label-range check. **14/14 files OK.**
7. **Visualisations built and run** (`src/visualization/dataset_visualization.py`): top-down scatter, class histogram, height distribution for one train and one test tile — 6 PNGs in `experiments/figures/`, visually inspected.
8. **Config updated** (`configs/dataset_config.yaml`): real selection, 15-class list, vegetation class ids, change-detection strategy, split note.
9. **Unit tests written and run** (`tests/test_dataset.py`): **15 passed, 0 failed** (pytest, 120.71 s).

## Actual outputs

### Downloaded — total 1,200,105,359 bytes (~1.12 GiB)

| Dataset | Files | Size | Points / rows |
|---|---|---|---|
| DALES 2 (primary) | 6 LAZ tiles: train 5080_54435, 5100_54495, 5110_54320, 5145_54480; test 5080_54400, 5135_54430 | 434,126,442 bytes (~414 MB) | **77,435,851 points** |
| TreeSatAI (secondary) | labels.zip, s2.zip, aerial_60m_tilia_spec.zip, train/test filename lists, benchmark PDF, geojson.zip | 586,680,499 bytes (~560 MB) | 50,381 triplets (45,337 train + 5,044 test, as published) |
| SemanticKITTI (labels only) | data_odometry_labels.zip | 179,298,418 bytes (~171 MB) | 23,259 zip entries |
| 8iVFB v2 (optional) | — not downloaded (see § Unresolved) | 0 | — |

### Verified facts about the downloaded data (not assumed)

* **DALES 2 tile 5080_54435** (loaded with laspy): LAS 1.4, 11,153,689 points, 500 × 500 m local coordinates (X/Y 0–500 m, no geographic CRS in the file), Z 0–36.93 m, all 15 classes present. Vegetation (classes 1 + 5) = 2,503,999 points (22.4%): Vegetation 565,567 (5.1%), Tree 1,938,432 (17.4%). Ground 49.4%, Habitat (buildings) 19.5%. Per-point `instance` dimension present (int16, 0–1693); `legacy_semantic` (1–8) and `legacy_instance` extra dimensions carry the original DALES labels.
* **TreeSatAI:** 45,337 + 5,044 filenames = 50,381 triplets, matching the published count; `s2.zip` holds 100,765 entries (60 m + 200 m patches); labels JSON confirmed with multi-label proportions (e.g. Abies 0.93771 / Larix 0.06229).
* **SemanticKITTI labels:** 23,259 entries (label files for sequences 00–10 + poses.txt). Velodyne `.bin` data NOT present (registration-gated).
* **DALES 2 checksum quirk:** 5 of 6 tiles did not match the SHA-256 values pinned in the Week 2 manifest — the Hub repo was updated after the manifest was written (file sizes changed too). Each tile was re-verified against the **live** Hugging Face Hub API LFS oid for that exact file and all five match; the downloader now does this live re-verification automatically. One tile matched the pinned value.
* **Original DALES is not downloadable from its official link:** `go.udayton.edu/dales3d` (given in both the DALES and DALES Objects papers) redirects to a generic University of Dayton page, and the UD blog post about DALES is also gone (both verified 10 Dec 2026). DALES 2 on Hugging Face is the working distribution of the same geography.

### Files created / changed in Week 2

* `research/dataset_comparison.md` — comparison table + per-dataset notes
* `research/dataset_selection.md` — selection, strategy decision, licensing, downloaded-vs-not
* `research/dataset_metadata.csv` — 14 rows, one per downloaded file
* `research/week2_summary.md` — this file
* `scripts/download_data.py` — CLI downloader (resume, checksums, metadata)
* `src/data/dataset_loader.py`, `src/data/data_integrity_check.py`
* `src/visualization/dataset_visualization.py`
* `tests/test_dataset.py`
* `configs/dataset_config.yaml` — updated with the real selection
* `experiments/figures/dales2_5080_54435_{topdown,class_histogram,height_distribution}.png` and the same three for `dales2_5080_54400` (test tile)
* `data/README.md` — one-line correction only (DALES 2 row: 6 tiles, 4 train + 2 test, ~414 MB)
* `.venv/` — project virtualenv (laspy 2.7.0, numpy 2.5.5, matplotlib, pandas, pytest, huggingface_hub, requests; newer than the `requirements.txt` pins, which target the user's Python 3.14 machine)

### Not changed, per the repo constraints

* Root `README.md` is the user's own streamlined version (59 lines, three sections) — **not overwritten**, no audience blockquote or week-by-week section re-added.
* **No git push was attempted.** The repo (https://github.com/Reedddeb-12/Ecoholo-6G, private) is pushed by the parent. Dataset binaries (~1.1 GB, largest file 510 MB) are git-ignored (`data/raw/`, `*.laz`, `*.las`, `*.zip`) and stay out of the repo; the repo carries the download scripts, `dataset_metadata.csv` and `data/README.md` so the data stays re-fetchable.
* No files outside the EcoHolo-6G project root were touched. No message was sent to Dr. Alsamhi.

## Tests run

* **Downloader test on a small file:** TreeSatAI `test_filenames.lst` (184,868 bytes) — downloaded, MD5 verified, metadata row written — passed.
* **Integrity checker (CLI):** `python -m src.data.data_integrity_check` — **14 files checked: 14 OK, 0 failed, 0 missing** (exit 0). Covers checksums, sizes, magic bytes, ZIP CRC and laspy sample load of all 6 LAZ tiles.
* **Unit tests:** `python -m pytest tests/test_dataset.py -v` — **15 passed, 0 failed** in 120.71 s. Covers taxonomy, vegetation mask, histogram, split determinism, unknown-split rejection, real-tile load (points/labels shape, finite coordinates, 500 m tile extent), header point-count match, split concatenation, magic-byte/size/checksum checks, missing-file handling, ZIP ok/corrupt, metadata CSV columns, and the full metadata integrity check.
* **Visualisation check:** both tiles' figures generated (6 PNGs); top-down scatter and class histogram visually inspected against the loaded arrays — counts in the histogram match the laspy-computed class counts exactly; the top-down view shows a coherent residential scene (houses, tree-lined streets, ground, cars).
* **Loader smoke test:** `load_tile` + `load_split` exercised by the tests above; `tile_point_count` matches the header for the sample tile.

## Unresolved problems

1. **8iVFB v2 NOT downloaded — VM network block.** Both official index pages (`plenodb.jpeg.org`, `mpeg-pcc.org`) are unreachable from this VM: direct HTTPS requests and curl both get an empty reply / proxy disconnect (`curl: (52) Empty reply from server`), while the browser service can still fetch the pages. The downloader retries both hosts and records the failure with manual steps. Manual step: open https://plenodb.jpeg.org/ from a machine with direct access, download "8i Voxelized Full Bodies (8iVFB v2)" or the "JPEG Pleno PCC CTTC Point Clouds" ZIP (621.9 MB), place it under `data/raw/8ivfb/`, add a row to `research/dataset_metadata.csv`, and re-run the integrity checker. 8iVFB is optional and needed only for future communication experiments — it does not block Week 3.
2. **SensatUrban not downloaded — registration required.** Download is via a Google Form (https://forms.gle/m4HJiqZxnq8rmjc8A; email, name, institution + non-commercial CC BY-NC-SA agreement; link on the confirmation page). A form submission in the user's name is a registration step and was not done. Steps are in `research/dataset_selection.md` §5.
3. **SemanticKITTI velodyne data not downloaded — registration required.** 80 GB from cvlibs.net (KITTI registration). Only the 179 MB label archive was downloaded. Steps are in `research/dataset_selection.md` §5.
4. **DALES 2 manifest staleness (resolved).** Pinned SHA-256 values went stale when the Hub repo was updated; resolved by live-API re-verification (see above). Any future re-download should rely on the live API, not the pinned manifest.
5. **No meeting with Dr. Alsamhi is confirmed.** Nothing has been sent to him; all Week 2 material is draft-only pending the user's approval.

## Next week's plan (Week 3)

1. **Preprocessing (Stage 2/3):** noise removal, voxel downsampling, spatial normalisation on the DALES 2 subset (seed 42), per `configs/preprocessing_config.yaml`; document the preprocessing configuration.
2. **Environmental feature extraction:** PointNet++-style hierarchical features; height/intensity/vegetation features per tile.
3. **Vegetation classification:** train/evaluate a classifier on the real DALES 2 labels only (classes 1 + 5 as vegetation vs. rest, plus the full 15-class task); report Precision/Recall/F1/IoU per class.
4. **Change detection — synthetic only:** generate paired before/after tiles by controlled vegetation removal on DALES 2 tiles (seed 42, exact change mask, files under `data/synthetic/`, named `synthetic_*`); evaluate the detector against the known mask. Keep this result table separate from the classification table.
5. **Complementary real 2D check:** TreeSatAI Sentinel-2 patches — report as a 2D sanity check only, never as validation of the 3D detector.
6. **Environmental importance map:** first version from the classification + synthetic-change results; evaluation protocol for Week 3 in `research/experiment_protocol.md`.
7. **User decisions needed:** (a) confirm the Week 2 selection and the synthetic-change strategy; (b) register for SensatUrban / SemanticKITTI velodyne data if cross-domain validation is wanted later; (c) fetch 8iVFB from a machine with direct access if dynamic point-cloud experiments are wanted in the communication stages.
