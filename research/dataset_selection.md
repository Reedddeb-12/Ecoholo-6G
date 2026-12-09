# EcoHolo-6G — Dataset Selection (Phase 1, Week 2)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Date:** 10 December 2026
**Basis:** project report §6.1 and §9 Stage 2; `research/dataset_comparison.md`
(full investigation of all five candidates); research gap 4.
**Config:** `configs/dataset_config.yaml` (updated with this selection).

---

## 1. The selection

| Role | Dataset | One-line justification |
|---|---|---|
| **Primary** | **DALES 2** (renovated DALES), aerial LiDAR, LAZ, MIT | The only openly downloadable aerial-LiDAR dataset with labelled vegetation on the project's forest-monitoring geography — and the re-annotation splits vegetation into generic vegetation and trees, which is exactly the deforestation object. |
| **Secondary (validation)** | **TreeSatAI Benchmark Archive**, multi-sensor forest imagery, CC BY 4.0 | The only forest-specific dataset of the five: species-level labels from authoritative forest-inventory data plus a real multi-year Sentinel-1/2 signal, openly downloadable from Zenodo. |
| **Optional (dynamic)** | **8iVFB v2**, dynamic voxelized point clouds, JPEG Pleno Database | The MPEG Common Test Condition dynamic point-cloud corpus — the standard test data for point-cloud codecs and learned transmission, needed for future DeepJSCC/communication experiments, not for environmental learning. |

### Why DALES 2, not the original DALES

The project report (§6.1) names **DALES** (Varney et al. 2020). Its
official download link (`go.udayton.edu/dales3d`, given in both the
DALES and DALES Objects papers) was verified dead on 10 Dec 2026: it
redirects to a generic University of Dayton engineering page, and the
UD blog post about DALES is also gone. The working distribution of the
same geography is **DALES 2** (Bendjilali et al., CVPR 2026 workshop
USM3D): same 500 × 500 m tiles and the same 29 train / 11 test split,
re-annotated with a 15-class taxonomy, per-point instance ids and
scene graphs, distributed on Hugging Face under the MIT licence with
no registration. Using DALES 2 instead of the unreachable original is
a distribution change, not a scientific change: the geography, sensor
(ALS) and task (aerial semantic segmentation) are identical, and the
label taxonomy is strictly richer. Both the original DALES paper and
the DALES Objects paper must still be cited when comparing to prior
work on that geography (the DALES 2 card says so explicitly).

### Why TreeSatAI as the secondary, not SensatUrban or SemanticKITTI

* **SensatUrban** is urban-only, single-period, photogrammetry (not
  LiDAR) and form-gated (registration required — see §5). It would
  validate cross-domain generalisation of the 3D segmenter, but it
  contributes nothing to the forest question and could not be
  downloaded in Week 2.
* **SemanticKITTI** is the only candidate with true temporal
  sequences, but they are urban driving scenes with no environmental
  change labels, and the 80 GB velodyne data are registration-gated.
  It is documented as a future candidate (§5), not selected.
* **TreeSatAI** is forest-specific, openly downloadable, and supplies
  the two things the primary dataset lacks: species-level vegetation
  labels (20 European tree species from forest-administration data)
  and a real multi-year satellite signal (Sentinel-1/2 mosaics
  2015–2020, aerial orthophotos 2011–2020). It validates the
  *forest* side of the project from an independent modality. Its
  limitation is explicit: it has no point clouds, so it cannot
  validate the 3D classifier directly.

### Why 8iVFB v2, and what it is not

8iVFB v2 is selected **only** as the optional dynamic point-cloud
corpus for future communication experiments (report §6.1, §12
baselines: V-PCC/G-PCC and learned codecs are evaluated on it). It
has no semantic labels and no environmental content, and it must
never be used to train or evaluate the vegetation classifier. Its
citation is the JPEG Pleno Database project page plus the MPEG input
document d'Eon et al. 2017 (WG11M40059/WG1M74006) — no peer-reviewed
paper exists, and none was invented (see `dataset_comparison.md`
§2.5).

---

## 2. How the selection was decided (criteria from the brief)

| Criterion | DALES 2 (primary) | TreeSatAI (secondary) | 8iVFB v2 (optional) |
|---|---|---|---|
| Environmental relevance | Aerial LiDAR, vegetation + tree classes | Forest species + cover, the project's application domain | None (human bodies) — accepted, because its role is transmission, not environment |
| Availability | Open, Hugging Face, no registration | Open, Zenodo, no registration | Open, JPEG Pleno DB, no registration |
| Licensing | MIT (stated on the dataset card) | CC BY 4.0 (Zenodo record) | Research use per PlenoDB terms; licence file shipped with the data |
| File size | 2.77 GB full release; Week 2 subset 4 train + 2 test tiles ≈ 411 MB | ~14 GB full archive; Week 2 sample ≈ 560 MB | Full archive multi-GB; Week 2 target is the 621.9 MB CTTC single-frame set |
| Point-cloud format | LAZ (LAS 1.4 compressed) — laspy-readable | N/A (GeoTIFF imagery) | PLY voxelized, 10-bit, RGB |
| Annotation quality | Hand-labelled + human-in-the-loop revision; instance ids | Authoritative forest-inventory labels; multi-label proportions | No labels |
| Temporal availability | None (single period) | Multi-year, 2D only | True 30 fps sequences (wrong domain) |
| Change-detection suitability | Only via synthetic change (see §4) | 2D multi-year signal only | None for environment |
| Semantic-comm. suitability | High (vegetation importance is well defined) | Low for 3D; complementary 2D signal | High (MPEG CTC corpus) |

---

## 3. Licensing notes

* **DALES 2 — MIT.** Permissive; attribution via citation of
  Bendjilali et al. 2026 (and Varney et al. 2020 / Singer & Asari
  2021 for the underlying geography). The original DALES paper
  states no dataset licence; only DALES 2 states one.
* **TreeSatAI — CC BY 4.0.** Attribution required; cite Ahlswede et
  al. 2023 (ESSD 15, 681–695, DOI 10.5194/essd-15-681-2023) and the
  Zenodo record (DOI 10.5281/zenodo.6780578, v1.0.1).
* **8iVFB v2 — research use per JPEG Pleno Database terms.**
  Licensing information is included with the images on PlenoDB; the
  licence file shipped inside the downloaded archive is the
  operative text and must be read before redistribution.
* **Not downloaded:** SensatUrban data are CC BY-NC-SA
  (non-commercial, no redistribution); SemanticKITTI data are
  CC BY-NC-SA. Both require registration first (§5).

---

## 4. Change-detection data strategy — DECISION (a)

**Decision: (a) synthetic change applied to a single-period dataset
(DALES 2), clearly labelled synthetic, never presented as real
deforestation — with TreeSatAI Sentinel-2 multi-year imagery as a
complementary real 2D temporal signal.**

### Why this decision, and why not the alternatives

Week 1 established (research gap 4) that **no temporally paired 3D
environmental dataset exists in the reviewed literature**, and the
Week 2 investigation confirms it across all five candidates:

* **(b) Sequence pairing from SemanticKITTI-style revisits — rejected.**
  SemanticKITTI is the only candidate with true temporal sequences,
  but they are 10 Hz revisits of urban roads. The "change" between
  revisits is ego-motion, traffic and parked cars — not environmental
  change — and there are no change labels. Pairing its sequences
  would test driving-scene differencing, not deforestation detection,
  and the 80 GB velodyne data are registration-gated. Genuinely
  comparable temporal observations of a *forest* do not exist in it.
* **(c) Sentinel-based temporal source as the primary change signal —
  rejected as the primary mechanism, kept as a complement.** TreeSatAI
  Sentinel-2 patches are real multi-year observations, but each sample
  is a single-date summertime mosaic with no paired before/after
  observation and no change labels, at 10 m resolution. They cannot
  validate 3D point-cloud change detection. They are used only as a
  real 2D sanity check (e.g. NDVI-style change between mosaic years
  where the same location is sampled in different years), reported
  separately and never mixed into the 3D change-detection numbers.
* **(d) Vegetation classification only, defer real temporal change —
  rejected for Phase 1.** It is the safe option, but it would leave
  the environmental importance map — the input to the whole
  EcoHolo-6G pipeline (report §6.2) — without any change-detection
  experiment in Phase 1. The synthetic-change experiment in (a) is
  the standard controlled substitute when paired data do not exist,
  and it has one decisive advantage over (b) and (c): the
  ground-truth change mask is **exact**, because we generate the
  change ourselves.
* **(a) Synthetic change — chosen.** Controlled vegetation removal
  (and, in a second variant, vegetation degradation) applied to
  DALES 2 tiles with seed 42, producing paired
  before/after tiles with an exact change mask. The experiment
  measures whether the Week 3 change detector recovers the known
  change — a valid test of the *detector*, with no claim about real
  deforestation.

### Rules that bind Week 3 (non-negotiable)

1. **Synthetic data are never presented as real observations.**
   Every synthetic file lives under `data/synthetic/`, is named
   `synthetic_*`, and carries the change parameters (tiles, class
   removed, patch geometry, seed 42) in its metadata.
2. **Vegetation classification and change detection are separate
   experiments.** Classification is trained and evaluated on **real**
   DALES 2 labels only. Change detection is evaluated on
   **synthetic** DALES 2 change pairs only. The two result tables
   must not be merged, and no classification accuracy may be quoted
   as change-detection performance.
3. **Real temporal change detection is claimed only if real temporal
   data exist.** In Phase 1 it does not, in 3D. The only real
   temporal result Week 3 may report is the 2D TreeSatAI Sentinel-2
   check, labelled as 2D and as a sanity check, not as validation of
   the 3D detector.
4. **Missing or misaligned points are never classified as
   deforestation** (project standing rule). Synthetic change removes
   points only inside a declared patch; everything outside the patch
   is unchanged by construction, so a detection outside the patch is
   a false positive by definition.

---

## 5. What was NOT downloaded, and the exact steps to get it later

### SensatUrban — registration required (not downloaded)

1. Open the official repo: https://github.com/QingyongHu/SensatUrban
2. Follow the "Download" link to the request form:
   https://forms.gle/m4HJiqZxnq8rmjc8A
3. Submit email, name and institution, and agree to the terms
   (non-commercial research only, no redistribution; data under
   CC BY-NC-SA).
4. The download link for `data_release.zip` appears on the form's
   confirmation page. Contact for questions:
   huqingyong15@outlook.com.
5. Re-run `scripts/download_data.py` only after the archive is
   obtained — do not add the form credentials to any script.

### SemanticKITTI velodyne data — registration required (not downloaded)

1. Register at the KITTI Vision Benchmark site (cvlibs.net) and log in.
2. Download the KITTI Odometry Benchmark velodyne point clouds
   (80 GB) and calibration data (1 MB).
3. Download the SemanticKITTI label data (179 MB) from
   http://semantic-kitti.org/assets/data_odometry_labels.zip
   (direct asset link; the Week 2 run downloaded this file — see §6).
4. Extract everything into the same folder (the label zip's folder
   structure matches the KITTI odometry structure).
5. Optional: the voxel scene-completion data v1.1 (700 MB) are on the
   same download page.

### TreeSatAI files NOT downloaded (deliberate)

* `s1.zip` (Sentinel-1 SAR, 320 MB) — SAR is not needed for the
  Week 3 Sentinel-2 sanity check.
* The other 19 aerial species archives (64 MB–2.0 GB each; full
  archive ~14 GB) — one species archive (Tilia, 64 MB, the smallest)
  is a sufficient validation sample; the rest can be fetched by
  `scripts/download_data.py` if Week 3 needs more species.

### DALES 2 tiles NOT downloaded (deliberate)

* 25 of the 29 train tiles and 9 of the 11 test tiles — the full
  release is 2.77 GB. The 4 train + 2 test subset is sufficient for
  Week 3 training on this VM (4 CPUs, ~8 GB RAM); the remaining
  tiles are one command away
  (`scripts/download_data.py --datasets dales2` after extending
  `DALES2_FILES`).

---

## 6. What WAS downloaded (acquisition record)

Per-file record: `research/dataset_metadata.csv` (14 rows, every file
checksum-verified; `src/data/data_integrity_check.py` re-verifies all
14: **14 OK, 0 failed, 0 missing**). Total downloaded:
**1,200,105,359 bytes (~1.12 GiB)**.

| Dataset | Files | Size | Points / rows | Verification |
|---|---|---|---|---|
| DALES 2 (primary) | 6 tiles: train `5080_54435`, `5100_54495`, `5110_54320`, `5145_54480`; test `5080_54400`, `5135_54430` | 434,126,442 bytes (~414 MB) | **77,435,851 points** (11.2M + 11.9M + 17.6M + 12.6M train; 12.0M + 12.2M test) | SHA-256 verified: 1 tile against the pinned manifest, 5 against the live Hub API LFS oids (see note below). Sample tile 5080_54435 verified by load: LAS 1.4, 11,153,689 points, 500 x 500 m local coordinates, Z 0-36.93 m, all 15 classes present; vegetation (classes 1 + 5) = 2,503,999 points (22.4%). |
| TreeSatAI (secondary) | 7 files: `labels.zip`, `s2.zip`, `aerial_60m_tilia_spec.zip`, `train_filenames.lst`, `test_filenames.lst`, `220629_doc_TreeSatAI_benchmark_archive.pdf`, `geojson.zip` | 586,680,499 bytes (~560 MB) | 50,381 triplets (45,337 train + 5,044 test filenames, as published); `s2.zip` holds 100,765 entries (60 m + 200 m patches) | All MD5 checksums verified against the Zenodo API. |
| SemanticKITTI (labels only) | `data_odometry_labels.zip` | 179,298,418 bytes (~171 MB) | 23,259 zip entries (label files for sequences 00-10 + poses) | No published checksum; verified by size, ZIP magic, CRC (`testzip`) and entry listing. Velodyne `.bin` data NOT downloaded (registration-gated). |
| 8iVFB v2 (optional) | — | 0 bytes | — | **NOT downloaded** (see below). |

**DALES 2 checksum note.** Five of the six tiles did not match the
SHA-256 values pinned in the Week 2 manifest: the repo was updated
after the manifest was written (the Hub API tree listing the manifest
was read from had been crawled earlier; the files' sizes changed too,
e.g. `train/5100_54495.laz` is now 65,057,368 bytes, not 64,990,961).
Each tile was re-verified against the **live** Hugging Face Hub API
LFS oid for that exact file, and all five match. The downloaded bytes
are exactly what the Hub serves today; the manifest staleness is
recorded in the `notes` column of `dataset_metadata.csv` per file.
`scripts/download_data.py` now does this live re-verification
automatically.

**8iVFB not downloaded — network block, not a registration barrier.**
Both official index pages (`plenodb.jpeg.org` and `mpeg-pcc.org`)
are unreachable from this VM: direct HTTPS requests and curl both get
an empty reply / proxy disconnect (`curl: (52) Empty reply from
server`), while the browser service can still fetch the pages. The
downloader retries both hosts and then records the failure with the
manual steps instead of failing the whole run. Manual step for the
user (or a machine with direct access): open
https://plenodb.jpeg.org/, follow "8i Voxelized Full Bodies (8iVFB
v2)" or download the "JPEG Pleno PCC CTTC Point Clouds" ZIP
(621.9 MB, 12 single-frame clouds including the 8iVFB v2 sequences),
then place it under `data/raw/8ivfb/` and run
`python -m src.data.data_integrity_check` after adding a row to
`research/dataset_metadata.csv`. 8iVFB is optional and needed only for
future communication experiments, so this does not block Week 3.

**First-run transient failures (all resolved on re-run except 8iVFB):**
DALES 2 pinned-checksum staleness (resolved via live-API
re-verification); SemanticKITTI labels connection break 5.3 MB short
of the end (resolved by HTTP Range resume — the retry loop in
`download_file` now handles `IncompleteRead`); 8iVFB proxy disconnects
(unresolved from this VM — see above).
