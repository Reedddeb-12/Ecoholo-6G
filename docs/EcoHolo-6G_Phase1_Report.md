# EcoHolo-6G — Phase 1 Technical Report

**Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks**

**Phase 1 (Weeks 1–3): Research Foundation — Literature Review, Dataset Selection, Environmental Intelligence**

**Date:** 10 December 2026
**Prepared for:** Dr. Saeed Hamood Alsamhi, Insight Centre for Data Analytics, University of Galway (draft for review; no message has been sent)
**Author:** Reeddhijit Deb
**Canonical reference:** `EcoHolo-6G_Project_Report.md` (21 sections) — followed, not changed. Project code and week summaries: `EcoHolo-6G/research/`, `EcoHolo-6G/experiments/`.
**Reproducibility:** seed 42 everywhere; CPU-only VM (4 cores, ~8 GB RAM); Python 3.12.3, torch 2.9.1+cpu.

> **Honesty note on scale (applies to the whole report).** The six DALES 2 tiles hold 77,435,851 points. No 77M-point training run was performed. Every tile was loaded as a uniform random subsample of 400,000 points (seed 42) before preprocessing; the processed total is 2,088,144 points (2.7%). All counts in this report are the realised counts, from `experiments/results/preprocess_summary.json`. Change detection in Phase 1 is **synthetic only** (controlled vegetation removal, exact ground-truth mask, labelled synthetic in every output) — it is never presented as real deforestation. No DeepJSCC, channel, MAPPO, energy-optimisation, multi-user, ablation or paper results exist yet; those are Weeks 6–16 and are described here only as planned work (§14).

---

## 1. Executive Summary

Phase 1 establishes the research foundation for EcoHolo-6G: (i) a verified literature review of 28 papers across five domains, with five research gaps; (ii) a dataset selection (primary DALES 2 aerial LiDAR, secondary TreeSatAI, optional 8iVFB) with 14/14 integrity checks passed and ~1.12 GiB downloaded; (iii) a working environmental-intelligence pipeline on DALES 2 — preprocessing, per-cell feature extraction, vegetation classification with a lightweight PointNet, synthetic change detection, and an importance map.

Headline measured results (all from real runs on the documented subsample):

- **Vegetation classification** (test set, 692,394 points, 2 test tiles): overall accuracy **0.8736**; macro precision 0.8540, recall 0.8412, F1 **0.8471**, IoU 0.7401. Vegetation F1 0.7836, IoU 0.6442; non-vegetation F1 0.9107, IoU 0.8361.
- **Synthetic change detection** (tile 5080_54400, 60% vegetation removal in two 100×100 m patches): precision **1.0000**, recall **0.4371**, F1 0.6083, cell accuracy 0.9660; false-positive rate on unchanged areas **0.0000** (0/2,349). Recall is threshold-bound (diagnosed in §9); it is not hidden.
- **Importance map** (same tile, 2,513 cells): high **0**, medium 13, low 2,500 — the 0.7/0.4 thresholds were set before any change magnitudes were measured and no cell reaches 0.7. Threshold calibration is an open Week 4 decision, recorded in §12, not silently tuned.
- **Real 2D check** (TreeSatAI Sentinel-2, 14 co-located multi-year pairs): mean |ΔNDVI| 0.0270, max 0.0759, 0 pairs > 0.1 — a stability sanity check only, **not** validation of the 3D detector.
- **Tests:** full suite **31 passed, 0 failed** (138.6 s).

## 2. Introduction and Problem Statement

Environmental monitoring increasingly relies on UAV LiDAR, satellite imagery and IoT sensors that generate large volumes of 3D point-cloud data. Conventional wireless systems transmit compressed data without considering the environmental importance of individual regions, so bandwidth and energy are spent on redundant background information while genuinely important regions (e.g. recently changed vegetation) receive no priority. EcoHolo-6G addresses this by combining environmental intelligence (what matters, and where it changed), importance-aware semantic communication (DeepJSCC), and cooperative multi-agent reinforcement learning (MAPPO with CTDE) to allocate bandwidth and power across devices sharing one gNB, under energy and latency constraints (project report §3, six requirements; §4, three motivations; §5, nine objectives).

Phase 1 covers project-report methodology Stages 1–3 (literature review, dataset preparation, environmental intelligence). Stages 4–10 (semantic communication, channel modelling, MAPPO, energy/latency optimisation, multi-user evaluation, comparative analysis, documentation) are Weeks 6–16.

## 3. Literature Review (Week 1)

**Method.** IEEE Xplore, ScienceDirect, Springer, ACM Digital Library, MDPI and arXiv were searched across five domains. Every paper's bibliographic details were verified against the Crossref API or the arXiv API before inclusion; findings were taken from the abstract and, where openly accessible, the full text. Details not available in accessible text are marked "not reported in accessible text" rather than guessed. Full per-paper detail is in `research/literature_review.md` (28 papers), the 12-field comparison table in `research/literature_comparison.csv`, and the BibTeX in `research/references.bib` (28 entries, brace balance checked, 28 unique keys).

| Domain | Papers |
|---|---|
| A. Semantic communication | 6 |
| B. Holographic-type communication / 3D point-cloud communication | 6 |
| C. Green 6G | 5 |
| D. Multi-agent reinforcement learning | 4 |
| E. Environmental AI | 7 |
| **Total** | **28** (requirement: ≥ 20) |

Years 2017–2026; 24 of 28 from 2019–2026; 4 foundational papers from 2017–2019. Cross-domain synthesis (in `literature_review.md`): semantic communication and DeepJSCC are mature for images and point clouds, green-6G work quantifies energy but rarely couples it to task importance, MARL work coordinates resources but rarely for environmental semantics, and environmental-AI work detects change but does not feed it into the communication layer — the combination is the gap EcoHolo-6G targets.

**Verification caveats (recorded, not hidden).** (i) No peer-reviewed paper record for 8iVFB could be located (Crossref title searches returned unrelated papers; a guessed ACM DOI resolved to a different paper) — it is excluded from the 28 and, if used, must be cited from its project page. (ii) For Cui et al. 2023 only the title, authors, venue and the opening of the abstract were accessible; quantitative results are marked not reported. (iii) Several IEEE papers were summarised from abstract/accessible text only (full texts paywalled). (iv) Semantic Scholar and OpenAlex APIs returned HTTP 429 during verification and were not used further; verification was completed through Crossref, arXiv and publisher/open-access pages. (v) Several candidate DOIs were found wrong during verification and corrected (Gündüz et al. JSAC tutorial; Bourtsoulatze et al. venue, IEEE TCCN not TCOM; Clemm et al. HTC DOI; the Alsamhi smart-dust survey DOI does not exist in Crossref — paper not included; DALES and SemanticKITTI DOIs first guessed resolved to different papers and were corrected).

## 4. Research Gaps

Five gaps were identified in `research/research_gap.md` (requirement: ≥ 3), each naming the papers that leave it open and stating what would count as evidence the gap is real:

1. **Importance-aware semantic communication for 3D environmental data** — semantic encoders do not use environmental importance (change magnitude / vegetation loss) to set fidelity.
2. **Energy-aware cooperative resource allocation for environmental monitoring** — MARL resource allocation is not coupled to environmental importance or to a full sensing-to-reconstruction energy model.
3. **Change-driven prioritisation under bandwidth/energy limits** — no framework adapts compression per region from a measured change map.
4. **No temporally paired 3D environmental dataset** — DALES and SensatUrban are single-period; SemanticKITTI is temporal but urban/driving. This gap forced the synthetic-change strategy of §7 (Week 2 decision (a)).
5. **Validation of environmental contributions end-to-end** — reconstruction quality, energy, latency and fairness are rarely measured together on one system with consistent baselines.

The project report's four expected contributions (§15) remain **proposed directions, not claims**: the Week 1 novelty-validation caveat still applies — they must be validated against evidence (Weeks 13–14) before being claimed as novel.

## 5. Objectives and Methodology

The primary objective and nine specific objectives are the project report §5 formulations, traced to gaps and problem requirements in `research/research_objectives.md` (objective–gap traceability table). The 10-stage methodology, mathematical formulation (objective J, bandwidth/power/energy/latency constraints, E_total, L_total, reward R_t = αQ − βE − λL − μD + ηF, Lagrangian MAPPO), technology stack, experimental setup (1 gNB, 3 devices), seven baselines, evaluation metrics, ten ablations and 16-week timeline are in `research/preliminary_research_methodology.md` (identical copy `research/methodology.md`). Phase 1 executes Stages 1–3; Stages 4–10 are future work (§14).

## 6. Dataset Selection and Acquisition (Week 2)

**Investigation.** All five candidates (DALES, SensatUrban, TreeSatAI, SemanticKITTI, 8iVFB) were investigated live on their official distribution pages/APIs against eight criteria (environmental relevance, availability, licensing, file size, point-cloud format, annotation quality, temporal availability, change-detection suitability, semantic-communication suitability). Results: `research/dataset_comparison.md`.

**Selection.**

| Role | Dataset | Licence | Basis |
|---|---|---|---|
| Primary | **DALES 2** (renovated DALES, Bendjilali et al. 2026, CVPRW USM3D; original DALES Varney et al. 2020) | MIT | Aerial LiDAR, 15-class labels, same geography as DALES |
| Secondary | **TreeSatAI** (Ahlswede et al. 2023, ESSD 15, 681–695) | CC BY 4.0 | Forest species + multi-sensor (aerial / Sentinel-1 / Sentinel-2), real multi-year 2D signal |
| Optional dynamic | 8iVFB v2 (JPEG Pleno Database) | Research use per JPEG Pleno terms | Dynamic point-cloud sequences for later communication experiments |

**Downloaded — total 1,200,105,359 bytes (~1.12 GiB):**

| Dataset | Files | Size | Points / rows |
|---|---|---|---|
| DALES 2 | 6 LAZ tiles: train 5080_54435, 5100_54495, 5110_54320, 5145_54480; test 5080_54400, 5135_54430 | 434,126,442 bytes (~414 MB) | **77,435,851 points** (full tiles; see scale note) |
| TreeSatAI | labels.zip, s2.zip, aerial_60m_tilia_spec.zip, train/test filename lists, benchmark PDF, geojson.zip | 586,680,499 bytes (~560 MB) | 50,381 triplets (45,337 train + 5,044 test, as published) |
| SemanticKITTI (labels only) | data_odometry_labels.zip | 179,298,418 bytes (~171 MB) | 23,259 zip entries (sequences 00–10 + poses.txt) |
| 8iVFB v2 | — not downloaded (VM network block, §12) | 0 | — |

**Verified facts (not assumed).** DALES 2 tile 5080_54435 (laspy): LAS 1.4, 11,153,689 points, 500 × 500 m local coordinates (X/Y 0–500 m, no geographic CRS in the file), Z 0–36.93 m, all 15 classes present. Vegetation (classes 1 + 5) = 2,503,999 points (22.4%): Vegetation 565,567 (5.1%), Tree 1,938,432 (17.4%). Ground 49.4%, Habitat (buildings) 19.5%. Per-point `instance` dimension present (int16, 0–1693); `legacy_semantic` (1–8) and `legacy_instance` carry the original DALES labels. TreeSatAI: 45,337 + 5,044 filenames = 50,381 triplets, matching the published count; `s2.zip` holds 100,765 entries (60 m + 200 m patches). SemanticKITTI labels: 23,259 entries; velodyne `.bin` data NOT present (registration-gated, 80 GB).

**Integrity: 14/14 files OK** (`src/data/data_integrity_check.py`: checksums, sizes, header/magic bytes, ZIP CRC, laspy sample load with label-range check). One quirk, resolved: 5 of 6 DALES 2 tiles did not match the SHA-256 values pinned in the Week 2 manifest — the Hub repo was updated after the manifest was written (file sizes changed too). Each tile was re-verified against the **live** Hugging Face Hub API LFS oid for that exact file and all five match; the downloader now does live re-verification automatically. The original DALES official link (`go.udayton.edu/dales3d`) was verified dead on 10 Dec 2026 (redirects to a generic University of Dayton page); DALES 2 on Hugging Face is the working distribution of the same geography.

**Change-detection data strategy (binding, Week 2 decision (a)).** No temporally paired 3D environmental dataset exists (gap 4, confirmed across all five candidates). Phase 1 therefore uses **synthetic change**: controlled vegetation removal on DALES 2 tiles (seed 42, exact ground-truth change mask), clearly labelled synthetic and never presented as real deforestation; TreeSatAI Sentinel-2 multi-year patches are a complementary real 2D temporal signal only. Alternatives (SemanticKITTI sequence pairing, Sentinel-only, deferral) were rejected with reasons in `research/dataset_selection.md` §4. Four binding rules: synthetic never presented as real; classification and change detection kept as separate experiments; real temporal change claimed only if real temporal data exist; missing/misaligned points never classified as deforestation.

## 7. System Architecture

The architecture (project report §7; diagram `research/ecoholo_architecture.png`, 200 dpi, 2808×1734 px, also `experiments/figures/ecoholo_architecture.png`) is four layers — (1) Environmental Sensing (UAV, including tethered-UAV, LiDAR), (2) Environmental Intelligence (classification, change detection, importance estimation), (3) Intelligent Communication (DeepJSCC encoder/decoder, 6G channel AWGN + Rayleigh, MAPPO CTDE controller, gNB resource allocator), (4) Reconstruction and Monitoring (environmental digital twin + importance map) — with six modules in sequence, a three-agent MAPPO controller, an energy accounting strip (E_total, L_total, R_t, constraints) and a feedback loop. Phase 1 builds Layers 1–2 only; Layers 3–4 are Weeks 6–16.

## 8. Preprocessing and Feature Extraction (Week 3)

**Preprocessing** (`src/data/preprocessing.py`, `src/data/pointcloud_utils.py`; `scripts/preprocess_data.py`; 82.0 s for 6 tiles). Per tile: chunked laspy read (1M-point chunks, random fraction kept, seed 42) → statistical outlier removal (k = 20 neighbours, std ratio 2.0) → voxel downsampling (0.5 m) → features. Only features actually present in DALES 2 are used: x, y, z, intensity, height above ground (per-point ground height from a 10 m median-ground grid, class 0 = Ground), local point density (neighbours within 1 m), local Z std-dev (16 nearest neighbours). Spatial partitioning into 50 m tiles is implemented; the analysis grid for cells is 10 m.

Open3D could **not** be installed on this VM (pip downloads fail with a network/connectivity error, verified twice, 10 Dec 2026), so all geometry is NumPy/SciPy (`src/data/pointcloud_utils.py`) — the fallback named in `requirements.txt`. Visualisation is matplotlib only.

**Realised subsample (from `experiments/results/preprocess_summary.json`):** per-tile subsamples 399,186–399,804 points; after SOR 381,828–386,351; after 0.5 m voxel downsampling 343,859–360,116; **total processed 2,088,144 points**.

**Environmental feature extraction** (`src/environmental_ai/feature_extraction.py` + wrapper `environmental_feature_extraction.py`): per 10 m cell — point count, vegetation/tree point counts and fractions, mean height above ground, mean intensity, mean density, mean Z std-dev. One row per occupied cell, saved as `data/processed/<tile>_cells.csv` (6 tiles).

## 9. Vegetation Classification — Results (Week 3)

**Task and model.** Binary: vegetation (DALES 2 classes 1 Vegetation + 5 Tree) vs non-vegetation (other 13 classes). **Model choice, on evidence: lightweight PointNet, not PointNet++.** PointNet++'s hierarchical set abstraction is affordable per block, but the plain PointNet per-point segmentation head trains in ~15 min on this CPU and already separates vegetation from ground/buildings on height/density/intensity structure; PointNet++ remains the Week 5 upgrade path if the numbers show a locality gap. Input per point (7 channels): block-normalised xyz (3) + intensity01, height above ground / 30, log1p density, log1p Z std-dev. Architecture: per-point MLP 7→64→128→256, global max-pool broadcast, head 512→256→128→2, dropout 0.3. Training: 800 train blocks + 200 val blocks of 1,024 points, batch 16, Adam lr 0.001, weight decay 1e-4, cosine schedule, 12 epochs, seed 42. Best-val-accuracy weights kept. Splits are tile-level (no tile crosses a split boundary). Week 3: train = 5100_54495, 5110_54320, 5145_54480; val = 5080_54435; test = 5080_54400, 5135_54430. Checkpoint: `experiments/checkpoints/pointnet_week3.pt`. Training 898.3 s (~75 s/epoch); evaluation 21.1 s.

**Results — test set, 692,394 points (347,059 + 345,335), checkpoint `pointnet_week3.pt`:**

| Metric | Vegetation | Non-vegetation | Macro |
|---|---|---|---|
| Precision | 0.8088 | 0.8992 | 0.8540 |
| Recall | 0.7599 | 0.9226 | 0.8412 |
| F1 | 0.7836 | 0.9107 | 0.8471 |
| IoU | 0.6442 | 0.8361 | 0.7401 |
| **Overall accuracy** | — | — | **0.8736** |

Per test tile: 5080_54400 — accuracy 0.8449, macro F1 0.8128, vegetation F1 0.7352; 5135_54430 — accuracy 0.9024, macro F1 0.8818, vegetation F1 0.8325. The 5.8-point accuracy gap between the two test tiles is real tile-to-tile variation (different vegetation fraction and scene mix), not a split leak: splits are tile-level. Best val accuracy 0.8826 (epoch 4 of 12; val accuracy plateaued at 0.87–0.88 afterwards while train loss kept falling — mild overfitting).

Confusion matrix (pooled test, rows = true, columns = predicted): [[446,410 non-veg correct, 37,462 non-veg → veg], [50,067 veg → non-veg, 158,455 veg correct]]. Vegetation recall (0.76) is the weak side: ~24% of true vegetation points are missed, mostly low vegetation (class 1) confused with ground — expected, since low vegetation and ground differ mainly in height above ground by < 1 m at this voxel size. Full numbers: `experiments/results/experiment_metrics.csv`, `experiments/results/week3_pointnet_metrics.json`. Figure: `experiments/figures/confusion_matrix_week3_pointnet.png`.

## 10. Change Detection (Synthetic Only) — Results (Week 3)

**Method** (`src/environmental_ai/change_detection.py`; `scripts/run_change_detection.py`; 3.3 s). Controlled vegetation removal: 60% of vegetation points removed inside two declared 100×100 m patches on test tile 5080_54400 (x 150–250 m / y 150–250 m and x 300–400 m / y 300–400 m, tile-local), seed 42. The altered cloud and exact ground-truth mask are saved under `data/synthetic/` as `synthetic_*`. **Synthetic change, not real deforestation, labelled as such in every output file and figure.**

ChangeScore(r) per the config: |Δ vegetation fraction| / sqrt(u_before² + u_after²), where u is the binomial standard error sqrt(p(1−p)/n) of the cell vegetation fraction. A cell is flagged as changed only if ChangeScore > 3 **and** Δ vegetation fraction < −0.10. Alignment error is 0.0 m by construction (identical coordinates), so no cell is excluded for alignment; cells with < 50 points in either observation are excluded, never flagged (13 cells). Missing or misaligned points are never classified as deforestation — by construction everything outside the patches is unchanged, so a detection outside a patch is a false positive by definition.

**Results — tile 5080_54400, 2,513 cells (2,500 evaluated, 13 excluded for < 50 points).** 5,144 vegetation points removed out of 8,487 vegetation points inside the patches (60.6% realised removal vs 60% specified). Ground truth: 151 changed cells. Detector flagged 66 cells.

| Metric | Value |
|---|---|
| Precision | 1.0000 (66 TP, 0 FP) |
| Recall | 0.4371 (66 TP, 85 FN) |
| F1 | 0.6083 |
| IoU | 0.4371 |
| Accuracy (cell level) | 0.9660 |
| False-positive rate on unchanged areas | 0.0000 (0 / 2,349 unchanged cells) |

The detector never fires outside the patches — zero false positives on unchanged areas, which is the behaviour the standing rule requires. Recall is low (0.44) and the reason is identified, not hidden: two thresholds bind. Of the 85 missed cells, 44 (52%) had baseline vegetation fraction below 0.17 and could not cross the 0.10 drop threshold at 60% removal (0.6 × baseline < 0.10). Of the other 41, the median |Δ vegetation fraction| was 0.13 — above the drop threshold — but the median ChangeScore was 2.7, just below the 3.0 threshold: the score threshold, driven by binomial uncertainty in lower-count cells, is the second binding constraint. The detector is therefore conservative by design at this removal fraction; both thresholds, not the ChangeScore computation itself, limit recall. Uncertainty handling behaved as specified: 13 low-count cells were excluded and none was flagged; alignment error was 0.0 m by construction, so no region was excluded for alignment and none was wrongly flagged for it.

Full cell table: `experiments/results/change_detection_week3_5080_54400.csv`. Synthetic pair + mask: `data/synthetic/synthetic_5080_54400_altered.npz`, `data/synthetic/synthetic_5080_54400_change_mask.npz`. Figure: `experiments/figures/change_map_week3_5080_54400.png`.

## 11. Importance Map and Real 2D Check (Week 3)

**Importance map** (`src/environmental_ai/importance_map.py`; `scripts/build_importance_map.py`; 14.5 s incl. classifier inference). Per 10 m cell, score = 0.4·|Δveg|/0.6 (clipped) + 0.3·ChangeScore/10 (clipped) + 0.2·mean predicted vegetation probability + 0.1·spatial extent (fraction of the 8 neighbouring cells flagged changed). Persistence = 1 for flagged cells, 0 otherwise (single synthetic pair — recorded honestly, not inflated). Thresholds from the config: ≥ 0.7 high, ≥ 0.4 medium, else low. Excluded cells are forced to low. Output CSV is the format the later semantic encoder consumes (one row per cell: coordinates, score, priority, components, `is_synthetic=True`).

**Results — tile 5080_54400, 2,513 cells: high 0, medium 13, low 2,500.** No cell reaches the 0.7 high threshold: with 60% partial removal the largest |Δ vegetation fraction| measured is 0.272, so the change-magnitude term contributes at most 0.4 × 0.272/0.6 ≈ 0.18 of the 0.4 available, and the total score tops out below 0.7. The 13 medium cells are the patch interiors with the largest vegetation loss. This is a calibration finding, not a failure: the config thresholds (0.7/0.4) were set before any change magnitudes were measured. Week 4 will revisit whether the thresholds or the removal fraction should change — and will record the decision either way rather than silently tuning thresholds to manufacture high-priority cells. File: `experiments/results/importance_map_week3_5080_54400.csv` (+ figure `experiments/figures/importance_map_week3_5080_54400.png`).

**Complementary real 2D check — TreeSatAI Sentinel-2 (NOT 3D validation).** 14 co-located multi-year sample pairs were found in the TreeSatAI GeoJSON (same 10 m cell, different YEAR). Mean NDVI per 60 m Sentinel-2 patch (bands B04 red, B08 NIR, documented order B02…B09): **mean |ΔNDVI| = 0.0270, max 0.0759, 0 of 14 pairs with |ΔNDVI| > 0.1**. NDVI values 0.78–0.90 are consistent with healthy forest. Interpretation, stated plainly: at these 14 unchanged forest locations the real 2D signal is stable year to year, with small variation. This **does not** validate the 3D change detector (no point clouds are involved) and no 3D claim is drawn from it. Limitation: pairing relies on the triplet YEAR field; the S2 mosaic year per patch is not separately recorded in the archive. File: `experiments/results/treesatai_2d_check.csv`; script `scripts/treesatai_2d_check.py` (2.2 s).

## 12. Limitations and Open Problems

1. **Subsample, not full tiles.** 2,088,144 processed points out of 77,435,851 (2.7%). All metrics are on the documented subsample.
2. **PointNet, not PointNet++.** Locality is limited to the global-pool context; per-point errors concentrate at vegetation/ground boundaries. Week 5 upgrade path if a locality gap is shown.
3. **Single-tile change detection, one removal fraction (60%), one patch geometry.** Recall is threshold-bound (§10); other fractions/geometries are untested.
4. **Synthetic change only.** No real temporal 3D result exists in Phase 1; the only real temporal result is the 2D NDVI check (§11).
5. **Importance thresholds uncalibrated** (§11) — no high-priority cells in Week 3. **Open Week 4 decision — do not silently tune.**
6. **Class imbalance across tiles.** Tile 5110_54320 is 57.8% vegetation vs 22.7–30.7% elsewhere; it dominates the train set's vegetation examples.
7. **Val accuracy plateau + train-loss decline** indicates mild overfitting after epoch 4; best-epoch weights were kept, but no early stopping was implemented (Week 4/5 item).
8. **8iVFB still not downloaded** (VM network block on plenodb.jpeg.org/mpeg-pcc.org — manual step documented in `research/dataset_selection.md` §6, optional). SensatUrban needs Google Form registration; SemanticKITTI velodyne needs KITTI registration.
9. **Bugs found and fixed during Week 3 (recorded, not hidden).** (a) `predict_points` applied an inverse permutation to predictions already in input order → first test evaluation scored accuracy 0.586 / macro F1 0.499. Fixed; corrected metrics are those in §9. (b) `append_metrics_row` wrote each row's own column set → per-tile rows carried the pooled accuracy plus a trailing `accuracy_macro` column; change-detection rows had shifted columns. Fixed (fixed `METRICS_COLUMNS` order) and the CSV was rebuilt from the per-experiment JSON files; all rows now have 24 columns and correct values. The buggy numbers were never reported anywhere else.
10. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.

## 13. Experimental Observations

- **Tile-to-tile variation is large and real:** test-tile accuracy differs by 5.8 points (0.8449 vs 0.9024) and vegetation F1 by ~0.10, under identical training — single-tile results must not be generalised.
- **The conservative detector is a design property, not an accident:** precision 1.0000 with recall 0.4371 follows directly from the two thresholds (§10); lowering either threshold trades false positives for recall, and that trade-off must be measured, not assumed (Week 4 threshold sweep).
- **Importance scores are magnitude-capped by the experiment, not by the formula:** the 0.272 maximum |Δveg| at 60% removal caps the magnitude term at ~0.18, so the 0.7 high threshold is unreachable at this removal fraction regardless of the other terms — calibration must consider removal fraction and thresholds together.
- **Low vegetation is the classification bottleneck:** vegetation recall 0.7599 vs non-vegetation recall 0.9226, with errors concentrated at low-vegetation/ground boundaries (< 1 m height difference at 0.5 m voxels).
- **The real 2D signal is stable where nothing changed:** |ΔNDVI| ≤ 0.0759 across 14 multi-year pairs — consistent with the synthetic experiment's assumption that unchanged areas stay unchanged, but it does not validate the 3D detector.

## 14. Next Steps (Weeks 4–16)

- **Weeks 4–5:** complete classifier training/evaluation on the full DALES 2 train/test split (all 4 train tiles train, both test tiles test); change detection on both test tiles; decide and document the importance-map threshold calibration; refine the importance map; early stopping; PointNet++ upgrade only if a locality gap is shown.
- **Weeks 6–7:** importance-aware DeepJSCC encoder-decoder (three fidelity levels driven by the importance map), trained on DALES 2 features; Chamfer Distance, D1/D2 PSNR vs the non-semantic DeepJSCC baseline.
- **Week 8:** AWGN and Rayleigh channel simulation, SNR sweeps, bitrate/throughput/latency of the semantic link.
- **Weeks 9–10:** MAPPO with CTDE (1 gNB, 3 devices; three agent types) vs Single-Agent PPO, Independent PPO, Round Robin and non-semantic baselines — reported honestly, with no assumed improvements.
- **Week 11:** energy and latency optimisation (E_total, L_total, reward/latency trade-off; Joules/frame, energy/bit).
- **Week 12:** multi-user evaluation against all 7 baselines under consistent conditions.
- **Weeks 13–14:** the 10 ablation studies; validation of the 4 expected contributions against the evidence — only claimed if the evidence supports them.
- **Weeks 15–16:** full results analysis, publication-quality figures/tables, complete draft paper in IEEE conference format (LaTeX + PDF), every number traceable to a measured run.

## 15. File Inventory (Phase 1)

**Reports and research (under `EcoHolo-6G/research/`):** `week1_summary.md`, `week2_summary.md`, `week3_summary.md`, `literature_review.md`, `literature_comparison.csv`, `research_gap.md`, `research_problem.md`, `research_objectives.md`, `preliminary_research_methodology.md`, `methodology.md` (identical copy), `references.bib` (28 entries), `dataset_comparison.md`, `dataset_selection.md`, `dataset_metadata.csv` (14 rows), `environmental_analysis.md`, `experiment_protocol.md`, `ecoholo_architecture.png`.

**Code (under `EcoHolo-6G/`):** `src/data/{pointcloud_utils,preprocessing,dataset_loader,data_integrity_check}.py`; `src/environmental_ai/{feature_extraction,environmental_feature_extraction,vegetation_classifier,change_detection,importance_map}.py`; `src/evaluation/{metrics,confusion_matrix,evaluation}.py`; `src/visualization/dataset_visualization.py`; `scripts/{download_data,preprocess_data,train_model,evaluate_model,run_change_detection,build_importance_map,treesatai_2d_check}.py`; `train.py`; `visualize.py`; `tests/test_{dataset,preprocessing,features,metrics}.py`.

**Configs:** `configs/{dataset_config,preprocessing_config,training_config}.yaml`.

**Results (under `EcoHolo-6G/experiments/`):** checkpoints `pointnet_week3.pt`; logs `train_week3.json`, `preprocess_log.txt`; results `experiment_metrics.csv`, `week3_pointnet_metrics.json`, `change_detection_week3_5080_54400.csv`, `change_detection_week3_metrics.json`, `importance_map_week3_5080_54400.csv`, `preprocess_summary.json`, `treesatai_2d_check.csv`; figures `confusion_matrix_week3_pointnet.png`, `change_map_week3_5080_54400.png`, `importance_map_week3_5080_54400.png`, `loss_accuracy_week3.png`, `vegetation_classification_week3_5080_54400.png`, `ecoholo_architecture.png`, plus dataset visualisations and point-cloud figures.

**Data (git-ignored, not in the repo):** `data/raw/` (~1.12 GiB: DALES 2 6 tiles, TreeSatAI, SemanticKITTI labels), `data/processed/` (6 tiles, `.npz` + `*_cells.csv`), `data/synthetic/synthetic_5080_54400_*`.

**Tests:** full suite 31 passed, 0 failed (138.6 s, Week 3).

---

*This report contains only results from experiments actually performed in Weeks 1–3. No results for DeepJSCC, channel, MAPPO, energy, multi-user, ablation or paper work are claimed here; those stages are planned in §14.*
