# EcoHolo-6G — Dataset Comparison (Phase 1, Week 2)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Date:** 10 December 2026
**Basis:** project report §6.1 dataset table and §9 Stage 2; Week 1 literature
review §E (E1 DALES, E2 SensatUrban, E3 SemanticKITTI, E6 TreeSatAI) and
research gap 4 (no temporally paired 3D environmental dataset exists).
Every access claim below was checked live on 10 Dec 2026 on the official
distribution page or API; where a detail could not be verified it is
marked as such instead of guessed.

**Selection (summary — full justification in `dataset_selection.md`):**
primary **DALES 2** (renovated DALES); secondary **TreeSatAI**;
optional dynamic **8iVFB v2**. SensatUrban and SemanticKITTI were
investigated and not selected (see §6).

---

## 1. Comparison table

| Criterion | DALES / DALES 2 | SensatUrban | TreeSatAI | SemanticKITTI | 8iVFB v2 |
|---|---|---|---|---|---|
| Environmental relevance | **High.** Aerial LiDAR of urban/suburban/rural scenes; vegetation class (DALES 2 splits it into Vegetation + Tree) | Low–medium. Urban only; vegetation is one of 13 classes (trees/shrubs/hedges) | **High (forest).** 20 European tree species, forest-cover labels; the only forest-specific dataset | Low. Urban roads; vegetation 26.7% of points but driving context, no forest scenes | None. Human bodies, entertainment/standardisation content |
| Availability (10 Dec 2026) | Original DALES link **dead** (go.udayton.edu/dales3d → generic UD page; UD blog page also gone). **DALES 2 works**: Hugging Face, no registration | **Registration required.** Google Form (email, name, institution + non-commercial agreement); link on confirmation page | **Open.** Zenodo, no registration | **Registration required** for the 80 GB velodyne data (KITTI, cvlibs.net). Labels (179 MB) via a direct asset link on semantic-kitti.org | **Open.** JPEG Pleno Database (plenodb.jpeg.org); also MPEG PCC content database |
| Licensing | DALES 2: **MIT**. Original DALES: no licence stated in the paper | Repo MIT; **data CC BY-NC-SA** (per download form) | **CC BY 4.0** | **CC BY-NC-SA** | Research use per JPEG Pleno Database terms; licence file included with the data |
| File size (full release) | DALES 2: **2.77 GB** (29 train + 11 test LAZ tiles, ~60–105 MB each) | ~3 billion points in PLY; release size not published on the repo (tens of GB) | **~14 GB** (20 aerial species zips + S1 + S2 + labels + geojson) | **~80 GB** velodyne + 179 MB labels (+ 700 MB voxel data) | 4 sequences × 300 frames; full archive multi-GB (per-sequence zips) |
| Point-cloud format | **.laz** (LAS 1.4 compressed; also .las/.txt/.ply in original DALES) | **.ply** (per-point integer class label) | **Not a point cloud.** GeoTIFF image patches + GeoJSON + JSON labels | **.bin** (float32 x,y,z,reflectance) + **.label** (uint32; low 16 bits class, high 16 bits temporally consistent instance id) | **.ply** voxelized (10-bit), RGB colour |
| Annotation quality | Hand-labelled; DALES 2 adds human-in-the-loop revision, instance ids, 15-class taxonomy | Hand-labelled, 13 classes from 31 fine-grained categories; York split unlabelled | Labels from Lower Saxony forest administration/inventory data (authoritative, not hand-drawn); multi-label proportions per patch | Dense point-wise labels; poses from SuMa SLAM; test labels hidden (evaluation service) | **No semantic labels.** Geometry + colour only |
| Temporal availability | **None.** Single period | **None.** Single period | **Multi-year, 2D.** Aerial orthophotos 2011–2020; Sentinel-1/2 mosaics 2015–2020 (one summertime mosaic per sample, not paired before/after) | **True sequences** (10 Hz revisits, 22 sequences, 43,000+ scans) — but of roads, not environmental change | **True sequences** (30 fps, 300 frames per sequence) — but of people, not environment |
| Change-detection suitability | **No real temporal pairs.** Only via synthetic change (strategy (a)) | **None.** Single period, urban | **Partial (2D only).** Multi-year Sentinel imagery can show real forest change at 10 m, but no paired change labels and no 3D | **Poor for environment.** Revisits exist, but no environmental change labels; scenes are roads; change is ego-motion + traffic | **None for environment.** Dynamic, but content is human motion |
| Semantic-communication suitability | **High.** Large aerial scenes, vegetation importance is well defined, standard segmentation benchmarks (PointNet++ etc.) | Medium. Urban-scale 3D, huge volume quantifies the transmission problem; vegetation is a minor class | Low for point clouds (no 3D data); high as a complementary 2D forest signal | Medium. Sequential LiDAR is the standard testbed for point-cloud transmission, but the task is driving, not monitoring | **High (future).** The MPEG CTC dynamic point-cloud corpus; the standard test data for V-PCC/G-PCC and learned point-cloud codecs |

---

## 2. Per-dataset investigation notes

### 2.1 DALES (Varney et al. 2020) and DALES 2 (Bendjilali et al. 2026)

**What it is.** The Dayton Annotated LiDAR Earth Scan (DALES): over
505 million hand-labelled points over 10 km² (Surrey, BC, Canada),
40 scenes of 500 × 500 m, collected with a Riegl Q1560 dual-channel
ALS flown at 1,300 m. Original taxonomy: 8 classes (ground, vegetation,
cars, trucks, poles, power lines, fences, buildings) + unknown; split
29 train / 11 test. Benchmarked with KPConv, ConvPoint, PointNet++,
PointCNN, ShellNet and Superpoint Graphs. DALES Objects (Singer &
Asari 2021, IEEE Access, DOI 10.1109/ACCESS.2021.3094127) extends it
with intensity and instance labels.

**Access — verified 10 Dec 2026.** The access route given in both
papers, `go.udayton.edu/dales3d`, no longer reaches the dataset: it
redirects to a generic University of Dayton engineering-research page,
and the UD blog post linked from the DALES 2 card is also gone. The
original DALES is therefore **not directly downloadable from its
official link as of this week**. The working distribution is **DALES 2**
(Bendjilali et al., "DALES 2: A Renovated Aerial LiDAR Benchmark for
3D Scene Understanding", CVPR 2026 workshop USM3D), which re-annotates
the same geography with a refined **15-class taxonomy** (Ground,
Vegetation, Car, Powerline, Fence, **Tree**, Pick-up, Van & Truck,
Heavy-duty, Utility pole, Light pole, Traffic pole, Habitat, Complex,
Annex), per-point classification + cross-class unique instance ids,
and companion scene graphs. It is distributed on Hugging Face
(`mbendjilali/DALES-2`, 2.77 GB, LAZ tiles, **MIT licence**, no
registration). The DALES 2 card and paper both state that the original
DALES and DALES Objects papers should still be cited when comparing to
prior work on that geography.

**Why the re-annotation helps this project.** The split of the old
single `vegetation` class into generic `Vegetation` (stuff, class 1)
and `Tree` (instance, class 5) is directly useful for forest
monitoring: trees are the objects whose removal constitutes
deforestation, while low vegetation is background. Week 3 groups
classes 1 + 5 as vegetation (see `src/data/dataset_loader.py`).

**Limitations.** Single time period — no real change detection from
DALES alone (gap 4). Dayton/Surrey scenes only. Vegetation has no
species or degradation labels. The DALES 2 taxonomy is new (2026), so
published benchmark numbers for it are limited to the DALES 2 paper
itself (RandLA-Net, KPConv, PTv3).

### 2.2 SensatUrban (Hu et al. 2022)

**What it is.** Urban-scale UAV-photogrammetry point clouds:
nearly 3 billion richly annotated points (2,847M labelled) over
7.6 km² of Birmingham, Cambridge and York, UK. 13 classes (ground,
vegetation, building, wall, bridge, parking, rail, traffic road,
street furniture, car, footpath, bike, water) from 31 fine-grained
categories; York is unlabelled. PLY files with per-point integer
labels; train/test split by tile; hidden test set scored via CodaLab.
Baseline mIoU 23.71% (PointNet) to 37.29% (SPGraph); PointNet++ 32.92%.

**Access — verified 10 Dec 2026.** The official repo
(`github.com/QingyongHu/SensatUrban`, MIT licence) points at a Google
Form for the data: https://forms.gle/m4HJiqZxnq8rmjc8A — email, name
and institution are required, plus agreement that the data are for
non-commercial research only and will not be redistributed
(**CC BY-NC-SA**). The download link appears on the form's
confirmation page after submission. **Not downloaded in Week 2: a
form submission in the user's name is a registration step, and the
task forbids bypassing registration.** Steps are documented in
`dataset_selection.md` §5 so the user can register later.

**Limitations for this project.** Urban only (no forest or natural
scenes); single period; photogrammetry rather than LiDAR (different
noise/occlusion behaviour, no intensity); vegetation is a minor,
hard class; the full release is tens of GB in PLY. Its value here is
as a cross-domain generalisation check, not as environmental data.

### 2.3 TreeSatAI (Ahlswede et al. 2023)

**What it is.** The TreeSatAI Benchmark Archive: 50,381 multi-sensor
image triplets (aerial colour-infrared orthophotos at 20 cm,
Sentinel-1 SAR, Sentinel-2 multispectral) for Lower Saxony, Germany,
with labels for 20 European tree species (15 genera), 12 age classes,
forest stand type, foliage type and land cover, derived from forest
administration data. Patches are 60 m (aerial 304 × 304 px) and
200 m; fixed 90% train / 10% test split
(`train_filenames.lst` / `test_filenames.lst`). Published version:
Earth Syst. Sci. Data 15, 681–695, DOI 10.5194/essd-15-681-2023
(preprint DOI 10.5194/essd-2022-312, as cited in Week 1).

**Access — verified 10 Dec 2026.** Zenodo record 6780578 (v1.0.1;
concept DOI 10.5281/zenodo.6598390), **CC BY 4.0, open access, no
registration**. File list and MD5 checksums were read from the Zenodo
API (`https://zenodo.org/api/records/6780578/files`). The archive is
~14 GB in total: 20 aerial species zips (64 MB–2.0 GB each), `s1.zip`
(320 MB), `s2.zip` (510 MB), `labels.zip` (0.58 MB), `geojson.zip`
(8 MB), split lists and a documentation PDF.

**Temporal content.** Aerial patches come from summertime orthophotos
of 2011–2020 and Sentinel-1/2 patches from summertime mosaics of
2015–2020. Each triplet is synchronised across sensors, but a sample
is a single-date mosaic, not a paired before/after observation, and
there are no change labels. TreeSatAI therefore supplies a **real
multi-year 2D forest signal** (usable in Week 3 for a Sentinel-2
sanity check) but **not** paired 3D temporal change data.

**Limitations.** No point clouds at all — it cannot train or validate
the 3D vegetation classifier directly. Central Europe only; species
classification, not deforestation detection. Class imbalance is
severe (212 to 6,591 samples per class).

### 2.4 SemanticKITTI (Behley et al. 2019)

**What it is.** Point-wise annotation of all 22 sequences of the
KITTI Odometry Benchmark (Velodyne HDL-64E): 43,000+ scans, 4.5B+
points, 28 classes (25 used for multi-scan evaluation). Format:
`.bin` (float32 x, y, z, reflectance) + `.label` (uint32; lower
16 bits = class, upper 16 bits = temporally consistent instance id),
`poses.txt` (SuMa SLAM poses), `semantic-kitti.yaml` (class map,
learning map, splits: train sequences 00–07, 09, 10; validation 08;
test 11–21). Vegetation is class 70 (26.7% of points), trunk 71,
terrain 72 — verified against the official yaml in the
`semantic-kitti-api` repo on 10 Dec 2026. Best reported single-scan
baseline (DarkNet53Seg) 49.9% mIoU.

**Access — verified 10 Dec 2026.** The official download page
(`semantic-kitti.org/dataset.html`) requires three steps: (1) KITTI
Odometry velodyne point clouds, 80 GB, from cvlibs.net — **KITTI
registration required**; (2) calibration data, 1 MB; (3) SemanticKITTI
label data, 179 MB, from a direct asset link
(`semantic-kitti.org/assets/data_odometry_labels.zip`). The voxel
scene-completion data (v1.1, 700 MB) are also served from the same
site. **Week 2 outcome:** the label archive was downloaded (see
`dataset_selection.md`); the 80 GB velodyne data were **not**
downloaded — registration-gated. Labels without scans cannot train a
model; they are retained only as a format reference and a record that
the acquisition path works.

**Limitations for this project.** Driving-oriented urban road scenes;
no forest; no environmental change labels — the "temporal" content is
ego-motion revisits of the same roads, not environmental change.
Vegetation is roadside greenery, not forest canopy. At 80 GB plus
registration it is also the most expensive dataset to acquire.

### 2.5 8iVFB v2 (d'Eon et al. 2017 — MPEG input document, not a paper)

**What it is.** 8i Voxelized Full Bodies v2: dynamic voxelized point
clouds of four human subjects — longdress, loot, redandblack,
soldier — 300 frames each at 30 fps, 10-bit voxelization, .ply with
RGB colour. The standard MPEG Common Test Condition training set for
point-cloud compression (V-PCC/G-PCC) and learned codecs.

**Citation — verified in Week 1 and again here.** No peer-reviewed
paper and no Crossref record exist for 8iVFB. The citable sources
are the **JPEG Pleno Database project page**
(https://plenodb.jpeg.org/, which lists "8i Voxelized Full Bodies
(8iVFB v2) — A Dynamic Voxelized Point Cloud Dataset" under Point
Cloud) and the MPEG input document: d'Eon, E., Harrison, B., Myers,
T. & Chou, P. A., "8i voxelized full bodies — A voxelized point cloud
dataset", ISO/IEC JTC1/SC29 Joint WG11/WG1 (MPEG/JPEG) input document
WG11M40059/WG1M74006, 2017. **No citation was invented for it.**

**Access — verified 10 Dec 2026.** The JPEG Pleno Database lists the
dataset with licensing information included with the images
(research use). The MPEG PCC content database
(`mpeg-pcc.org/index.php/pcc-content-database/`) also hosts PCC test
material. No registration is required. The Week 2 download resolves
the link from the official PlenoDB index page at run time (see
`scripts/download_data.py`, `download_8ivfb`).

**Limitations.** No semantic labels; no environmental content at all
— human bodies for entertainment/standardisation. Its only role in
EcoHolo-6G is as the **optional dynamic point-cloud corpus** for
future DeepJSCC/communication experiments (report §6.1, §12
baselines), where temporal point-cloud sequences are needed to test
transmission, not to learn about forests.

---

## 3. What the comparison does not claim

* No dataset above provides temporally paired 3D environmental scans.
  That is research gap 4, and it is the reason Week 2 decides the
  change-detection strategy in `dataset_selection.md` §4 instead of
  pretending a dataset solves it.
* File sizes are the publishers' stated sizes for the full releases,
  not the Week 2 subsets actually downloaded (those are in
  `dataset_metadata.csv`).
* Licence statements are as published on the distribution pages on
  10 Dec 2026. The original DALES paper states no dataset licence;
  only DALES 2 states one (MIT).
