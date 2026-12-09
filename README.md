# EcoHolo-6G

**Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks**

Phase 1 — Research Foundation, Dataset Preparation and Environmental Intelligence
(Weeks 1–3 of the project plan).

## What this is

EcoHolo-6G will eventually be an intelligent communication framework that uses
semantic communication and multi-agent reinforcement learning (MAPPO) to transmit
environmentally significant 3D information while minimising wireless communication
energy. The primary application is forest conservation and environmental
degradation monitoring: deforestation, vegetation degradation, forest-cover
changes, terrain changes and environmental hotspots.

Phase 1 does **not** build the communication system. It establishes the scientific
foundation only:

> **Audience (10 Dec 2026):** this Phase 1 work is the internship/onboarding
> project for **Dr. Saeed Hamood Alsamhi, University of Galway, Insight Centre
> for Data Analytics** (B5G/6G, tethered-UAV coverage and beamforming, IoT, AI
> for sustainability). Frame the report and architecture for presentation to
> him. Do not message him — drafts only; the user sends or approves first.
> The earlier Mumbai air-quality project is dropped and none of its data,
> results or files are used here.

- **Week 1** — structured literature review (semantic communication, holographic-type
  communication, green 6G, multi-agent RL, environmental AI), verified research gap,
  problem, objectives, preliminary methodology, system architecture diagram.
- **Week 2** — dataset investigation and selection (DALES, SensatUrban, TreeSatAI,
  SemanticKITTI, 8iVFB), acquisition pipeline, loader, integrity checks,
  representative-sample visualisations.
- **Week 3** — point-cloud preprocessing, environmental feature extraction,
  preliminary vegetation classification, change detection (only claimed as real
  temporal change detection if temporal data exists), environmental importance map,
  evaluation.

## Repository layout

```
EcoHolo-6G/
    README.md
    requirements.txt
    configs/            dataset_config.yaml, preprocessing_config.yaml, training_config.yaml
    data/               raw/ processed/ synthetic/
    src/
        data/           dataset_loader.py, preprocessing.py, pointcloud_utils.py,
                        dataset_statistics.py
        environmental_ai/ vegetation_classifier.py, feature_extraction.py,
                        change_detection.py, importance_map.py
        visualization/  pointcloud_viewer.py, environmental_plots.py
        evaluation/     metrics.py, confusion_matrix.py, evaluation.py
    experiments/        checkpoints/ logs/ results/ figures/
    research/           literature_review.md, literature_comparison.csv,
                        research_gap.md, research_problem.md, research_objectives.md,
                        methodology.md, dataset_selection.md, experiment_protocol.md,
                        references.bib, week*_summary.md
    scripts/            download_data.py, verify_data.py, preprocess_data.py,
                        train_model.py, evaluate_model.py
    tests/              test_dataset.py, test_preprocessing.py, test_features.py,
                        test_metrics.py
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested on Python 3.12 (this machine). The user's machine runs Python 3.14 on WSL
Ubuntu; see the notes in `requirements.txt` for version pins and the Open3D
caveat. CPU execution is supported throughout; GPU is used automatically when
available (`torch.cuda.is_available()`).

Reproducibility: every script takes a `--seed` (default 42) and all configs live
in `configs/`. Do not hard-code paths or hyper-parameters in code.

## Week-by-week status

See `research/week1_summary.md`, `research/week2_summary.md`,
`research/week3_summary.md` for completed tasks, created files, actual outputs,
tests run, unresolved problems and the next week's plan.

## Scientific honesty rules (project standing rules)

- No fabricated citations, results or datasets. Every literature entry is verified
  against a reliable source (DOI / Crossref / publisher / arXiv).
- Synthetic data is never presented as real environmental observations.
- Vegetation classification is not change detection. Real temporal change detection
  is claimed only when the selected dataset contains genuinely comparable temporal
  observations.
- Missing or misaligned points are never classified as deforestation.
