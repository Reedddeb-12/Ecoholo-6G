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


