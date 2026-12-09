# EcoHolo-6G — Preliminary Research Methodology (Phase 1, Week 1)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Date:** 10 December 2026
**Source:** Project report, Sections 6–14 and 17. This file follows the report's 10-stage methodology, its mathematical formulation, technology stack, experimental setup, baselines, metrics and ablations. Stages 1–3 are Phase 1 (Weeks 1–3 in the Phase 1 plan; Weeks 1–5 in the 16-week timeline); **Stages 4–10 are future work and are marked as such throughout — they are not claimed as done.**
**Reproducibility:** random seed **42** is the project seed wherever stochastic elements occur (dataset splits, sampling, network initialisation, channel realisations, MAPPO training). All experiments will record the seed, library versions and configuration files.

## 1. System overview

EcoHolo-6G consists of six functional modules (report Section 6), arranged in four operational layers (Section 7):

| Layer | Modules | Function |
|---|---|---|
| Layer 1 — Environmental Sensing | Module 1: Environmental Data Acquisition | UAV-based LiDAR point clouds (including tethered-UAV sensing), satellite imagery, forest-cover and vegetation data, 3D scenes, IoT measurements |
| Layer 2 — Environmental Intelligence | Module 2: Feature Extraction and Change Detection | Noise removal, voxel downsampling, normalisation, vegetation classification, spatially aligned temporal comparison, importance map |
| Layer 3 — Intelligent Communication | Module 3: Semantic Encoder (DeepJSCC); Module 4: MARL (CTDE/MAPPO); Module 5: Wireless Channel | Importance-aware semantic encoding (three fidelity levels), three-agent reinforcement learning, AWGN and Rayleigh fading transmission |
| Layer 4 — Reconstruction and Monitoring | Module 6: Reconstruction and Digital Twin | Decoded point-cloud reconstruction, change maps, hotspots, reconstruction errors; optional Gerchberg–Saxton / angular-spectrum phase-only hologram module |

Overall sequence: Environmental Data Acquisition → Environmental Feature Extraction → Importance Estimation → Semantic Encoding → Wireless Channel → Semantic Decoding → Environmental Reconstruction. The multi-agent controller interacts with the semantic encoder and the wireless resource allocator (see `ecoholo_architecture.png`).

## 2. Mathematical formulation (project report, Section 8)

Let the wireless network contain N environmental monitoring devices sharing a common base station. Define Q_i(t) as the environmental reconstruction quality of user i, E_i(t) the total energy consumption of user i, B_i(t) the allocated bandwidth, P_i(t) the transmission power, L_i(t) the end-to-end latency, and w_i(t) the environmental importance weight. The main objective is to maximise weighted environmental reconstruction quality:

**Objective:** maximise J = E[ Σ_{t=0}^{T} γ^t Σ_{i=1}^{N} w_i(t) Q_i(t) ]

**Subject to:** Σ B_i(t) ≤ B_max (bandwidth); Σ P_i(t) ≤ P_max (transmission power); Σ E_i(t) ≤ E_max (energy); L_i(t) ≤ L_max (latency), where γ is the reinforcement-learning discount factor.

**Total energy model (Section 8.1):** E_total = E_sensing + E_preprocessing + E_encoding + E_transmission + E_decoding + E_reconstruction. This formulation considers the energy consumed throughout the complete environmental communication pipeline.

**End-to-end latency (Section 8.2):** L_total = L_sensing + L_preprocessing + L_encoding + L_queue + L_transmission + L_decoding + L_reconstruction.

**Reinforcement-learning reward (Section 8.3):** R_t = αQ_environment − βE_total − λL_total − μD_environment + ηF_network, where Q_environment is environmental reconstruction quality, E_total total energy consumption, L_total end-to-end latency, D_environment environmental information loss, F_network network fairness, and α, β, λ, μ, η are reward coefficients. The reward components will be normalised and their coefficients evaluated through sensitivity experiments. A Lagrangian MAPPO formulation will be used to incorporate energy and latency constraints.

## 3. Ten-stage methodology (project report, Section 9)

### Stage 1 — Literature Review [PHASE 1 — DONE, Week 1]
Study semantic communication, DeepJSCC, Green 6G, holographic-type communication, environmental monitoring, and multi-agent reinforcement learning. **Delivered in Week 1:** 28 verified papers across five domains (`literature_review.md`, `literature_comparison.csv`, `references.bib`), research gaps (`research_gap.md`), problem statement and objectives. Verification rule: every citation resolved against Crossref or the arXiv API; no invented citations; one candidate dataset paper (8iVFB) excluded as unverifiable (see `week1_summary.md`).

### Stage 2 — Dataset Preparation [PHASE 1 — Weeks 2–3]
Acquire and preprocess environmental datasets, particularly aerial LiDAR and forest-monitoring data. Candidate datasets (report Section 6.1): DALES (aerial LiDAR, land-cover analysis), SensatUrban (3D semantic scene understanding), TreeSatAI (tree species and forest-cover analysis), SemanticKITTI (3D point-cloud semantic segmentation), 8iVFB (dynamic point-cloud communication experiments — note: no verifiable paper record located in Week 1; cite from its project page if used). Datasets will be evaluated according to environmental relevance, data format, annotation availability, temporal coverage, and suitability for the proposed research. **Known issue to resolve in Stage 2:** none of the reviewed datasets provides temporally paired, spatially registered 3D environmental scans (research gap (d)). Options to evaluate: synthetic change generation on DALES/SensatUrban tiles; pairing SemanticKITTI-style sequences; using TreeSatAI/Sentinel imagery as the temporal source. Preprocessing per report Section 6.2: noise removal, voxel downsampling, spatial normalisation. Seed 42 for all splits and sampling.

### Stage 3 — Environmental Intelligence [PHASE 1 — Weeks 3–5]
Develop vegetation classification, environmental feature extraction, and temporal change detection models. Possible models: PointNet++, Point Transformer, CNN-based architectures. The system will identify environmental changes by comparing spatially aligned observations from different time periods (reduction in vegetation density, changes in forest structure, deforestation regions, terrain modifications, environmental degradation hotspots). Output: a spatial environmental importance map based on the magnitude, confidence and significance of detected changes. Evaluation: Precision, Recall, F1-score, IoU (report Section 13).

### Stage 4 — Semantic Communication [FUTURE WORK — Weeks 6–7]
Develop the importance-aware DeepJSCC encoder–decoder (PyTorch) and evaluate its reconstruction performance. Three operating levels: high-fidelity (preserves critical environmental changes and important spatial details), medium-fidelity (retains moderately important information while reducing data volume), low-fidelity (essential features only under severe bandwidth or energy limits). Compression adapts to environmental importance, available bandwidth, wireless channel quality, transmission energy budget and reconstruction quality requirements. Evaluation: Chamfer Distance, D1/D2 PSNR, SSIM, LPIPS, bitrate.

### Stage 5 — Wireless Channel Modelling [FUTURE WORK — Week 8]
Implement AWGN and Rayleigh fading channels; investigate semantic transmission performance under different SNR conditions. Channel model considers SNR, channel gain, transmission power, available bandwidth, noise variance and channel-state information. Additional mmWave and 5G/6G-inspired channel models may be introduced during advanced network validation.

### Stage 6 — Multi-Agent Reinforcement Learning [FUTURE WORK — Weeks 9–10]
Develop the MAPPO-based multi-agent environment with three agent types under CTDE: (1) Environmental Importance Agent — analyses environmental features, detects significant changes, estimates spatial importance, generates transmission priorities; (2) Semantic Transmission Agent (one per monitoring device) — selects compression levels, adjusts semantic fidelity, prioritises important features, adapts to channel conditions; (3) Green Wireless Resource Allocation Agent (at the gNB) — allocates bandwidth, controls transmission power, schedules devices, observes CSI, minimises communication energy, maintains fairness and latency requirements. Environment tooling: Gymnasium, PettingZoo.

### Stage 7 — Energy and Latency Optimisation [FUTURE WORK — Week 11]
Integrate energy models, transmission power constraints and latency-aware reward functions (Section 2 above; Lagrangian MAPPO). Sensitivity experiments on the reward coefficients α, β, λ, μ, η. Deliverable: the quality–energy Pareto frontier (research gap (b)), not a single assumed percentage improvement.

### Stage 8 — Multi-User Evaluation [FUTURE WORK — Week 12]
Evaluate performance under different numbers of monitoring devices and wireless channel conditions. Initial setup (report Section 11): one simulated gNB, three environmental monitoring devices, configurable multi-user scenarios, shared wireless bandwidth, limited transmission power, different environmental importance levels, variable SNR, dynamic channel conditions. Initial evaluation uses Python-based channel simulation; subsequently ns-3 and 5G-LENA will be used for network-level validation where integration is feasible.

### Stage 9 — Comparative Analysis [FUTURE WORK — Week 12]
Compare the proposed framework against conventional communication and learning-based baselines (report Section 12): (1) G-PCC + LDPC, (2) V-PCC + LDPC, (3) non-semantic DeepJSCC, (4) Round Robin, (5) single-agent PPO, (6) independent PPO, (7) proposed MAPPO. Comparisons use consistent channel conditions, reconstruction targets and resource budgets. A "win" is defined per gap in `research_gap.md`.

### Stage 10 — Research Documentation [FUTURE WORK — Weeks 15–16]
Prepare experimental results, graphs, mathematical analysis and a conference-ready research manuscript. Includes the ablation studies (Section 5 below) and network validation (Weeks 13–14).

## 4. Technology stack (project report, Section 10)

Python; PyTorch (deep learning, DeepJSCC); Open3D, PyTorch3D (3D point-cloud processing); NumPy, Pandas, Rasterio, GeoPandas (environmental data processing); PointNet++, Transformer (feature extraction); DeepJSCC (semantic communication); CNN, Point Transformer (change detection); MAPPO, PPO (reinforcement learning); Gymnasium, PettingZoo (multi-agent environment); Python AWGN/Rayleigh simulation, ns-3 (wireless simulation); 5G-LENA (network validation); Matplotlib, Plotly (visualisation); Three.js, React.js (digital twin); FastAPI (backend); PostgreSQL/PostGIS (database, if required).

## 5. Evaluation metrics (project report, Section 13)

| Category | Metrics |
|---|---|
| Environmental analysis | Precision, Recall, F1-score, IoU |
| 3D reconstruction | Chamfer Distance, D1 PSNR, D2 PSNR |
| Perceptual quality | SSIM, LPIPS |
| Communication | Bitrate, Throughput, SNR |
| Energy efficiency | Total energy, Joules/frame, Energy/bit |
| Latency | Average latency, P95 latency |
| Reliability | Deadline violation rate |
| Fairness | Jain's fairness index |
| Environmental impact | Estimated operational CO2-equivalent emissions |

A key research objective is to measure bandwidth and energy reduction at equivalent environmental reconstruction quality.

## 6. Ablation studies (project report, Section 14) [FUTURE WORK]

1. Without environmental importance estimation. 2. Without adaptive semantic compression. 3. Without the environmental importance agent. 4. Without cooperative MAPPO. 5. Without energy constraints. 6. Without latency constraints. 7. With different numbers of users. 8. Under different SNR conditions. 9. With different environmental importance distributions. 10. With different energy budgets. These experiments determine the individual contribution of each component — in particular, ablations 3 and 4 are the direct test of research gap (c), and ablations 1 and 2 of gap (a).

## 7. Limitations and risks (project report, Section 19)

1. Availability of high-quality temporal 3D environmental datasets. 2. Accurate spatial registration of point clouds acquired at different times. 3. Balancing semantic reconstruction quality and compression ratio. 4. Training stability in multi-agent reinforcement learning. 5. Accurate modelling of total processing and communication energy. 6. Meeting strict latency requirements under variable wireless conditions. 7. Integrating Python-based learning models with ns-3/5G-LENA. 8. Ensuring that improvements in bitrate translate into measurable system-level energy savings. The initial implementation will use simulated wireless channels and progressively introduce higher-fidelity network validation.

## 8. Timeline (project report, Section 17)

| Duration | Activities |
|---|---|
| Weeks 1–2 | Literature review, research gap, dataset selection |
| Week 3 | Dataset preprocessing and environmental feature extraction |
| Weeks 4–5 | Environmental classification and change detection |
| Weeks 6–7 | DeepJSCC encoder-decoder implementation |
| Week 8 | AWGN and Rayleigh channel modelling |
| Weeks 9–10 | MAPPO architecture and multi-agent environment |
| Week 11 | Energy and latency optimization |
| Week 12 | Multi-user experiments and baseline comparison |
| Weeks 13–14 | Ablation studies and network validation |
| Weeks 15–16 | Results analysis and conference paper preparation |

Phase 1 is Weeks 1–3 (foundation: literature, dataset preparation, environmental intelligence start). This methodology file is the Week 1 deliverable for Stage 1; Stages 2–3 plans above are preliminary and will be revised when dataset selection concludes in Week 2.
