# EcoHolo-6G — Research Objectives (Phase 1, Week 1)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Date:** 10 December 2026
**Source:** Project report, Section 5 (Research Objectives). This file reproduces the report's objectives exactly — it does not paraphrase them into different objectives. Each objective is tied to the research gap(s) it addresses (`research_gap.md`) and to the problem-statement requirement(s) it answers (`research_problem.md`).

## Primary objective

**To develop a multi-agent semantic communication framework for energy-efficient environmental monitoring in future 6G networks.**

This is the single primary objective of the project. It is addressed by all nine specific objectives below and is tested, in the end, by the comparative evaluation of report Section 12 (proposed MAPPO system versus G-PCC/V-PCC + LDPC, non-semantic DeepJSCC, Round Robin, single-agent PPO and independent PPO).

## Specific objectives

### 1. To develop an AI-based environmental feature extraction and change-detection system using 3D point-cloud data.
- **Gaps addressed:** Gap 4 (temporal 3D environmental change detection under communication constraints); Gap 1 (it produces the importance map that Gap 1's semantic system consumes).
- **Problem requirement:** 1 (identify environmentally significant information).
- **Phase:** Phase 1, Stage 3 (Weeks 4–5 in the 16-week timeline; dataset preparation in Week 3). Methods: noise removal, voxel downsampling, spatial normalisation, PointNet++/Point Transformer feature extraction, vegetation classification, spatially aligned temporal comparison.
- **Success criterion (Phase 1):** a working classification + change-detection pipeline on the selected Phase 1 dataset(s), evaluated with Precision/Recall/F1/IoU. No numerical target is assumed in advance.

### 2. To identify environmentally significant regions such as deforestation hotspots, vegetation degradation, and terrain changes.
- **Gaps addressed:** Gap 1 (defines what "importance" means); Gap 4 (the detection task itself).
- **Problem requirement:** 1.
- **Phase:** Phase 1, Stage 3. Output: a spatial environmental importance map based on the magnitude, confidence and significance of detected changes (report Section 6.2).
- **Success criterion (Phase 1):** importance maps produced for the selected dataset(s), with hotspots identifiable and quantified.

### 3. To develop an importance-aware semantic encoder-decoder using Deep Joint Source-Channel Coding (DeepJSCC).
- **Gaps addressed:** Gap 1 (environmental importance-aware semantic communication — the core gap).
- **Problem requirements:** 2, 3.
- **Phase:** Future work, Stage 4 (Weeks 6–7). Three fidelity levels (high/medium/low) adapting to environmental importance, available bandwidth, wireless channel quality, transmission energy budget and reconstruction quality requirements (report Section 6.3).
- **Success criterion:** reconstruction quality (Chamfer Distance, D1/D2 PSNR, SSIM, LPIPS) at each fidelity level, compared against non-semantic DeepJSCC and G-PCC/V-PCC + LDPC at equal bandwidth.

### 4. To design a multi-agent reinforcement learning architecture using MAPPO for intelligent semantic transmission and wireless resource allocation.
- **Gaps addressed:** Gap 3 (multi-agent resource allocation for environmental 3D data transmission — the core gap).
- **Problem requirement:** 4.
- **Phase:** Future work, Stage 6 (Weeks 9–10). CTDE/MAPPO with three agent types: Environmental Importance Agent, per-device Semantic Transmission Agent, Green Wireless Resource Allocation Agent at the gNB (report Section 6.4).
- **Success criterion:** the three-agent system beats Round Robin, single-agent PPO and independent PPO on the joint criteria of report Section 13 (quality, energy, latency, fairness) under identical conditions.

### 5. To optimize bandwidth allocation and transmission power according to environmental importance and channel conditions.
- **Gaps addressed:** Gap 3 (allocation); Gap 2 (the quality–energy trade-off the allocation must navigate).
- **Problem requirement:** 4.
- **Phase:** Future work, Stages 6–7 (Weeks 9–11). Subject to ΣB_i(t) ≤ B_max and ΣP_i(t) ≤ P_max (report Section 8).
- **Success criterion:** allocation decisions that respect the bandwidth/power constraints while maximising the weighted environmental reconstruction quality J.

### 6. To minimize total system energy consumption while maintaining environmental reconstruction quality.
- **Gaps addressed:** Gap 2 (joint optimisation of quality and energy); Gap 5 (end-to-end energy accounting).
- **Problem requirement:** 5.
- **Phase:** Future work, Stage 7 (Week 11), evaluated in Stages 8–9. Energy model E_total = E_sensing + E_preprocessing + E_encoding + E_transmission + E_decoding + E_reconstruction (report Section 8.1); reward R_t = αQ_environment − βE_total − λL_total − μD_environment + ηF_network (Section 8.3).
- **Success criterion:** a measured quality–energy Pareto frontier (Gap 2), not a single assumed percentage improvement. No numerical improvement is assumed in advance.

### 7. To evaluate the framework under different wireless channel conditions, including AWGN and Rayleigh fading.
- **Gaps addressed:** Gap 2 (quality/energy behaviour varies by channel); Gap 3 (robustness of the MARL allocation).
- **Problem requirement:** 6.
- **Phase:** Future work, Stages 5 and 8 (Weeks 8, 12). Channel model considers SNR, channel gain, transmission power, available bandwidth, noise variance and channel-state information (report Section 6.5); additional mmWave/5G/6G-inspired models may be introduced in advanced validation.
- **Success criterion:** performance curves (quality, energy, latency) versus SNR for both channel types.

### 8. To compare the proposed system with conventional compression, semantic communication, and reinforcement learning baselines.
- **Gaps addressed:** All gaps — comparison is the evidence each gap demands.
- **Problem requirements:** 2, 3, 4, 5, 6 (all, by comparison).
- **Phase:** Future work, Stage 9 (Week 12). Seven baselines (report Section 12): G-PCC + LDPC, V-PCC + LDPC, non-semantic DeepJSCC, Round Robin, single-agent PPO, independent PPO, proposed MAPPO. Comparisons use consistent channel conditions, reconstruction targets and resource budgets.
- **Success criterion:** a quantitative comparison on the Section 13 metrics. A "win" is defined per gap in `research_gap.md` (e.g. Gap 1: beat non-semantic DeepJSCC on environmental metrics at equal bandwidth).

### 9. To investigate the potential of the proposed framework for sustainable environmental monitoring using future 6G networks.
- **Gaps addressed:** Gap 5 (sustainability metrics); Gap 2 (energy–quality trade-off as a sustainability question).
- **Problem requirements:** 5, 6.
- **Phase:** Throughout; synthesis in Stage 10 (Weeks 15–16) and the conference manuscript. Applications per report Section 18: forest conservation, biodiversity monitoring, water resource management, climate resilience, sustainable communication.
- **Success criterion:** an evidence-based assessment of whether semantic intelligence and cooperative AI can enable more sustainable, resource-efficient and reliable environmental monitoring in 6G — including the honest reporting of cases where they cannot (e.g. if energy savings do not materialise at the system level, report Section 19, limitation 8).

## Objective–gap traceability

| Objective | Gap 1 (importance-aware SemCom) | Gap 2 (quality–energy) | Gap 3 (multi-agent allocation) | Gap 4 (3D temporal change) | Gap 5 (energy accounting) |
|---|---|---|---|---|---|
| 1. Feature extraction & change detection | supporting | — | — | primary | — |
| 2. Identify significant regions | primary | — | — | primary | — |
| 3. Importance-aware DeepJSCC | primary | supporting | — | — | — |
| 4. MAPPO architecture | — | supporting | primary | — | — |
| 5. Bandwidth & power optimisation | — | supporting | primary | — | — |
| 6. Minimise total energy | — | primary | supporting | — | primary |
| 7. Evaluate under AWGN & Rayleigh | — | supporting | supporting | — | — |
| 8. Compare with baselines | primary (evidence) | primary (evidence) | primary (evidence) | primary (evidence) | primary (evidence) |
| 9. Investigate sustainable monitoring | — | supporting | — | — | primary |

## Notes

- Objectives 1–2 are Phase 1 work (Stages 1–3, Weeks 1–5). Objectives 3–9 are future work (Stages 4–10, Weeks 6–16) and are stated here so that Phase 1 decisions (dataset choice, importance-map definition, metric choice) are made against them, not in isolation.
- None of the nine objectives carries a numerical target. Per the project report (Section 16), no numerical performance improvement is assumed in advance; all improvements will be established through experiments.
- The four proposed contributions (report Section 15) map to objectives 3, 4, 6 and 9 respectively, and must be validated against the literature (`research_gap.md`) before being claimed as novel.
