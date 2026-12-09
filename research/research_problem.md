# EcoHolo-6G — Research Problem (Phase 1, Week 1)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Date:** 10 December 2026
**Source:** Project report, Section 3 (Problem Statement) and Section 4 (Research Motivation). This file reproduces the report's formulations exactly; it does not paraphrase them into different objectives. The supporting evidence for each clause is summarised from the Week 1 literature review (`literature_review.md`, 28 verified papers).

## Problem statement (project report, Section 3)

Conventional environmental monitoring systems generate large volumes of high-resolution spatial and temporal data. Transmitting these datasets over wireless networks creates substantial bandwidth requirements, increased energy consumption, and potential communication delays.

Existing communication approaches generally rely on conventional compression and transmission techniques that do not explicitly consider the environmental significance of transmitted information.

Additionally, environmental monitoring devices operating simultaneously may compete for limited wireless resources, making efficient resource allocation difficult.

The research problem is therefore to develop an intelligent communication framework that can:

1. **Identify environmentally significant information.**
2. **Reduce redundant data transmission through semantic compression.**
3. **Dynamically adapt transmission quality according to environmental importance.**
4. **Allocate wireless bandwidth and transmission power among multiple monitoring devices.**
5. **Minimize total communication and processing energy.**
6. **Maintain acceptable environmental reconstruction quality and latency.**

EcoHolo-6G addresses these challenges through an integrated semantic communication and multi-agent reinforcement learning architecture.

## Why each clause is a real problem (evidence from the Week 1 review)

1. **Identify environmentally significant information.** Deforestation detection works in 2D (Torres et al. 2021, ResU-Net F1 70.7%/70.2%; John & Zhang 2022, Attention U-Net F1 up to 0.9769), but no reviewed paper performs change detection on 3D point clouds, and 3D datasets are single-period (DALES, SensatUrban) or driving-oriented (SemanticKITTI). The identification step itself is unsolved in 3D — research gap (d).
2. **Reduce redundant data transmission through semantic compression.** Raw 3D video is untransmittable at scale (Huang et al. 2022: 1 s of raw point-cloud video from one depth camera at 30 fps is 2.06 Gb; >Gbps needed). Standard codecs compress well but blindly (Schwarz et al. 2019: V-PCC ~90–95% bitrate savings with no notion of importance). Semantic point-cloud transmission exists (Liu et al. 2023, PCSC: +10 dB PSNR D1/D2; Bian et al. 2023, SEPT/OTA-NeRF) but its "importance" is a property of the learned vector, not of the environment — research gap (a).
3. **Dynamically adapt transmission quality according to environmental importance.** Adaptive DeepJSCC exists in general terms (Xu et al. 2023), but no reviewed paper adapts fidelity by environmental importance, and no paper defines a three-level (high/medium/low) importance-driven fidelity policy for 3D environmental data — research gap (a).
4. **Allocate wireless bandwidth and transmission power among multiple monitoring devices.** Multi-agent power control works for sum-rate with homogeneous agents (Nasir & Guo 2019: near-optimal with delayed CSI), and MARL resource allocation for HTC exists in the optical/RAN core (Wang et al. 2026, HoMa/MADDPG). No reviewed paper allocates bandwidth and power across multiple devices for environmental 3D data with heterogeneous agent roles — research gap (c).
5. **Minimize total communication and processing energy.** Green 6G work optimises the radio/base station (Laselva et al. 2024; Cui et al. 2023) or surveys the problem (Alsamhi et al. 2019; Zhang et al. 2024), but no reviewed paper jointly optimises energy against environmental reconstruction quality, and none accounts for energy across the full pipeline (sensing through reconstruction) — research gaps (b) and (e).
6. **Maintain acceptable environmental reconstruction quality and latency.** Semantic systems degrade gracefully rather than exhibiting a cliff effect (Bourtsoulatze et al. 2019), and HTC demands ultra-low latency and synchronised streams (Clemm et al. 2020), but no reviewed paper evaluates reconstruction quality *and* latency *and* energy together for an environmental task — research gaps (b) and (c).

## Research motivation (project report, Section 4)

The proposed research is motivated by three interconnected challenges.

### 4.1 High-volume environmental data transmission
UAV LiDAR systems and 3D mapping technologies generate large point-cloud datasets. Continuous transmission of such information can place significant demands on wireless infrastructure.

### 4.2 Energy consumption in wireless communication
Environmental monitoring systems may operate in remote locations where energy availability is limited. Reducing communication and processing energy can improve operational efficiency and monitoring sustainability.

### 4.3 Lack of environmental importance-aware communication
Conventional transmission methods do not necessarily distinguish between critical environmental changes and redundant background information.

The proposed system addresses these challenges by introducing environmental importance-aware semantic communication controlled through cooperative AI agents.

## Scope of the problem

- **Application:** forest conservation and environmental monitoring — deforestation, vegetation degradation, forest-cover and terrain change, hotspots (project report, Sections 1, 6.2, 18).
- **System under study:** point-cloud semantic encoding (DeepJSCC), multi-agent reinforcement learning (MAPPO, CTDE), energy-aware resource allocation, 6G channels (AWGN and Rayleigh fading), for 3D environmental monitoring.
- **Phase 1 scope:** foundation only (literature review, research gap, dataset selection and preparation, environmental intelligence). No communication system is built in Phase 1; Stages 4–10 of the methodology are future work (see `preliminary_research_methodology.md`).
- **Audience note:** this problem is presented to Dr. Saeed Hamood Alsamhi (University of Galway, Insight Centre for Data Analytics) as the internship/onboarding project. It fits his research areas — B5G/6G, tethered-UAV coverage and beamforming, IoT, AI for sustainability — through the UAV-based (including tethered-UAV) LiDAR sensing layer, the green-6G energy framing, and the multi-agent AI core. His own work on green IoT (Alsamhi et al. 2019, Telecommunication Systems) and tethered-balloon green communication (Alsamhi et al. 2019, ICOICE) is part of the evidence base for clauses 5 and 4 respectively.
- **Standing rule:** no numerical performance improvement is assumed in advance; all improvements will be established through experiments (project report, Section 16).
