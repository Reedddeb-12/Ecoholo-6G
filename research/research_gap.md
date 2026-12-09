# EcoHolo-6G — Research Gap Identification (Phase 1, Week 1)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Date:** 10 December 2026
**Basis:** 28 verified papers reviewed in `literature_review.md` (6 semantic communication, 6 holographic-type/point-cloud communication, 5 green 6G, 4 multi-agent RL, 7 environmental AI). Every gap below names the specific papers that leave it open.

## Standing rules (from the project report)

- **No combination automatically creates novelty.** Each gap is stated as a specific missing result, with the papers that leave it open and the evidence that would show the gap is real. The project's four proposed contributions (report Section 15) **must be validated against this literature before being claimed as novel**.
- **No numerical performance improvement is assumed in advance** (report Section 16). No gap below promises a number; each states what would count as evidence.
- **Scope note:** the gaps are about the *integration* of existing technologies through the environment itself. DeepJSCC, MAPPO, PointNet++ and the datasets all exist; what has not been demonstrated is their combination under an environmental-importance objective with energy and latency constraints.

---

## Gap 1 — Environmental importance-aware semantic communication

**The gap.** No reviewed paper defines semantic importance from *environmental significance* and uses it to drive transmission fidelity. The closest work, Liu et al. (A6, PCSC), discards "semantically unimportant" information — but importance there is a property of the learned semantic vector for generic object point clouds, and the task is reconstruction fidelity, not environmental monitoring. DeepJSCC work (A2 Bourtsoulatze et al.; A5 Xu et al.; A4 Shao & Gündüz) is task-agnostic or text/image-based and treats all content as equally worth transmitting. The point-cloud DeepJSCC work (B5 Bian et al., SEPT/OTA-NeRF) has no importance selection at all. Meanwhile the environmental literature (E4 Torres et al.; E5 John & Zhang) proves that *some regions matter far more than others* — a recently deforested patch versus unchanged background — but assumes the full image is already at the analyst and never touches transmission.

**Papers that leave it open:** A2, A4, A5, A6, B5 (semantic/point-cloud transmission without environmental importance); E4, E5 (environmental importance without transmission).

**What would count as evidence the gap is real.** A system in which an importance map derived from environmental change detection (deforestation hotspots, vegetation degradation, terrain change) drives a three-level DeepJSCC fidelity policy (high/medium/low, report Section 6.3), and which, at equal *environmental* reconstruction quality — change-region IoU and Chamfer distance on changed regions, not generic PSNR — uses measurably less bandwidth than (i) non-semantic DeepJSCC and (ii) G-PCC/V-PCC + LDPC baselines. If the importance-driven system does not beat those baselines on environmental metrics, the gap is not a real advantage and the claim fails.

**Project link:** report Sections 6.2–6.3 (importance map → three-fidelity semantic encoder); objectives 1–3.

---

## Gap 2 — Joint optimisation of environmental reconstruction quality and communication energy

**The gap.** No reviewed paper jointly optimises *environmental reconstruction quality* against *communication energy*. The energy literature optimises the radio or the base station with no quality-of-task objective: Laselva et al. (C4) adapt antennas/power/sleep against rate and latency; Cui et al. (C5) allocate hybrid communication/computing resources against base-station energy; Zhang et al. (C3) survey the trade-offs without a system. The semantic literature optimises rate/distortion with no energy term (A2, A3, A5, A6; A4 touches transmitter PAPR only). No paper reports energy across the full pipeline — sensing, preprocessing, encoding, transmission, decoding, reconstruction (report Section 8.1) — and none reports it against an environmental quality metric.

**Papers that leave it open:** C3, C4, C5 (energy without environmental quality); A2, A5, A6, B5 (quality without energy); C1 (green IoT survey, no quantitative model).

**What would count as evidence the gap is real.** A measured Pareto frontier of weighted environmental reconstruction quality (report objective J, Section 8) versus total pipeline energy E_total under the constraints ΣB_i ≤ B_max, ΣP_i ≤ P_max, ΣE_i ≤ E_max, L_i ≤ L_max — showing the trade-off curve, the operating points the system can actually reach, and where the energy saving comes from (fewer transmitted bits versus lower transmit power versus lower fidelity). A single "we saved X%" number without the frontier, or energy reported for the radio alone, would not close this gap.

**Project link:** report Sections 8–8.3 (objective, energy model, reward R_t); objectives 5–6; evaluation metrics "Joules/frame, energy/bit, CO2-equivalent" (Section 13).

---

## Gap 3 — Multi-agent resource allocation for environmental 3D data transmission

**The gap.** No reviewed paper applies multi-agent reinforcement learning to *environmental 3D data transmission* with heterogeneous agent roles under energy and latency constraints. The wireless MARL precedent (D1 Nasir & Guo) allocates transmit power between homogeneous transmitters for a sum-rate objective, with no bandwidth, compression-level or task dimension. MAPPO's empirical foundation (D2 Yu et al.) is cooperative games, not wireless systems. CTDE (D3 Rashid et al., QMIX) is demonstrated on StarCraft II. The only paper combining HTC with MARL (B6 Wang et al., HoMa/MADDPG) allocates optical/RAN-core resources for entertainment holograms, with energy absent as an objective and no semantic communication. The project report's three-role design — Environmental Importance Agent, per-device Semantic Transmission Agent, Green Wireless Resource Allocation Agent at the gNB, coordinated by CTDE/MAPPO — has no counterpart in the reviewed literature.

**Papers that leave it open:** D1 (homogeneous power control, sum-rate only), D2 (games, no wireless constraints), D3 (games, value-based, discrete actions), B6 (RAN-core HTC, no energy objective, no semantics), A6 (multi-user point-cloud transmission without RL coordination).

**What would count as evidence the gap is real.** A three-agent CTDE/MAPPO system (report Section 6.4) evaluated on the multi-user setup of report Section 11 (1 gNB, 3 devices) that beats, under identical channel conditions, resource budgets and reconstruction targets, the Section 12 baselines — Round Robin, single-agent PPO, independent PPO — on the joint criteria of environmental reconstruction quality, total energy, latency (average and P95, deadline violation rate) and Jain's fairness index. If MAPPO does not beat single-agent PPO or independent PPO on those criteria, the multi-agent coordination claim fails; the ablations (report Section 14: without the importance agent, without cooperative MAPPO, without energy/latency constraints) are the test.

**Project link:** report Sections 6.4, 8.3 (Lagrangian MAPPO), 11, 12, 14; objective 4.

---

## Gap 4 — Temporal 3D environmental change detection under communication constraints

**The gap.** Change detection and 3D understanding have never been combined under a transmission constraint. Deforestation detection is 2D and assumes complete imagery (E4 Torres et al., Landsat-8/Sentinel-2; E5 John & Zhang, Sentinel-2 Attention U-Net). The 3D datasets are single-period (E1 DALES; E2 SensatUrban) or driving-oriented with no environmental change labels (E3 SemanticKITTI — the only reviewed dataset with true temporal sequences, but of urban roads). No reviewed paper performs change detection on 3D point clouds at all, and none performs it on point clouds that have passed through a lossy, semantically selective transmission step — which is precisely what the project's importance map must be built from.

**Papers that leave it open:** E4, E5 (2D change detection, full data assumed); E1, E2 (single-period 3D); E3 (temporal 3D, wrong domain); A6, B5 (lossy point-cloud transmission, no change detection downstream).

**What would count as evidence the gap is real.** Change-detection performance (Precision/Recall/F1/IoU on change regions) measured on *reconstructed* point clouds across the three fidelity levels, compared with the same detection on the original clouds — showing how much detection degrades as fidelity drops, and whether high fidelity on changed regions preserves detection while low fidelity elsewhere saves bandwidth. A necessary precursor is also a dataset answer: temporally paired, spatially registered 3D environmental scans do not exist in the reviewed datasets, so Phase 1 must resolve whether to synthesise change (e.g. from DALES/SensatUrban tiles), pair SemanticKITTI-style sequences, or use TreeSatAI/Sentinel imagery as the temporal source (see `preliminary_research_methodology.md`, Stage 2–3).

**Project link:** report Section 6.2 (spatially aligned temporal comparison, importance map); objectives 1–2; limitation 2 in Section 19 (accurate spatial registration of point clouds acquired at different times).

---

## Gap 5 — End-to-end energy accounting and sustainability metrics for semantic 3D communication

**The gap.** No reviewed paper reports end-to-end energy or carbon accounting for semantic 3D communication. Energy is reported for the radio link or the base station (C4, C5), or surveyed qualitatively (C1, C3). The semantic and point-cloud papers report rate, PSNR and latency, but not Joules (A2, A5, A6, B5). There is no published Joules-per-frame, energy-per-bit, or CO2-equivalent figure for a semantic point-cloud transmission pipeline anywhere in the reviewed literature, and no paper tests whether bitrate improvements translate into measurable system-level energy savings — which the project report itself lists as limitation 8 (Section 19).

**Papers that leave it open:** C1, C3, C4, C5 (link/RAN-level energy only); A2, A5, A6, B5 (no energy reporting); all of domain E (no communication energy at all).

**What would count as evidence the gap is real.** A reproducible energy model and measurement protocol covering all six terms of E_total (sensing, preprocessing, encoding, transmission, decoding, reconstruction), reported alongside quality metrics for every baseline comparison, plus estimated operational CO2-equivalent (report Section 13). The gap is closed only if the accounting shows *where* the energy goes and whether a bitrate reduction produces a system-level energy reduction; a radio-only energy number would not close it.

**Project link:** report Sections 8.1, 13, 19 (limitation 8), 20 (real-world energy measurement and carbon-impact evaluation as future scope); objectives 6 and 9.

---

## What the gaps do not claim

- They do **not** claim DeepJSCC, MAPPO, PointNet++ or any dataset is novel — all exist and are cited.
- They do **not** claim that combining existing technologies automatically creates novelty. Each gap names the missing *result* (an importance-driven fidelity policy beating baselines on environmental metrics; a quality–energy Pareto frontier; a three-agent MAPPO system beating RL/scheduling baselines; change detection on reconstructed clouds; full-pipeline energy accounting) and the experiment that would test it.
- They do **not** promise numerical improvements. Per the project report (Sections 15–16), the four proposed contributions are research directions to be validated, and all improvements will be established through experiments.
- **Candidate gap rejected during this review:** "semantic communication for environmental monitoring" as a blanket claim was rejected — Liu et al. (A6) already do semantic communication on point clouds, so the gap must be stated precisely as *environmental importance* driving the semantic system (Gap 1), not semantic communication in general.
