# EcoHolo-6G — Week 14 Summary (contribution validation)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 14 — validation of the 4 expected contributions (report §15) against the evidence from Weeks 1–13
**Date completed:** 10 December 2026
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §15. Followed; not changed. The report itself states these are *proposed* directions that "must be validated against existing literature before being claimed as novel" — that caveat still applies; this week validates them against the *project's own evidence*, not against a fresh literature novelty check.

## Validation verdicts

### Contribution 1 — Environmental Importance-Aware Semantic Communication
**PARTIALLY SUPPORTED — at the link level only, not at the system level.**

- Supported: the importance-aware DeepJSCC encoder delivers measured quality gains where importance is high. Stratified evaluation at 10 dB AWGN: high-importance blocks D1 32.37 dB vs 30.65 dB for the non-semantic baseline on the same blocks (+1.72 dB); Rayleigh +1.03 dB. The advantage grows with SNR (+0.86 dB at −5 dB → +1.95 dB at 20 dB AWGN). The semantic-low codec ties the non-semantic medium codec at half the symbols (4,096 vs 8,192) on pooled stratified blocks (Week 7). The classifier that drives the importance map is measured: test accuracy 0.8785, vegetation F1 0.8025 (Week 4); synthetic change detection recall 0.7323 at the calibrated thresholds (Week 4).
- NOT supported at the system level: ablation A1 shows a MAPPO trained *without* importance estimation scores 8.24 on the semantic environment vs 7.97 for the semantic-trained MAPPO — the importance information does not improve the system reward. The reason is measured, not assumed: high-importance blocks are 0.4% of the deployment distribution, and no learned policy adapts fidelity by SNR or importance (Weeks 9–10). The framework *prioritises* significant regions in the codec; it does not yet translate that into system-level gain.
- Paper wording: claim the link-level gain with numbers; state explicitly that system-level gain from importance awareness was not demonstrated.

### Contribution 2 — Cooperative Multi-Agent Resource Allocation (MAPPO/CTDE)
**PARTIALLY SUPPORTED — conditional on channel fading.**

- Supported on Rayleigh: MAPPO 8.08 reward/episode vs IPPO 7.04 and Single-Agent PPO 7.77; lowest violation rate of any learned policy (0.070) and lowest latency (70.5 ms) on Rayleigh (Week 12).
- NOT supported on AWGN: IPPO and Single-Agent PPO both score 8.34 vs MAPPO 7.97 (Week 10); IPPO/SINGLE converge to an identical deterministic policy, so the CTDE critic adds nothing there. Ablation A4 confirms: removing cooperation costs nothing on AWGN and buys ~1 reward point on Rayleigh.
- Paper wording: claim "MAPPO outperforms independent and single-agent baselines under Rayleigh fading; on AWGN it matches them" — not "MAPPO is best".

### Contribution 3 — Energy-Constrained Communication Optimization
**NOT SUPPORTED as an energy-optimisation claim; the energy accounting is delivered, the optimisation is not.**

- Delivered: a full cross-layer energy model (sensing, preprocessing, encoding, transmission, reconstruction) with measured encode/decode times and a per-frame breakdown — fixed terms 57%, encode/decode CPU 43%, transmission ~1% (Week 11). Joules/frame and energy/bit are measured for every policy.
- NOT supported: the energy term in the reward does not steer behaviour. Ablation A5 (β=0) changes energy/frame by +0.026 J (0.7%); the β/λ sweep (Week 11) produces no Pareto frontier because transmission energy is ~1–3% of the frame total. No policy in the project achieves a lower energy/frame than the fixed ALWAYS_LOW baseline (3.709 J) except by using fewer devices. The system is latency-constrained, not energy-constrained, in the modelled regime — an honest finding, but it means the "energy-constrained optimisation" contribution cannot be claimed as demonstrated. The energy *budget* only bites below ~3.7 J/frame, which no measured policy reaches.
- Paper wording: present the energy model and measurements as a contribution to *accounting*; state that energy-aware optimisation did not produce measurable savings in this regime and why (transmission share ~1%).

### Contribution 4 — Environmental Digital Twin Integration
**PARTIALLY SUPPORTED — reconstruction and change analysis exist; the integrated twin does not.**

- Supported: 3D reconstruction is measured end-to-end (DeepJSCC Chamfer/D1/D2 per fidelity and SNR, Weeks 7–8); change detection on reconstructed-classified point clouds is measured with exact synthetic ground truth (recall 0.7323, Week 4); importance maps are produced per tile and drive the fidelity selection (Weeks 4, 6).
- NOT supported as a twin: there is no live digital-twin system — no real-time update loop, no visualisation dashboard, no integration of reconstruction quality and environmental change into a single twin interface. The components exist as separate offline experiments (classification, change detection, communication) with separate result tables, by design of the honesty rules. A twin would require the reconstructed cloud to feed the change detector in a closed loop; that loop was never run.
- Paper wording: claim the reconstruction + change-analysis pipeline; describe the twin as the integration direction, not as a delivered system.

## Summary table

| # | Contribution | Verdict | Strongest supporting number | Strongest limiting number |
|---|---|---|---|---|
| 1 | Importance-aware semantic communication | Partial (link-level) | +1.72 dB D1 on high-importance blocks, 10 dB AWGN | A1: nonsemantic-trained MAPPO 8.24 vs semantic 7.97 |
| 2 | Cooperative MAPPO resource allocation | Partial (fading only) | Rayleigh: MAPPO 8.08 vs IPPO 7.04, viol 0.070 | AWGN: IPPO/SINGLE 8.34 vs MAPPO 7.97 |
| 3 | Energy-constrained optimisation | Not supported (accounting only) | Full energy model; 3.718 J/frame measured | β=0 changes E/frame by 0.7%; no policy beats 3.709 J fixed baseline |
| 4 | Environmental digital twin integration | Partial (pipeline, not twin) | End-to-end reconstruction + change detection measured | No closed-loop twin; components run offline, separately |

## What this means for the paper

The draft paper (Weeks 15–16) will lead with what is measured and supported — a working importance-aware DeepJSCC codec with per-level gains, a MAPPO scheduler that beats fixed baselines by ~9 reward points and wins under fading, and a complete energy/latency accounting — and will carry an explicit limitations section covering: no SNR-adaptive fidelity switching learned; importance awareness unproven at system level; energy term inert in this regime; G-PCC/V-PCC unmeasured; D2 uses PCA normals, not MPEG reference software; Rayleigh has no CSI/equalisation; change-detection precision is a synthetic-construction artefact (FP = 0 by construction); no ns-3/5G-LENA validation; no closed-loop digital twin. No contribution will be claimed beyond the evidence in the table above.

## Files

No new experiments were run this week (validation is a synthesis of Weeks 1–13 evidence). This summary is the deliverable. Evidence files cited: `research/week{4,7,8,10,11,12,13}_summary.md`, `experiments/results/{rl_eval_awgn,rl_eval_rayleigh,ablations}.json`, `experiments/results/deepjscc_snr_sweep.csv`.

## Unresolved problems / next steps (Weeks 15–16)

1. Full results analysis, publication-quality figures/tables, complete IEEE draft paper (LaTeX + PDF) — every number traced to a measured run.
2. Final test-suite run and final report to the parent.
3. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
