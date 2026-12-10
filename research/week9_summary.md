# EcoHolo-6G — Week 9 Summary (Weeks 9–10 block, first half)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 9 — MAPPO with CTDE: environment, first training run, first evaluation
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §6.4, §9 Stage 6, §11 (1 gNB, 3 devices), §8. Followed; not changed.

## Completed tasks

1. **Environment built** (`src/rl/env.py`): 1 gNB, 3 devices, 20-step episodes. Per step, each device draws a block importance level from the measured Week 4 cell distribution (low 97.5%, medium 2.1%, high 0.4%) and an SNR from {−5, 0, 5, 10, 15, 20} dB. Quality comes from the **measured** Week 8 DeepJSCC lookup table (the env refuses to run without it — no assumed curve). Energy/latency follow the §8.1/§8.2 models with constants in `configs/energy_config.yaml` (labelled model assumptions) and measured encode/decode times. Reward is the report §8.3 form R = αQ − βE − λL − μD + ηF with normalised components.
2. **Three RL modes implemented** (`src/rl/mappo.py`, one codebase): MAPPO (decentralised actors + one centralised critic, CTDE), IPPO (independent actor + critic per agent), Single-Agent PPO (one central policy, global obs, four action heads, one critic). Device agents choose fidelity (3 actions); the gNB agent chooses bandwidth split × power level (4 × 3 = 12 actions).
3. **First training run:** all three modes, 300 episodes each, AWGN, seed 42.
4. **First evaluation** (`scripts/evaluate_rl.py`): 50 episodes, fresh eval seed 123, against Round Robin, ALWAYS_LOW and ALWAYS_HIGH.
5. **Tests:** 7 new RL tests (`tests/test_rl.py`) — fairness, obs shapes, step info, episode termination, gNB action space, MAPPO decode — all passing with the semantic tests (15 passed in 36.0 s).

## Actual outputs — first run (before the Week 10 model fix)

Training (300 episodes, AWGN): MAPPO mean reward first 50 → last 50: **1.93 → 4.93** (0.33 s/ep); IPPO −0.13 → 2.97 (0.42 s/ep); SINGLE 0.61 → 4.92 (0.34 s/ep). All three learned (reward rose), MAPPO and SINGLE tied, IPPO clearly behind.

Evaluation (50 episodes, seed 123, AWGN):

| Policy | Reward/ep | Mean D1 | Energy/ep | Energy/frame | Mean latency | Deadline viol. | Jain fairness |
|---|---|---|---|---|---|---|---|
| ALWAYS_LOW | 5.77 | 29.56 dB | 74.18 J | 3.709 J | 79.7 ms | 0.164 | 0.9916 |
| MAPPO | 5.28 | 29.56 dB | 74.84 J | 3.742 J | 81.7 ms | 0.181 | 0.9916 |
| SINGLE | 5.02 | 29.58 dB | 74.38 J | 3.719 J | 89.8 ms | 0.191 | 0.9917 |
| IPPO | 3.38 | 29.64 dB | 75.47 J | 3.774 J | 95.2 ms | 0.231 | 0.9918 |
| ROUND_ROBIN (medium) | −0.99 | 29.79 dB | 79.46 J | 3.973 J | 124.5 ms | 0.347 | 0.9921 |
| ALWAYS_HIGH | −17.47 | 30.81 dB | 87.04 J | 4.352 J | 210.9 ms | 1.000 | 0.9919 |

## Findings (honest — two model flaws found this week, both fixed in Week 10)

1. **MAPPO did not beat ALWAYS_LOW** (5.28 vs 5.77). Action analysis showed why: the trained MAPPO policy chooses **low fidelity 100% of the time at every SNR** (−5 to 20 dB) — it converged to the safe policy, not an SNR-adaptive one — and its gNB agent concentrates bandwidth on one device in 25% of steps (split (0.2, 0.2, 0.6)), starving the other two and raising their latency. Paired comparison (fresh env per policy, same seed): MAPPO − ALWAYS_LOW = **−0.49 ± 0.05** per episode; MAPPO wins 1/50 episodes. MAPPO did beat IPPO (+1.90) and Round Robin (+6.27) and essentially tied SINGLE (+0.26 ± 0.08).
2. **Unpaired evaluation bug (fixed):** the first `evaluate_rl.py` reused one env object across policies, so each policy saw different SNR sequences. Fixed to a fresh env per policy with the same seed (paired comparison); the table above is the paired re-run.
3. **Blocks-per-frame calibration:** with 1 block/frame the link is ms-scale and fidelity/bandwidth choices cannot move latency or energy at all; with 40 blocks/frame the measured encode/decode time alone (40 × ~4 ms = 160 ms) exceeds the 100 ms deadline for **every** policy, so the reward was action-independent (pilot: −26.8/episode for all policies). **10 blocks/frame** was adopted: the deadline is binding but achievable, so the trade-off is real. Scenario parameter, documented in the config — not a measurement.
4. **Transmit power had no benefit (fixed in Week 10):** in the Week 9 env, SNR was drawn exogenously and P_tx only cost energy — so the power action was (near-)irrelevant and MAPPO learned max power (0.5 W) for no benefit. Week 10 adds the feedback: effective SNR = drawn SNR + 10·log10(P_tx/0.25), used for quality and spectral efficiency; all three modes were retrained after the fix.
5. **Energy is dominated by fixed + processing terms:** per episode ~74–87 J, of which sensing/preprocessing/reconstruction are 42 J (3 devices × 20 steps × 0.7 J) and encode/decode CPU ~36 J; transmission energy is a small share. This is a model outcome (report §19.8 lists exactly this translation problem), not a measurement — see Week 11.
6. **Fairness does not differentiate:** Jain's index is 0.991–0.992 for every policy — SNR draws are symmetric across devices, so fairness is near 1 regardless of the scheduler. The ηF term is therefore nearly constant in this environment; reported, not hidden.

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

MAPPO training 98.0 s (300 ep, 0.33 s/ep); IPPO 126.1 s (0.42 s/ep); SINGLE 101.4 s (0.34 s/ep); evaluation ~32–40 s per 50-episode run (6 policies).

## Files created / changed

- `src/rl/{__init__,env,mappo}.py`, `scripts/{train_rl,evaluate_rl}.py`
- `configs/energy_config.yaml` (model constants, reward coefficients, blocks_per_frame)
- `experiments/checkpoints/rl_{mappo,ippo,single}_awgn.pt` (Week 9 versions — superseded by the Week 10 retrain)
- `experiments/logs/train_rl_{mappo,ippo,single}_awgn.json`
- `experiments/results/rl_eval_awgn.json` (paired re-run)
- `tests/test_rl.py` (7 tests)

## Unresolved problems / next steps (Week 10)

1. Retrain all three modes after the transmit-power feedback fix; re-evaluate (paired).
2. Investigate whether longer training (or a larger fidelity reward) produces SNR-adaptive fidelity switching rather than always-low.
3. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
