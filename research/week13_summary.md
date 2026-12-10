# EcoHolo-6G — Week 13 Summary (ablation studies)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 13 — all 10 ablation studies (report §14)
**Date completed:** 10 December 2026
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §14. Followed; not changed.

All evaluations are paired (fresh env per policy, same seed 123, 50 episodes × 20 steps, AWGN unless noted) and scored under the **default reward** for comparability. The full MAPPO reference is reward **7.97**, D1 31.19 dB, 3.718 J/frame, 66.0 ms, violations 0.164, Jain 0.9952 (Week 10, AWGN).

## Ablation results

| # | Ablation (report §14) | What was run | Reward/ep | D1 | E/frame | Latency | Viol. |
|---|---|---|---|---|---|---|---|
| 1 | w/o environmental importance estimation | MAPPO trained on the **nonsemantic** quality lookup, evaluated on the semantic env (policy transfer) | 8.24 | 31.19 dB | 3.730 J | 73.9 ms | 0.111 |
| 2 | w/o adaptive semantic compression | Fixed medium fidelity, equal split, 0.25 W | −0.99 | 29.79 dB | 3.973 J | 124.5 ms | 0.347 |
| 3 | w/o environmental importance agent | Trained MAPPO's gNB actor only; fidelity fixed medium | 1.02 | 31.37 dB | 3.991 J | 97.1 ms | 0.347 |
| 4 | w/o cooperative MAPPO | IPPO (Week 10) | 8.34 | 31.19 dB | 3.730 J | 73.5 ms | 0.108 |
| 5 | w/o energy constraints | MAPPO trained β=0 (Week 11, 150 ep) | 8.18 | 31.19 dB | 3.744 J | 74.9 ms | 0.108 |
| 6 | w/o latency constraints | MAPPO trained λ=0, μ=0 (150 ep) | 1.27 | 30.58 dB | 3.904 J | 105.7 ms | 0.319 |
| 7 | different numbers of users | MAPPO N=2 (150 ep) / N=5 (150 ep) | 13.27 / −8.81 | 31.13 / 31.79 dB | 2.471 / 6.848 J | 58.1 / 150.3 ms | 0.000 / 0.579 |
| 8 | different SNR conditions | MAPPO on low-SNR {−5,0,5} / high-SNR {15,20} envs (transfer); Rayleigh full comparison in Week 12 | 1.72 / 14.07 | 28.82 / 34.01 dB | 3.739 / 3.698 J | 80.0 / 52.4 ms | 0.347 / 0.000 |
| 9 | different importance distributions | MAPPO under hotspot (0.2/0.3/0.5) / uniform (1/3 each) | 7.97 / 7.97 | 31.19 / 31.19 dB | 3.718 / 3.718 J | 66.0 / 66.0 ms | 0.164 / 0.164 |
| 10 | different energy budgets | Fixed-policy power sweep (Week 11): P 0.1 / 0.25 / 0.5 W | −0.67 / 5.77 / 7.97 | 27.92 / 29.56 / 31.19 dB | 3.703 / 3.709 / 3.718 J | 120.1 / 79.7 / 66.0 ms | 0.347 / 0.164 / 0.164 |

## Readings (honest)

- **A1 — importance estimation adds nothing measurable in this environment.** The nonsemantic-trained MAPPO scores 8.24 on the semantic env, *above* the semantic-trained MAPPO (7.97); the two differ only in the gNB split they converged to. The semantic codec's measured quality advantage exists only on high-importance blocks (+1.72 dB D1, Week 7), which are 0.4% of blocks — and no learned policy ever adapts fidelity anyway (100% low at every SNR). The importance-aware *codec* is validated at the link level (Weeks 7–8); the importance-aware *system* is not. The paper must separate those two claims.
- **A2/A3 — adaptive compression and the importance agent matter a lot, jointly.** Removing either costs ~7–9 reward points, almost all of it latency/violation (medium fidelity doubles symbols/block). But A2 and A3 cannot be separated cleanly here: A3's fixed-medium fidelity is what drives its loss, not the absence of the agent per se.
- **A4 — cooperation (CTDE) is not needed on AWGN** (IPPO 8.34 > MAPPO 7.97) but helps on Rayleigh (MAPPO 8.08 > IPPO 7.04, Week 12). The contribution claim for MAPPO is therefore conditional on fading, not general.
- **A5 — the energy term is inert** (β=0 changes E/frame by +0.026 J, 0.7%): transmission energy is ~1% of the frame budget, so β cannot steer behaviour. A6 shows the opposite: removing the latency terms collapses the policy (1.27, violations 0.319). The reward is effectively a latency-and-quality reward, not an energy reward.
- **A7 — the system scales down, not up.** N=2 is trivially easy (violations 0.000); N=5 saturates the 10 MHz budget (violations 0.579, reward −8.81) and no policy can fix that — a capacity result, not a learning failure.
- **A8 — SNR dominates everything.** Reward spans 1.72 (low SNR) to 14.07 (high SNR) for the same policy; D1 spans 28.82–34.01 dB.
- **A9 — no effect at all, and that is an environment limitation, not robustness.** The reward is mathematically insensitive to the importance distribution: policies never adapt fidelity, and the quality lookup is keyed by *chosen fidelity*, not by the block's actual importance level. A distribution change cannot move the numbers. A future env must key quality by block level × chosen fidelity to test this properly.
- **A10 — power buys quality and latency, not energy.** 0.1 → 0.5 W: D1 +3.27 dB, latency −54 ms, energy +0.015 J/frame (+0.4%).

## Implementation notes

- `src/rl/env.py` now takes `n_devices`, `snr_values`, `level_probs` overrides; `src/rl/mappo.py` builds bandwidth splits dynamically for N ≠ 3 (for N=3 the exact Week 9 splits are kept) and uses `self.n_dev` everywhere instead of the hardcoded 3.
- **Bug found and fixed during A7:** the first N=2 training silently wasted 20% of the bandwidth — the gNB's 3-way split was applied to 2 devices. The N=2 checkpoint was retrained after the fix; the pre-fix checkpoint was discarded. The same latent bug would have made N=5 crash (it did: `IndexError`) rather than silently corrupt — the crash was the honest failure.
- New script: `scripts/run_ablations.py` (A3, A7, A8, A9). A1/A2/A4/A5/A6/A10 reuse Week 10–12 runs or short inline evaluations, cited here rather than re-run.

## Measured runtimes (CPU-only VM)

Ablation trainings: 150 episodes each — nonsemantic MAPPO 45.3 s, λ=0/μ=0 MAPPO 46.0 s, N=2 MAPPO 37.0 s (retrained), N=5 MAPPO 67.6 s. Ablation evaluations: ~5–30 s each. Full test suite: **47 passed, 0 failed (138.0 s)** — up from 31 (semantic + RL tests added since Week 4).

## Files created / changed

- `experiments/results/ablations.json` (A3, A7, A8, A9)
- `experiments/checkpoints/rl_mappo_awgn_{nonsemantic,lambda_latency0.0_mu_deadline0.0,n2,n5}.pt` + logs
- `scripts/run_ablations.py`; `scripts/train_rl.py` (new `--quality-variant/--n-devices/--snr-values/--level-probs`); `src/rl/env.py`, `src/rl/mappo.py` (N-device support)

## Unresolved problems / next steps (Week 14)

1. A9's null result is an env-design artefact — flag in the paper's limitations, do not claim distribution robustness.
2. Week 14: validate the 4 expected contributions against this evidence (Week 1 novelty caveat still applies).
3. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
