# EcoHolo-6G — Week 11 Summary (energy and latency optimisation)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 11 — energy-aware resource allocation, total energy E_total, latency L_total, reward/latency trade-off
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §8, §9 Stage 7, §13. Followed; not changed.

## Completed tasks

1. **Reward-weight sweep** (`scripts/train_rl.py --beta/--lambda-r`): MAPPO retrained 150 episodes at (β, λ) = (0, 0.5), (2.0, 0.5), (0.5, 0), (0.5, 2.0), plus the default (0.5, 0.5) 300-episode policy from Week 10. All five evaluated under the **default** reward on the paired eval (seed 123, 50 episodes), so the comparison is on physical outcomes, not on each run's own reward scale.
2. **Energy-budget (power) sweep:** fixed low-fidelity / equal-split policies at P_tx = 0.1 / 0.25 / 0.5 W — what transmit power buys and what it costs.
3. **Joules/frame and energy/bit** computed for every policy (`scripts/evaluate_rl_sweep.py`): energy/bit = frame energy / equivalent bits per frame (10 blocks/device × 3 devices × latent_dim × 256 points × 4 bits/symbol).

## Actual outputs

### Reward-weight sweep — MAPPO, evaluated under the default reward (paired, AWGN, 50 episodes)

| Training (β, λ) | Reward/ep (default) | Mean D1 | Energy/frame | Energy/bit | Mean latency | Deadline viol. |
|---|---|---|---|---|---|---|
| (0.5, 0.5) default, 300 ep | 7.97 | 31.19 dB | 3.718 J | 7.56 µJ/bit | 66.0 ms | 0.164 |
| (0, 0.5), 150 ep | 8.18 | 31.19 dB | 3.744 J | 7.62 µJ/bit | 74.9 ms | 0.108 |
| (2.0, 0.5), 150 ep | 8.34 | 31.19 dB | 3.730 J | 7.59 µJ/bit | 73.5 ms | 0.108 |
| (0.5, 0), 150 ep | 8.25 | 31.19 dB | 3.730 J | 7.59 µJ/bit | 73.8 ms | 0.110 |
| (0.5, 2.0), 150 ep | 0.07 | 31.61 dB | 3.979 J | 8.10 µJ/bit | 120.7 ms | 0.387 |

**Reading.** The sweep does **not** produce a meaningful energy/latency Pareto frontier: four of the five policies converge to the same corner (always low fidelity, max power, D1 31.19 dB, ~3.73 J/frame), differing only in the gNB split (hence latency 66–75 ms and violation rate 0.108–0.164). β in [0, 2] moves energy/frame by < 0.03 J (0.8%) because transmission energy is ~1–3% of the frame total — the energy weight has almost nothing to act on (see §Energy breakdown). The one exception is (β, λ) = (0.5, 2.0): under the harsh latency penalty the policy fails to learn (its own training reward was −30.3) and evaluates worst on every physical metric except D1 (31.61 dB — it uses higher fidelity more often, at 120.7 ms latency and 0.387 violations). λ = 2.0 is outside the usable range for this environment; the default λ = 0.5 is retained. The reward/latency trade-off R_t = αQ − βE − λL − μD + ηF is therefore **not** tunable into a frontier by β/λ alone in this setup — the frontier is set by the power and fidelity choices, measured below.

### Energy-budget sweep — fixed low fidelity, equal split (paired, AWGN, 50 episodes)

| P_tx | Reward/ep | Mean D1 | Energy/frame | Energy/bit | Mean latency | Deadline viol. |
|---|---|---|---|---|---|---|
| 0.1 W | −0.67 | 27.92 dB | 3.703 J | 7.53 µJ/bit | 120.1 ms | 0.347 |
| 0.25 W | 5.77 | 29.56 dB | 3.709 J | 7.55 µJ/bit | 79.7 ms | 0.164 |
| 0.5 W | 7.97 | 31.19 dB | 3.718 J | 7.56 µJ/bit | 66.0 ms | 0.164 |

**Reading.** Transmit power buys a lot and costs almost nothing in this model: 0.1 → 0.5 W gains **+3.27 dB D1** and **−54 ms latency** for **+0.015 J/frame (+0.4%)**. That is why every learned policy chooses max power. The energy budget only bites if the fixed/processing terms shrink or the budget is set below ~3.7 J/frame — i.e. the optimisation problem as modelled is power-insensitive, and the paper must say so (report §19.8 anticipated exactly this).

### Energy breakdown (model-based, per frame, 3 devices, 10 blocks/device)

Fixed sensing/preprocessing/reconstruction: 0.7 J/device × 3 = **2.10 J (57%)**. Encode/decode CPU (measured low-fidelity timing 3.51 ms/block × 10 blocks × 15 W assumed): 0.53 J/device × 3 = **1.58 J (43%)**. Transmission (0.5 W × t_tx): ~0.03 J total (~1%). Total ≈ 3.71 J/frame, matching the measured 3.718 J/frame. The two dominant terms are sensing and processing, not transmission. Energy/bit: MAPPO (low fidelity) **7.56 µJ/bit** vs Round Robin (medium) **4.04 µJ/bit** — RR transmits twice the bits per Joule, but at 124.5 ms mean latency and 0.347 violations vs MAPPO's 66.0 ms / 0.164. Energy/bit alone would rank RR first; the full reward (quality + latency + violations) ranks MAPPO first. Both framings are reported; neither is hidden.

**Status of all energy numbers:** model-based (report §8.1 components with the constants in `configs/energy_config.yaml` labelled as model assumptions; only encode/decode *time* is measured). No radio hardware was used; no deployment energy claim is made.

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Sweep training: 4 × 150 episodes ≈ 47–52 s each (~0.32 s/ep). Sweep evaluation ~45 s (8 policies × 50 episodes).

## Files created / changed

- `scripts/train_rl.py` — `--beta/--lambda-r/--mu` reward overrides (checkpoint/log names carry the override)
- `scripts/evaluate_rl_sweep.py`, `experiments/results/rl_energy_latency_sweep_awgn.json`
- `experiments/checkpoints/rl_mappo_awgn_beta_energy*_lambda_latency*.pt` (4), `experiments/logs/train_rl_mappo_awgn_beta_energy*_lambda_latency*.json` (4)

## Unresolved problems / next steps (Week 12)

1. The β/λ sweep does not yield a Pareto frontier in this environment — the paper's Week 11 section must report the null result, not a frontier.
2. Rayleigh-channel MAPPO training + the full 7-baseline comparison (Week 12), including the conventional-compression proxies.
3. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
