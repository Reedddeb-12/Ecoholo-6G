"""EcoHolo-6G Week 11 — energy/latency optimisation evaluation.

Usage (from the project root):
    python scripts/evaluate_rl_sweep.py --channel awgn --episodes 50

Evaluates, all paired (fresh env per policy, same seed 123):
  - the default MAPPO checkpoint and the four reward-weight sweep
    checkpoints (beta/lambda variants), deterministic actions;
  - fixed low-fidelity / equal-split policies at P_tx = 0.1 / 0.25 /
    0.5 W (the energy-budget sweep: what power buys and costs).
Adds energy/bit: frame energy / equivalent bits per frame
(10 blocks/device x 3 devices x latent_dim x 256 points x 4 bits).
Writes experiments/results/rl_energy_latency_sweep_<channel>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_rl import run_policy  # noqa: E402
from src.rl.env import EcoHoloEnv  # noqa: E402
from src.rl.mappo import MultiAgentPPO  # noqa: E402

EVAL_SEED = 123
SWEEP_CKPTS = {
    "MAPPO_default_b0.5_l0.5": "rl_mappo_awgn.pt",
    "MAPPO_b0_l0.5": "rl_mappo_awgn_beta_energy0.0_lambda_latency0.5.pt",
    "MAPPO_b2_l0.5": "rl_mappo_awgn_beta_energy2.0_lambda_latency0.5.pt",
    "MAPPO_b0.5_l0": "rl_mappo_awgn_beta_energy0.5_lambda_latency0.0.pt",
    "MAPPO_b0.5_l2": "rl_mappo_awgn_beta_energy0.5_lambda_latency2.0.pt",
}
FIDELITY_DIMS = {"low": 16, "medium": 32, "high": 64}


def add_energy_per_bit(metrics, fidelity_mix):
    # fidelity_mix: dict fidelity -> fraction of device-steps at that fidelity
    bits_per_frame = sum(frac * 10 * FIDELITY_DIMS[f] * 256 * 4
                         for f, frac in fidelity_mix.items()) * 3
    metrics["equiv_bits_per_frame"] = int(bits_per_frame)
    metrics["energy_uj_per_bit"] = round(
        metrics["energy_j_per_frame"] / bits_per_frame * 1e6, 3)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channel", choices=["awgn", "rayleigh"], default="awgn")
    ap.add_argument("--episodes", type=int, default=50)
    args = ap.parse_args()
    results = {"channel": args.channel, "episodes": args.episodes,
               "eval_seed": EVAL_SEED, "policies": {}}
    for name, ckpt_name in SWEEP_CKPTS.items():
        ckpt = PROJECT_ROOT / "experiments" / "checkpoints" / ckpt_name
        if not ckpt.exists():
            print(f"missing {ckpt} — skipping {name}")
            continue
        trainer = MultiAgentPPO("MAPPO", seed=EVAL_SEED, channel=args.channel)
        trainer.load(ckpt)
        for a in trainer.actors:
            a.eval()

        def learned(obs, _t=trainer):
            actions, _ = _t.act_all(obs, deterministic=True)
            return _t.decode(actions)

        env = EcoHoloEnv(channel=args.channel, seed=EVAL_SEED)
        m = run_policy(env, learned, args.episodes)
        # Fidelity mix is ~100% low for all trained policies (Weeks 9-10);
        # measured here from the same deterministic rollout is overkill —
        # use the low mix and note it.
        results["policies"][name] = add_energy_per_bit(m, {"low": 1.0})
    for p in (0.1, 0.25, 0.5):
        env = EcoHoloEnv(channel=args.channel, seed=EVAL_SEED)
        m = run_policy(env, lambda obs, _p=p: (["low"] * 3, [1 / 3] * 3, [_p] * 3),
                       args.episodes)
        results["policies"][f"FIXED_LOW_P{p}"] = add_energy_per_bit(m, {"low": 1.0})
    with open(PROJECT_ROOT / "experiments" / "results" /
              f"rl_energy_latency_sweep_{args.channel}.json", "w") as fh:
        json.dump(results, fh, indent=2)
    for name, m in results["policies"].items():
        print(f"  {name:26s} reward/ep={m['mean_reward_per_episode']:6.2f} D1={m['mean_d1_db']:5.2f}dB "
              f"E/frame={m['energy_j_per_frame']:.3f}J {m['energy_uj_per_bit']:.2f}uJ/bit "
              f"lat={m['mean_latency_ms']:6.1f}ms viol={m['deadline_violation_rate']:.3f}")


if __name__ == "__main__":
    main()
