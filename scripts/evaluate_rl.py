"""EcoHolo-6G Weeks 9-12 — evaluate RL policies and fixed baselines.

Usage (from the project root):
    python scripts/evaluate_rl.py --channel awgn --episodes 50 --out rl_eval_awgn.json

Policies evaluated, all on the SAME environment (same channel, fresh
eval seed 123, 50 episodes x 20 steps):
  MAPPO / IPPO / SINGLE — trained checkpoints, deterministic actions.
  ROUND_ROBIN — fixed medium fidelity, equal bandwidth, 0.25 W.
  ALWAYS_LOW / ALWAYS_HIGH — fixed fidelity, equal bandwidth, 0.25 W
    (sanity bounds: what a non-adaptive policy scores).
  (The non-semantic Round Robin variant is added in Week 12, when the
  full 7-baseline comparison runs.)

Metrics per policy: mean episode reward, mean D1 quality (dB),
total energy per episode (J), energy per frame (J), mean latency (ms),
P95 latency (ms), deadline violation rate, Jain's fairness index.
Writes experiments/results/<out>.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.rl.env import EcoHoloEnv  # noqa: E402
from src.rl.mappo import GNB_ACTIONS, BW_SPLITS, MultiAgentPPO, P_LEVELS  # noqa: E402

EVAL_SEED = 123


def run_policy(env, policy_fn, n_episodes):
    rewards, quals, energies, lats, viols, fairs = [], [], [], [], [], []
    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        ep_r, ep_q, ep_e, ep_l, ep_v, ep_f = 0.0, [], 0.0, [], 0.0, []
        while not done:
            fids, shares, powers = policy_fn(obs)
            obs, r, done, info = env.step(fids, shares, powers)
            ep_r += r
            ep_q += info["qualities_db"]
            ep_e += info["energy_total_j"]
            ep_l += info["latencies_s"]
            ep_v += info["deadline_violations"]
            ep_f.append(info["fairness"])
        rewards.append(ep_r)
        quals.append(float(np.mean(ep_q)))
        energies.append(ep_e)
        lats.append(float(np.mean(ep_l)))
        viols.append(ep_v / 20.0)
        fairs.append(float(np.mean(ep_f)))
    return {"episodes": n_episodes,
            "mean_reward_per_episode": round(float(np.mean(rewards)), 3),
            "mean_d1_db": round(float(np.mean(quals)), 2),
            "energy_j_per_episode": round(float(np.mean(energies)), 2),
            "energy_j_per_frame": round(float(np.mean(energies)) / 20.0, 3),
            "mean_latency_ms": round(float(np.mean(lats)) * 1000, 1),
            "deadline_violation_rate": round(float(np.mean(viols)), 4),
            "jains_fairness": round(float(np.mean(fairs)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channel", choices=["awgn", "rayleigh"], default="awgn")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="rl_eval_awgn.json")
    ap.add_argument("--quality-variant", choices=["semantic", "nonsemantic"],
                    default="semantic",
                    help="nonsemantic: all policies use the non-semantic "
                    "DeepJSCC quality lookup (Week 12 baseline 3)")
    args = ap.parse_args()
    results = {"channel": args.channel, "quality_variant": args.quality_variant, "episodes": args.episodes,
               "eval_seed": EVAL_SEED, "policies": {}}

    def fixed(fid, share=(1 / 3, 1 / 3, 1 / 3), power=0.25):
        return lambda obs: ([fid] * 3, list(share), [power] * 3)

    # Fresh env per policy, same seed: every policy sees the SAME
    # SNR/importance sequences, so the comparison is paired. (An earlier
    # version reused one env across policies, which unpaired the draws.)
    results["policies"]["ROUND_ROBIN"] = run_policy(
        EcoHoloEnv(channel=args.channel, seed=EVAL_SEED, quality_variant=args.quality_variant), fixed("medium"), args.episodes)
    results["policies"]["ALWAYS_LOW"] = run_policy(
        EcoHoloEnv(channel=args.channel, seed=EVAL_SEED, quality_variant=args.quality_variant), fixed("low"), args.episodes)
    results["policies"]["ALWAYS_HIGH"] = run_policy(
        EcoHoloEnv(channel=args.channel, seed=EVAL_SEED, quality_variant=args.quality_variant), fixed("high"), args.episodes)
    for mode in ("MAPPO", "IPPO", "SINGLE"):
        ckpt = PROJECT_ROOT / "experiments" / "checkpoints" / f"rl_{mode.lower()}_{args.channel}.pt"
        if not ckpt.exists():
            print(f"checkpoint {ckpt} missing — skipping {mode}")
            continue
        trainer = MultiAgentPPO(mode, seed=EVAL_SEED, channel=args.channel)
        trainer.load(ckpt)
        for a in trainer.actors:
            a.eval()

        def learned(obs, _t=trainer):
            actions, _ = _t.act_all(obs, deterministic=True)
            return _t.decode(actions)

        env2 = EcoHoloEnv(channel=args.channel, seed=EVAL_SEED, quality_variant=args.quality_variant)
        results["policies"][mode] = run_policy(env2, learned, args.episodes)
    results["paired_note"] = ("Fresh env per policy, same seed 123: all policies "
                              "see identical SNR/importance sequences (paired).")
    with open(PROJECT_ROOT / "experiments" / "results" / args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"channel={args.channel} episodes={args.episodes}")
    for name, m in results["policies"].items():
        print(f"  {name:12s} reward/ep={m['mean_reward_per_episode']:7.2f} D1={m['mean_d1_db']:5.2f}dB "
              f"E/ep={m['energy_j_per_episode']:6.2f}J E/frame={m['energy_j_per_frame']:.3f}J "
              f"lat={m['mean_latency_ms']:6.1f}ms viol={m['deadline_violation_rate']:.3f} "
              f"fair={m['jains_fairness']:.4f}")


if __name__ == "__main__":
    main()
