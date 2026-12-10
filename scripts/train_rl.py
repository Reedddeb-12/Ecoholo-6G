"""EcoHolo-6G Weeks 9-10 — train MAPPO / IPPO / Single-Agent PPO.

Usage (from the project root):
    python scripts/train_rl.py --mode MAPPO --episodes 300
    python scripts/train_rl.py --mode IPPO --episodes 300
    python scripts/train_rl.py --mode SINGLE --episodes 300

Checkpoints: experiments/checkpoints/rl_<mode>.pt (lowercase); training
history: experiments/logs/train_rl_<mode>.json. Channel and reward
overrides come from configs/energy_config.yaml; --channel selects
awgn (default) or rayleigh.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rl.mappo import MultiAgentPPO  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["MAPPO", "IPPO", "SINGLE"], required=True)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--channel", choices=["awgn", "rayleigh"], default="awgn")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--beta", type=float, default=None, help="reward energy weight override")
    ap.add_argument("--lambda-r", type=float, default=None, help="reward latency weight override")
    ap.add_argument("--mu", type=float, default=None, help="reward deadline weight override")
    ap.add_argument("--quality-variant", choices=["semantic", "nonsemantic"], default="semantic")
    ap.add_argument("--n-devices", type=int, default=None)
    ap.add_argument("--snr-values", type=str, default=None, help="comma-separated SNR list, e.g. -5,0,5")
    ap.add_argument("--level-probs", type=str, default=None, help="comma-separated low,medium,high probs")
    args = ap.parse_args()
    t0 = time.time()
    overrides = {}
    if args.beta is not None:
        overrides["beta_energy"] = args.beta
    if args.lambda_r is not None:
        overrides["lambda_latency"] = args.lambda_r
    if args.mu is not None:
        overrides["mu_deadline"] = args.mu
    env_kwargs = {"reward_overrides": overrides or None,
                  "quality_variant": args.quality_variant}
    if args.n_devices is not None:
        env_kwargs["n_devices"] = args.n_devices
    if args.snr_values is not None:
        env_kwargs["snr_values"] = [float(x) for x in args.snr_values.split(",")]
    if args.level_probs is not None:
        env_kwargs["level_probs"] = [float(x) for x in args.level_probs.split(",")]
    trainer = MultiAgentPPO(args.mode, seed=args.seed, channel=args.channel, **env_kwargs)
    history = trainer.train(n_episodes=args.episodes, log_every=50)
    elapsed = time.time() - t0
    suffix = ""
    if overrides:
        suffix = "_" + "_".join(f"{k}{v}" for k, v in sorted(overrides.items()))
    tag = args.channel
    if args.quality_variant != "semantic":
        tag += "_nonsemantic"
    if args.n_devices is not None:
        tag += f"_n{args.n_devices}"
    ckpt = PROJECT_ROOT / "experiments" / "checkpoints" / f"rl_{args.mode.lower()}_{tag}{suffix}.pt"
    trainer.save(ckpt)
    run = {"mode": args.mode, "channel": args.channel, "tag": tag,
           "quality_variant": args.quality_variant, "n_devices": args.n_devices,
           "episodes": args.episodes,
           "seed": args.seed, "reward_overrides": overrides,
           "seconds": round(elapsed, 1),
           "seconds_per_episode": round(elapsed / args.episodes, 3),
           "episode_reward": history["episode_reward"],
           "mean_reward_last_50": round(float(sum(history["episode_reward"][-50:]) / 50), 3)}
    with open(PROJECT_ROOT / "experiments" / "logs" / f"train_rl_{args.mode.lower()}_{tag}{suffix}.json", "w") as fh:
        json.dump(run, fh, indent=2)
    print(f"[{args.mode}/{args.channel}] trained {args.episodes} episodes in {elapsed:.1f}s "
          f"({elapsed / args.episodes:.2f}s/ep); mean reward last 50: {run['mean_reward_last_50']}; "
          f"checkpoint {ckpt}")


if __name__ == "__main__":
    main()
