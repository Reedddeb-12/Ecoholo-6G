"""EcoHolo-6G Weeks 13-14 — ablation evaluations that evaluate_rl.py
cannot express (different device counts, SNR/importance distributions,
gNB-only policy). All evaluations are paired (fresh env per policy,
same seed 123, 50 episodes x 20 steps, AWGN unless noted) and use the
DEFAULT reward for comparability.

Ablations covered here:
  A3  w/o importance agent — trained MAPPO's gNB actor only, device
      fidelity fixed medium (resource allocation without importance).
  A7  different numbers of users — MAPPO trained/evaluated at N=2, N=5
      (checkpoints rl_mappo_awgn_n2 / rl_mappo_awgn_n5).
  A8  different SNR conditions — MAPPO (trained on the full SNR set)
      evaluated on a low-SNR-only env {-5, 0, 5} and a high-SNR-only
      env {15, 20}; Rayleigh numbers come from rl_eval_rayleigh.json.
  A9  different importance distributions — MAPPO evaluated under a
      hotspot distribution (low 0.2 / medium 0.3 / high 0.5) and a
      uniform distribution (1/3 each). Policy transfer: the policy
      was trained on the measured distribution.
Writes experiments/results/ablations.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_rl import run_policy  # noqa: E402
from src.rl.env import EcoHoloEnv  # noqa: E402
from src.rl.mappo import MultiAgentPPO  # noqa: E402

EVAL_SEED = 123
N_EP = 50


def learned_policy(trainer):
    def fn(obs):
        actions, _ = trainer.act_all(obs, deterministic=True)
        return trainer.decode(actions)
    return fn


def load_mappo(ckpt_name, seed=EVAL_SEED, channel="awgn", **env_kwargs):
    tr = MultiAgentPPO("MAPPO", seed=seed, channel=channel, **env_kwargs)
    tr.load(PROJECT_ROOT / "experiments" / "checkpoints" / ckpt_name)
    for a in tr.actors:
        a.eval()
    return tr


def main() -> None:
    out = {"eval_seed": EVAL_SEED, "episodes": N_EP, "ablations": {}}

    # A3: gNB-only (MAPPO gNB actor + fixed medium fidelity).
    tr = load_mappo("rl_mappo_awgn.pt")

    def gnb_only(obs):
        actions, _ = tr.act_all(obs, deterministic=True)
        fids, shares, powers = tr.decode(actions)
        return ["medium"] * tr.n_dev, shares, powers

    out["ablations"]["A3_no_importance_agent_gnb_only"] = run_policy(
        EcoHoloEnv(channel="awgn", seed=EVAL_SEED), gnb_only, N_EP)

    # A7: N=2 and N=5 (trained checkpoints).
    for n, ck in ((2, "rl_mappo_awgn_n2.pt"), (5, "rl_mappo_awgn_n5.pt")):
        trn = load_mappo(ck, n_devices=n)
        out["ablations"][f"A7_users_n{n}"] = run_policy(
            EcoHoloEnv(channel="awgn", seed=EVAL_SEED, n_devices=n),
            learned_policy(trn), N_EP)

    # A8: SNR regimes (policy transfer — trained on the full set).
    for name, snrs in (("lowsnr_-5_0_5", [-5, 0, 5]),
                       ("highsnr_15_20", [15, 20])):
        out["ablations"][f"A8_{name}"] = run_policy(
            EcoHoloEnv(channel="awgn", seed=EVAL_SEED, snr_values=snrs),
            learned_policy(tr), N_EP)

    # A9: importance distributions (policy transfer).
    for name, probs in (("hotspot", [0.2, 0.3, 0.5]),
                        ("uniform", [1 / 3, 1 / 3, 1 / 3])):
        out["ablations"][f"A9_{name}"] = run_policy(
            EcoHoloEnv(channel="awgn", seed=EVAL_SEED, level_probs=probs),
            learned_policy(tr), N_EP)

    with open(PROJECT_ROOT / "experiments" / "results" / "ablations.json", "w") as fh:
        json.dump(out, fh, indent=2)
    for name, m in out["ablations"].items():
        print(f"  {name:34s} reward/ep={m['mean_reward_per_episode']:6.2f} D1={m['mean_d1_db']:5.2f}dB "
              f"E/frame={m['energy_j_per_frame']:.3f}J lat={m['mean_latency_ms']:6.1f}ms "
              f"viol={m['deadline_violation_rate']:.3f} fair={m['jains_fairness']:.4f}")


if __name__ == "__main__":
    main()
