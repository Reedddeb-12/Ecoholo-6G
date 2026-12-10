"""EcoHolo-6G Weeks 9-10 — tests for the RL environment and action decoding."""
import numpy as np
import pytest

from src.rl.env import EcoHoloEnv, jains_fairness
from src.rl.mappo import GNB_ACTIONS, MultiAgentPPO


def test_jains_fairness_equal_is_one():
    assert jains_fairness(np.array([10.0, 10.0, 10.0])) == pytest.approx(1.0)


def test_jains_fairness_unequal_below_one():
    assert jains_fairness(np.array([30.0, 0.0, 0.0])) == pytest.approx(1 / 3)


def test_env_reset_obs_shapes():
    env = EcoHoloEnv(channel="awgn", seed=42)
    obs = env.reset()
    assert len(obs) == 3
    assert all(o.shape == (4,) for o in obs)


def test_env_step_returns_finite_reward_and_info():
    env = EcoHoloEnv(channel="awgn", seed=42)
    env.reset()
    _, r, done, info = env.step(["medium"] * 3, [1 / 3] * 3, [0.25] * 3)
    assert np.isfinite(r)
    assert len(info["qualities_db"]) == 3
    assert len(info["latencies_s"]) == 3
    assert 0.0 <= info["fairness"] <= 1.0
    assert done is False


def test_env_episode_terminates_after_20_steps():
    env = EcoHoloEnv(channel="awgn", seed=42)
    env.reset()
    done = False
    for _ in range(20):
        _, _, done, _ = env.step(["low"] * 3, [1 / 3] * 3, [0.25] * 3)
    assert done is True


def test_gnb_action_space_size():
    assert len(GNB_ACTIONS) == 12


def test_transmit_power_improves_effective_snr():
    """Week 10 fix: higher P_tx must raise quality / lower latency,
    not just cost energy. Same seed, same fidelities/shares."""
    env_hi = EcoHoloEnv(channel="awgn", seed=7)
    env_hi.reset()
    _, _, _, info_hi = env_hi.step(["medium"] * 3, [1 / 3] * 3, [0.5] * 3)
    env_lo = EcoHoloEnv(channel="awgn", seed=7)
    env_lo.reset()
    _, _, _, info_lo = env_lo.step(["medium"] * 3, [1 / 3] * 3, [0.1] * 3)
    assert np.mean(info_hi["qualities_db"]) >= np.mean(info_lo["qualities_db"])
    assert np.mean(info_hi["latencies_s"]) <= np.mean(info_lo["latencies_s"])


def test_mappo_decode_roundtrip():
    tr = MultiAgentPPO("MAPPO", seed=42)
    fids, shares, powers = tr.decode([2, 1, 0, 0])
    assert fids == ["high", "medium", "low"]
    assert shares == [0.6, 0.2, 0.2]
    assert powers == [0.1, 0.1, 0.1]
