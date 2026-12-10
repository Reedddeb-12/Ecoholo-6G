"""EcoHolo-6G Weeks 9-10 — MAPPO (CTDE), Independent PPO, Single-Agent PPO.

Agents (report §6.4): 3 Semantic Transmission Agents (one per device,
action = fidelity {low, medium, high}) + 1 Green Wireless Resource
Allocation Agent at the gNB (action = bandwidth split x power level,
12 combos: 4 splits x 3 power levels). Observation per device agent:
4-dim (importance level, SNR, queue, energy-budget fraction); the gNB
agent and all critics see the concatenated 12-dim global state.

Three training modes, one codebase, honest differences:
  MAPPO    — decentralised actors (per-agent obs) + ONE centralised
             critic on the global state (CTDE).
  IPPO     — each agent has its own actor AND its own critic on its
             own observation only (no centralisation, no sharing).
  SINGLE   — one central policy with the global observation and four
             action heads (3 fidelity + 1 gNB), one central critic;
             the joint action is chosen centrally each step.

All use PPO (clip 0.2, GAE lambda 0.95, gamma 0.99, 4 epochs per
update, minibatch = one episode of 20 steps x 4 agents' transitions
handled per-agent). Networks: MLP 64-64, tanh. CPU-only, tiny.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rl.env import EcoHoloEnv, FIDELITIES

# Bandwidth splits for the default 3-device case (kept exact for
# reproducibility of the Weeks 9-12 runs). For N != 3 devices the
# splits are built the same way: 0.6 to one device, the rest shared
# equally, plus the equal split (see MultiAgentPPO.__init__).
BW_SPLITS = [(0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6),
             (1 / 3, 1 / 3, 1 / 3)]
P_LEVELS = [0.1, 0.25, 0.5]
GNB_ACTIONS = [(s, p) for s in range(len(BW_SPLITS)) for p in range(len(P_LEVELS))]


def build_splits(n_dev: int):
    if n_dev == 3:
        return list(BW_SPLITS)
    splits = []
    for j in range(n_dev):
        share = [0.4 / (n_dev - 1)] * n_dev
        share[j] = 0.6
        splits.append(tuple(share))
    splits.append(tuple([1.0 / n_dev] * n_dev))
    return splits
N_DEVICE_ACTIONS = 3
N_GNB_ACTIONS = len(GNB_ACTIONS)  # 12


class Actor(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Linear(hidden, n_actions)

    def forward(self, obs):
        return self.head(self.net(obs))

    def act(self, obs):
        logits = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item())


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def ppo_update(actor, critic, obs, actions, old_logp, returns, advantages,
               optimiser, clip=0.2, epochs=4):
    obs_t = torch.tensor(np.array(obs), dtype=torch.float32)
    act_t = torch.tensor(actions, dtype=torch.int64)
    old_t = torch.tensor(old_logp, dtype=torch.float32)
    ret_t = torch.tensor(returns, dtype=torch.float32)
    adv_t = torch.tensor(advantages, dtype=torch.float32)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    for _ in range(epochs):
        logits = actor(obs_t)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(act_t)
        ratio = torch.exp(logp - old_t)
        s1 = ratio * adv_t
        s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t
        loss_a = -torch.min(s1, s2).mean()
        loss_c = F.mse_loss(critic(obs_t), ret_t)
        loss = loss_a + 0.5 * loss_c
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return float(loss_a.item()), float(loss_c.item())


def compute_gae(rewards, values, gamma=0.99, lam=0.95):
    adv, gae = np.zeros(len(rewards)), 0.0
    next_v = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
        next_v = values[t]
    return adv, adv + np.array(values)


class MultiAgentPPO:
    """One trainer for MAPPO / IPPO / SINGLE (mode selects the wiring)."""

    def __init__(self, mode: str, seed: int = 42, lr: float = 3e-3,
                 channel: str = "awgn", **env_kwargs):
        assert mode in ("MAPPO", "IPPO", "SINGLE")
        self.mode = mode
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.env = EcoHoloEnv(channel=channel, seed=seed, **env_kwargs)
        # NOTE: actors/critics are built for self.env.n_devices at
        # construction; pass n_devices here (not by replacing env after).
        n_dev = self.env.n_devices
        self.n_dev = n_dev
        self.bw_splits = build_splits(n_dev)
        self.gnb_actions = [(s, p) for s in range(len(self.bw_splits))
                            for p in range(len(P_LEVELS))]
        self.n_gnb_actions = len(self.gnb_actions)
        if mode == "SINGLE":
            self.actors = [Actor(4 * n_dev, N_DEVICE_ACTIONS) for _ in range(n_dev)]
            self.actors.append(Actor(4 * n_dev, len(self.gnb_actions)))
            self.critics = [Critic(4 * n_dev)]
            self.shared_critic = True
        elif mode == "MAPPO":
            self.actors = [Actor(4, N_DEVICE_ACTIONS) for _ in range(n_dev)]
            self.actors.append(Actor(4 * n_dev, len(self.gnb_actions)))
            self.critics = [Critic(4 * n_dev)]
            self.shared_critic = True
        else:  # IPPO
            self.actors = [Actor(4, N_DEVICE_ACTIONS) for _ in range(n_dev)]
            self.actors.append(Actor(4 * n_dev, len(self.gnb_actions)))
            self.critics = [Critic(4) for _ in range(n_dev)] + [Critic(4 * n_dev)]
            self.shared_critic = False
        params = []
        for a in self.actors:
            params += list(a.parameters())
        for c in self.critics:
            params += list(c.parameters())
        self.opt = torch.optim.Adam(params, lr=lr)

    def _obs_for(self, obs, agent_idx):
        if self.mode == "SINGLE":
            return np.concatenate(obs).astype(np.float32)
        if agent_idx < self.n_dev:
            return obs[agent_idx]
        return np.concatenate(obs).astype(np.float32)

    def _critic_obs_for(self, obs, agent_idx):
        if self.shared_critic:
            return np.concatenate(obs).astype(np.float32)
        if agent_idx < self.n_dev:
            return obs[agent_idx]
        return np.concatenate(obs).astype(np.float32)

    def act_all(self, obs, deterministic=False):
        actions, logps = [], []
        for i, actor in enumerate(self.actors):
            o = torch.tensor(self._obs_for(obs, i), dtype=torch.float32)
            logits = actor(o)
            if deterministic:
                a = int(torch.argmax(logits).item())
                lp = float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor(a)).item())
            else:
                a, lp = actor.act(o)
            actions.append(a)
            logps.append(lp)
        return actions, logps

    def decode(self, actions):
        fids = [FIDELITIES[a] for a in actions[:self.n_dev]]
        s_idx, p_idx = self.gnb_actions[actions[self.n_dev]]
        return fids, list(self.bw_splits[s_idx]), [P_LEVELS[p_idx]] * self.n_dev

    def train(self, n_episodes: int = 300, log_every: int = 50):
        history = {"episode_reward": []}
        for ep in range(n_episodes):
            obs = self.env.reset()
            # Per-agent trajectories: (obs, action, logp, value, reward)
            trajs = [[] for _ in range(self.n_dev + 1)]
            ep_reward = 0.0
            done = False
            while not done:
                actions, logps = self.act_all(obs)
                fids, shares, powers = self.decode(actions)
                obs2, reward, done, _ = self.env.step(fids, shares, powers)
                ep_reward += reward
                for i in range(self.n_dev + 1):
                    with torch.no_grad():
                        v = float(self.critics[0 if self.shared_critic else i](
                            torch.tensor(self._critic_obs_for(obs, i), dtype=torch.float32)).item())
                    # Store BOTH the actor obs and the critic obs: in
                    # MAPPO the critic sees the 12-dim global state
                    # while device actors see their own 4-dim obs.
                    trajs[i].append((self._obs_for(obs, i), self._critic_obs_for(obs, i),
                                     actions[i], logps[i], v, reward))
                obs = obs2
            history["episode_reward"].append(round(ep_reward, 3))
            for i in range(self.n_dev + 1):
                tr = trajs[i]
                o = [t[0] for t in tr]
                o_c = [t[1] for t in tr]
                a = [t[2] for t in tr]
                lp = [t[3] for t in tr]
                vals = [t[4] for t in tr]
                rew = [t[5] for t in tr]
                adv, ret = compute_gae(rew, vals)
                critic = self.critics[0 if self.shared_critic else i]
                self._ppo_update_one(self.actors[i], critic, o, a, lp, ret, adv, o_c)
            if (ep + 1) % log_every == 0:
                recent = history["episode_reward"][-log_every:]
                print(f"[{self.mode}] episode {ep + 1}/{n_episodes} "
                      f"mean reward {np.mean(recent):.3f}", flush=True)
        return history

    def _ppo_update_one(self, actor, critic, obs, actions, old_logp, returns,
                        advantages, critic_obs):
        obs_t = torch.tensor(np.array(obs), dtype=torch.float32)
        cobs_t = torch.tensor(np.array(critic_obs), dtype=torch.float32)
        act_t = torch.tensor(actions, dtype=torch.int64)
        old_t = torch.tensor(old_logp, dtype=torch.float32)
        ret_t = torch.tensor(returns, dtype=torch.float32)
        adv_t = torch.tensor(advantages, dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        for _ in range(4):
            logits = actor(obs_t)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act_t)
            ratio = torch.exp(logp - old_t)
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
            loss_a = -torch.min(s1, s2).mean()
            loss_c = F.mse_loss(critic(cobs_t), ret_t)
            loss = loss_a + 0.5 * loss_c
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def save(self, path):
        torch.save({"mode": self.mode,
                    "actors": [a.state_dict() for a in self.actors],
                    "critics": [c.state_dict() for c in self.critics]}, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for a, sd in zip(self.actors, ck["actors"]):
            a.load_state_dict(sd)
        for c, sd in zip(self.critics, ck["critics"]):
            c.load_state_dict(sd)
        for a in self.actors:
            a.eval()
        for c in self.critics:
            c.eval()
