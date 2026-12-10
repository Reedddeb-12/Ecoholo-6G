"""EcoHolo-6G Weeks 9-12 — multi-user semantic-communication environment.

Simulated environment (report §11: 1 gNB, 3 devices). This is a
SIMULATION built on measured components, not a radio testbed:

- Reconstruction quality Q comes from the MEASURED DeepJSCC lookup
  table (Week 8 SNR sweep: D1 PSNR per fidelity x channel x SNR).
  The env refuses to run until that file exists — no assumed curve.
- Transmission time/energy come from the link model in
  src/semantic_comm/channel.py (symbols, bandwidth share, Shannon
  spectral efficiency capped at 4 bits/s/Hz) and the energy constants
  in configs/energy_config.yaml (labelled model assumptions there).
- Encode/decode energy uses the MEASURED per-block CPU time
  (Week 8 timing file) x an assumed 15 W edge CPU.

Episode: 20 steps (frames). Each step, device i has a block whose
importance mix is drawn from the measured Week 4 cell distribution
(high 19 / medium 106 / low 4906 cells over both test tiles — the
device's block level is sampled with those probabilities, seed 42)
and an SNR drawn per device per step from {-5, 0, 5, 10, 15, 20} dB
(uniform). Actions (per step):
  - each device's Semantic Transmission Agent: fidelity {low, medium, high}
  - gNB Green Resource Allocation Agent: bandwidth shares (simplex over
    3 devices, in 0.1 steps via a discrete allocation) and power level
    {0.1, 0.25, 0.5} W per device.
For the RL implementations the joint action is encoded as a discrete
index per agent (see mappo.py): device agents choose fidelity (3
actions); the gNB agent chooses one of 12 bandwidth/power combos
(4 bandwidth splits x 3 power levels).

Transmit power feeds back into the link (Week 10 fix): the drawn SNR
is the channel state at the REFERENCE power 0.25 W, and the effective
SNR is SNR + 10*log10(P_tx / 0.25), used for both the quality lookup
and the spectral efficiency. Before this fix P_tx only cost energy
and never helped, so the power action was (near-)irrelevant — the
Week 9 MAPPO run learned max power for no benefit. The fix is
recorded in research/week10_summary.md and all Week 9 checkpoints
were retrained after it.

Observation per device agent: [importance level (0/1/2), SNR/20,
queue (frames waiting, 0-1), remaining energy budget fraction].
gNB observation: concatenation of the three device observations +
channel states. Reward per step (report §8.3):
  R = a*Q_norm - b*E_norm - l*L_norm - m*D + e*F
with Q_norm = mean D1 PSNR / 40 (clipped to [0,1]), E_norm =
E_total per step / E_max, L_norm = mean latency / deadline,
D = deadline-violation fraction this step, F = Jain's fairness
index of the three devices' qualities. All coefficients from
configs/energy_config.yaml.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FIDELITIES = ["low", "medium", "high"]
FIDELITY_DIMS = {"low": 16, "medium": 32, "high": 64}
SNR_VALUES = [-5, 0, 5, 10, 15, 20]
# Measured Week 4 importance-cell distribution (both test tiles).
LEVEL_PROBS = np.array([4906, 106, 19], dtype=float)
LEVEL_PROBS /= LEVEL_PROBS.sum()  # low, medium, high


def jains_fairness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    s = x.sum()
    return float(s ** 2 / (len(x) * np.sum(x ** 2))) if s > 0 and np.sum(x ** 2) > 0 else 0.0


class EcoHoloEnv:
    def __init__(self, config_path=None, channel: str = "awgn", seed: int = 42,
                 reward_overrides: dict | None = None,
                 energy_overrides: dict | None = None,
                 quality_variant: str = "semantic",
                 n_devices: int | None = None,
                 snr_values: list | None = None,
                 level_probs: list | None = None):
        cfg_path = config_path or (PROJECT_ROOT / "configs" / "energy_config.yaml")
        with open(cfg_path) as fh:
            cfg = yaml.safe_load(fh)
        self.cfg = cfg
        self.channel = channel
        self.quality_variant = quality_variant
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        lookup_name = cfg["quality"]["lookup_csv"]
        if quality_variant == "nonsemantic":
            lookup_name = lookup_name.replace("deepjscc_snr_sweep.csv",
                                              "deepjscc_snr_sweep_nonsemantic.csv")
        lookup = PROJECT_ROOT / lookup_name
        if not lookup.exists():
            raise FileNotFoundError(
                f"quality lookup {lookup} missing — run the Week 8 SNR sweep first; "
                "the env does not invent a quality curve")
        self.lookup = pd.read_csv(lookup)
        rw = dict(cfg["reward"])
        if reward_overrides:
            rw.update(reward_overrides)
        self.reward_cfg = rw
        em = dict(cfg["energy_model"])
        if energy_overrides:
            em.update(energy_overrides)
        self.energy_cfg = em
        self.n_devices = int(n_devices) if n_devices is not None else int(cfg["network"]["n_devices"])
        self.snr_values = list(snr_values) if snr_values is not None else SNR_VALUES
        self.level_probs = (np.array(level_probs, dtype=float) / np.sum(level_probs)
                            if level_probs is not None else LEVEL_PROBS)
        self.bw_total = float(cfg["network"]["bandwidth_hz_total"])
        self.deadline = float(cfg["network"]["deadline_s"])
        self.episode_steps = int(cfg["network"]["episode_steps"])
        self.blocks_per_frame = int(cfg["network"].get("blocks_per_frame", 40))
        self.p_levels = list(cfg["network"]["p_tx_levels_w"])
        timing_path = PROJECT_ROOT / "experiments" / "results" / "deepjscc_timing.json"
        import json
        if timing_path.exists():
            timing = json.loads(timing_path.read_text())
            self.timing = timing.get("per_fidelity", {})
            self.enc_time = float(timing["encode_s_per_block"])
            self.dec_time = float(timing["decode_s_per_block"])
        else:
            self.timing = {}
            self.enc_time = 0.005
            self.dec_time = 0.005
        self.step_count = 0
        self.reset()

    def _quality(self, fidelity: str, snr_db: float) -> float:
        """Measured D1 PSNR (dB) for (fidelity, channel, SNR); nearest-SNR lookup."""
        sub = self.lookup[(self.lookup["variant"] == self.quality_variant) &
                          (self.lookup["level"] == fidelity) &
                          (self.lookup["channel"] == self.channel)]
        if len(sub) == 0:
            raise ValueError(f"no lookup rows for semantic/{fidelity}/{self.channel}")
        i = (sub["snr_db"] - snr_db).abs().idxmin()
        return float(sub.loc[i, "d1_psnr_db_mean"])

    def reset(self):
        self.step_count = 0
        self.energy_used = 0.0
        self.levels = self.rng.choice(3, size=self.n_devices, p=self.level_probs)
        self.snrs = self.rng.choice(self.snr_values, size=self.n_devices)
        self.queue = np.zeros(self.n_devices)
        return self._obs()

    def _obs(self):
        obs = []
        for i in range(self.n_devices):
            obs.append(np.array([self.levels[i] / 2.0, self.snrs[i] / 20.0,
                                 self.queue[i], 1.0 - min(self.energy_used / 50.0, 1.0)],
                                dtype=np.float32))
        return obs

    def step(self, fidelities: list[str], bw_shares: list[float], powers: list[float]):
        """One frame. Returns (obs, reward, done, info)."""
        qualities, energies, latencies = [], [], []
        for i in range(self.n_devices):
            fid = fidelities[i]
            # Effective SNR: drawn channel state at the 0.25 W reference
            # power, shifted by the chosen transmit power (Week 10 fix).
            snr = float(self.snrs[i]) + 10.0 * np.log10(max(powers[i], 1e-6) / 0.25)
            q_db = self._quality(fid, snr)
            qualities.append(q_db)
            symbols = FIDELITY_DIMS[fid] * 256 * self.blocks_per_frame
            bits = symbols * 4  # 16-QAM-equivalent
            cap = min(float(np.log2(1 + 10 ** (snr / 10.0))), 4.0)
            bw = max(bw_shares[i] * self.bw_total, 1.0)
            t_tx = bits / (bw * cap) if cap > 0 else 1.0
            e_tx = powers[i] * t_tx
            t_fid = self.timing.get(fid, {})
            enc_t = float(t_fid.get("encode_s_per_block", self.enc_time))
            dec_t = float(t_fid.get("decode_s_per_block", self.dec_time))
            e_proc = (enc_t + dec_t) * self.blocks_per_frame * float(self.energy_cfg["p_cpu_w_assumed"])
            e = (float(self.energy_cfg["e_sensing_j_per_frame"]) +
                 float(self.energy_cfg["e_preprocessing_j_per_frame"]) +
                 float(self.energy_cfg["e_reconstruction_j_per_frame"]) + e_proc + e_tx)
            energies.append(e)
            lat = t_tx + (enc_t + dec_t) * self.blocks_per_frame + 0.005
            latencies.append(lat)
        self.energy_used += float(np.sum(energies))
        q_norm = float(np.mean([min(max(q, 0.0), 40.0) / 40.0 for q in qualities]))
        e_norm = float(np.sum(energies) / 10.0)
        l_norm = float(np.mean([min(l, self.deadline * 2) / self.deadline for l in latencies]))
        viol = float(np.mean([1.0 if l > self.deadline else 0.0 for l in latencies]))
        fair = jains_fairness(np.array([min(max(q, 0.0), 40.0) for q in qualities]))
        r = self.reward_cfg
        reward = (r["alpha_quality"] * q_norm - r["beta_energy"] * e_norm
                  - r["lambda_latency"] * l_norm - r["mu_deadline"] * viol
                  + r["eta_fairness"] * fair)
        self.step_count += 1
        # Next-step state.
        self.levels = self.rng.choice(3, size=self.n_devices, p=self.level_probs)
        self.snrs = self.rng.choice(self.snr_values, size=self.n_devices)
        self.queue = np.clip(self.queue + np.array(
            [1.0 if l > self.deadline else -1.0 for l in latencies]) * 0.1, 0, 1)
        done = self.step_count >= self.episode_steps
        info = {"qualities_db": qualities, "energies_j": energies,
                "latencies_s": latencies, "deadline_violations": viol,
                "fairness": fair, "reward": float(reward),
                "energy_total_j": float(np.sum(energies))}
        return self._obs(), float(reward), done, info
