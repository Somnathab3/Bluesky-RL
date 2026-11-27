"""Candidate-scoring student: discrete SAC over the planner's heading x speed lattice, anchored to the
GPU planner's cost table, trained directly in FastSim.

Why a discrete head: the teacher's decision is an argmin over candidates. Regressing that argmin
averaged near-tied corridors into the wrong heading and capped imitation at ~110/200 (RESULTS doc).
Here the policy outputs a distribution over the same 63 candidates (21 headings x 3 speeds), the
critic a Q-value per candidate, and the teacher anchor is a KL to softmax(-cost / tau), which keeps
every good corridor good.

Training loop (no SB3): FastSim rollouts (N envs) -> GPU replay buffer -> discrete-SAC updates with
the KL anchor. Phase 1 (DAgger): actions mixed with the teacher's, loss = KL only. Phase 2: SAC + KL
with the anchor annealed. Evaluation stays on BlueSky through atc_agent.evaluation.evaluate.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces

from .config import ActionConfig, ObsConfig, RewardConfig, ReplayConfig
from .model import EntityExtractor
from .observation import ObservationBuilder


# ------------------------------------------------------------------ network
class CandidateNet(nn.Module):
    """Extractor + MLP head over n_actions logits (actor) or Q-values (critic)."""

    def __init__(self, obs_space, n_actions, hidden=256):
        super().__init__()
        self.ext = EntityExtractor(obs_space)
        self.head = nn.Sequential(nn.Linear(self.ext.features_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, n_actions))

    def forward(self, obs):
        return self.head(self.ext(obs))


class ResidualActor(nn.Module):
    """Frozen base network plus a trainable network whose output starts at zero (logits are summed)."""

    def __init__(self, obs_space, n_actions, hidden, res_hidden):
        super().__init__()
        self.base = CandidateNet(obs_space, n_actions, hidden).requires_grad_(False)
        self.res = CandidateNet(obs_space, n_actions, res_hidden)
        nn.init.zeros_(self.res.head[-1].weight); nn.init.zeros_(self.res.head[-1].bias)

    def forward(self, obs):
        return self.base(obs) + self.res(obs)


class Student(nn.Module):
    def __init__(self, obs_space, offsets_deg, speeds, hidden=256, residual=0):
        super().__init__()
        self.offsets = torch.tensor(np.asarray(offsets_deg, dtype=np.float32))
        self.speeds = torch.tensor(np.asarray(speeds, dtype=np.float32))
        self.K, self.S = len(offsets_deg), len(speeds)
        self.nA = self.K * self.S
        self.actor = ResidualActor(obs_space, self.nA, hidden, residual) if residual else CandidateNet(obs_space, self.nA, hidden)
        self.q1 = CandidateNet(obs_space, self.nA, hidden)
        self.q2 = CandidateNet(obs_space, self.nA, hidden)

    def logits(self, obs):
        return self.actor(obs)

    def to_competition_action(self, idx, action_cfg: ActionConfig):
        """(B,) candidate index -> (B, 2) competition action, same mapping as the planner."""
        a_idx = idx // self.S; s_idx = idx % self.S
        off = self.offsets.to(idx.device)[a_idx]
        frac = torch.clamp(off / action_cfg.residual_deg, -1.0, 1.0)
        a_hdg = torch.sign(frac) * frac.abs() ** (1.0 / action_cfg.residual_exponent)
        return torch.stack([a_hdg, self.speeds.to(idx.device)[s_idx]], dim=1)


# ------------------------------------------------------------------ replay
class GpuDictBuffer:
    def __init__(self, obs_space, n_actions, capacity, device):
        self.cap = int(capacity); self.dev = device; self.n = 0; self.ptr = 0
        self.obs = {k: torch.zeros((self.cap, *sp.shape), dtype=torch.float32, device=device) for k, sp in obs_space.spaces.items()}
        self.next_obs = {k: torch.zeros_like(v) for k, v in self.obs.items()}
        self.act = torch.zeros(self.cap, dtype=torch.long, device=device)
        self.rew = torch.zeros(self.cap, device=device)
        self.done = torch.zeros(self.cap, device=device)
        self.table = torch.zeros(self.cap, n_actions, device=device)
        self.has_label = torch.zeros(self.cap, dtype=torch.bool, device=device)

    def add(self, obs, next_obs, act, rew, done, table, has_label=True):
        B = act.shape[0]
        idx = (self.ptr + torch.arange(B, device=self.dev)) % self.cap
        for k in self.obs:
            self.obs[k][idx] = obs[k]; self.next_obs[k][idx] = next_obs[k]
        self.act[idx] = act; self.rew[idx] = rew; self.done[idx] = done; self.table[idx] = table
        self.has_label[idx] = bool(has_label)
        self.ptr = int((self.ptr + B) % self.cap); self.n = min(self.n + B, self.cap)

    def sample(self, B):
        idx = torch.randint(0, self.n, (B,), device=self.dev)
        return ({k: v[idx] for k, v in self.obs.items()}, {k: v[idx] for k, v in self.next_obs.items()},
                self.act[idx], self.rew[idx], self.done[idx], self.table[idx], self.has_label[idx])


# ------------------------------------------------------------------ trainer
class DiscreteSACTrainer:
    def __init__(self, sim, planner, obs_space, device, lr=3e-4, gamma=0.99, tau_polyak=0.005, kl_tau=1.0,
                 target_entropy_frac=0.3, buffer_size=1_000_000, hidden=256, residual=0):
        self.sim = sim; self.fp = planner; self.dev = device
        self.model = Student(obs_space, planner.offsets.cpu().numpy(), planner.speeds, hidden, residual).to(device)
        self.q_targ = copy.deepcopy(nn.ModuleList([self.model.q1, self.model.q2])).requires_grad_(False)
        self.opt_pi = torch.optim.Adam(self.model.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(list(self.model.q1.parameters()) + list(self.model.q2.parameters()), lr=lr)
        self.log_alpha = torch.zeros((), device=device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = target_entropy_frac * math.log(self.model.nA)
        self.gamma, self.polyak, self.kl_tau = gamma, tau_polyak, kl_tau
        self.buf = GpuDictBuffer(obs_space, self.model.nA, buffer_size, device)
        self.nA = self.model.nA
        self.demo = None

    # ------------------------------------------------------------ demonstrations (Route 2)
    def load_demos(self, path, weight=1.0, margin=0.5, batch=1024):
        z = np.load(path)
        keys = [k[4:] for k in z.files if k.startswith("obs_")]
        dev = self.dev
        self.demo = dict(obs={k: torch.as_tensor(z["obs_" + k], device=dev) for k in keys},
                         next_obs={k: torch.as_tensor(z["next_obs_" + k], device=dev) for k in keys},
                         act=torch.as_tensor(z["act"], device=dev), rew=torch.as_tensor(z["rew"], device=dev),
                         done=torch.as_tensor(z["done"], device=dev))
        self.demo_n = int(self.demo["act"].shape[0]); self.demo_w = float(weight); self.demo_m = float(margin); self.demo_b = int(batch)

    def _demo_sample(self):
        i = torch.randint(0, self.demo_n, (self.demo_b,), device=self.dev)
        d = self.demo
        return ({k: v[i] for k, v in d["obs"].items()}, {k: v[i] for k, v in d["next_obs"].items()}, d["act"][i], d["rew"][i], d["done"][i])

    def demo_actor_loss(self, obs, act):
        """Large-margin loss (the demonstrated candidate must beat every other by demo_m) plus cross-entropy."""
        lg = self.model.logits(obs)
        onehot = F.one_hot(act, self.nA).float()
        margin = ((lg + self.demo_m * (1.0 - onehot)).max(dim=1).values - lg.gather(1, act[:, None])[:, 0]).mean()
        return margin + F.cross_entropy(lg, act)

    @torch.no_grad()
    def demo_accuracy(self, chunk=8192):
        """Share of recorded decisions where argmax equals the recorded candidate, and the smallest winning margin."""
        hit = 0; worst = float("inf")
        for c in range(0, self.demo_n, chunk):
            o = {k: v[c:c + chunk] for k, v in self.demo["obs"].items()}; a = self.demo["act"][c:c + chunk]
            lg = self.model.logits(o)
            top = lg.gather(1, a[:, None])[:, 0]
            other = lg.masked_fill(F.one_hot(a, self.nA).bool(), -1e9).max(dim=1).values
            m = top - other
            hit += int((m > 0).sum()); worst = min(worst, float(m.min()))
        return hit / self.demo_n, worst

    def teacher_probs(self, table):
        return F.softmax(-table / self.kl_tau, dim=1)

    @torch.no_grad()
    def act(self, obs, teacher_table=None, p_teacher=0.0, deterministic=False):
        logits = self.model.logits(obs)
        if deterministic:
            idx = logits.argmax(dim=1)
        else:
            idx = torch.distributions.Categorical(logits=logits).sample()
        if teacher_table is not None and p_teacher > 0:
            t_idx = teacher_table.argmin(dim=1)
            use_t = torch.rand(idx.shape[0], device=idx.device) < p_teacher
            idx = torch.where(use_t, t_idx, idx)
        return idx

    def update(self, B, kl_weight, rl=True, actor=True):
        obs, nobs, act, rew, done, table, has_label = self.buf.sample(B)
        p_t = self.teacher_probs(table)
        logits = self.model.logits(obs)
        logp = F.log_softmax(logits, dim=1)
        # the KL anchor is averaged over the transitions that carry a teacher table (labels may be
        # computed every k-th step to halve the planner cost; unlabelled transitions still train the critic)
        kl_each = (p_t * (torch.log(p_t + 1e-8) - logp)).sum(1)
        w = has_label.float()
        kl = (kl_each * w).sum() / w.sum().clamp_min(1.0)
        stats = {"kl": float(kl.detach())}
        dl = None
        if self.demo is not None:
            dobs, dnobs, dact, drew, ddone = self._demo_sample()
            dl = self.demo_actor_loss(dobs, dact); stats["demo"] = float(dl.detach())
        if not rl:
            loss = kl + (self.demo_w * dl if dl is not None else 0.0)
            self.opt_pi.zero_grad(set_to_none=True); loss.backward(); self.opt_pi.step()
            return stats
        if self.demo is not None:   # demonstrations also enter the TD update (RL from demonstrations)
            obs = {k: torch.cat([obs[k], dobs[k]]) for k in obs}; nobs = {k: torch.cat([nobs[k], dnobs[k]]) for k in nobs}
            act = torch.cat([act, dact]); rew = torch.cat([rew, drew]); done = torch.cat([done, ddone])
            logits = self.model.logits(obs); logp = F.log_softmax(logits, dim=1)
            B = act.shape[0] - dact.shape[0]
        else:
            B = act.shape[0]
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            nlogits = self.model.logits(nobs); nlogp = F.log_softmax(nlogits, 1); npi = nlogp.exp()
            qn = torch.minimum(self.q_targ[0](nobs), self.q_targ[1](nobs))
            v_next = (npi * (qn - alpha * nlogp)).sum(1)
            y = rew + self.gamma * (1.0 - done) * v_next
        q1 = self.model.q1(obs).gather(1, act[:, None])[:, 0]; q2 = self.model.q2(obs).gather(1, act[:, None])[:, 0]
        lq = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_q.zero_grad(set_to_none=True); lq.backward(); self.opt_q.step()
        with torch.no_grad():
            qmin = torch.minimum(self.model.q1(obs), self.model.q2(obs))
        if not actor:                                       # critic warm-up: the policy stays as it is
            self._polyak(); stats.update(q=float(q1.mean().detach()), lq=float(lq.detach()), alpha=float(alpha)); return stats
        pi = logp.exp()
        lpi = (pi * (alpha * logp - qmin)).sum(1).mean() + kl_weight * kl
        if dl is not None:
            lpi = lpi + self.demo_w * dl
        self.opt_pi.zero_grad(set_to_none=True); lpi.backward(); self.opt_pi.step()
        ent = -(pi * logp).sum(1).mean().detach()
        la = -(self.log_alpha * (self.target_entropy - ent))
        self.opt_alpha.zero_grad(set_to_none=True); la.backward(); self.opt_alpha.step()
        self._polyak()
        stats.update(q=float(q1.mean().detach()), lq=float(lq.detach()), lpi=float(lpi.detach()), alpha=float(alpha), ent=float(ent))
        return stats

    @torch.no_grad()
    def _polyak(self):
        for tq, q in zip(self.q_targ, (self.model.q1, self.model.q2)):
            for pt, p in zip(tq.parameters(), q.parameters()):
                pt.mul_(1 - self.polyak).add_(self.polyak * p)

    def save(self, path, meta):
        torch.save({"model": self.model.state_dict(), "meta": meta}, path)


# ------------------------------------------------------------------ BlueSky-side policy
class StudentPolicy:
    """Looks like atc_agent.policy.Policy to the evaluation harness; acts by argmax over candidates."""

    def __init__(self, ckpt_path, device="cuda"):
        ck = torch.load(ckpt_path, map_location=device)
        meta = ck["meta"]
        from .policy import _dataclass_from
        self.obs_cfg = _dataclass_from(ObsConfig, meta.get("obs")); self.action_cfg = _dataclass_from(ActionConfig, meta.get("action"))
        self.reward_cfg = None
        space = ObservationBuilder(self.obs_cfg).space()
        self.model = Student(space, meta["offsets"], meta["speeds"], meta.get("hidden", 256), meta.get("residual", 0)).to(device).eval()
        self.model.load_state_dict(ck["model"]); self.dev = device

    def make_env(self, **kwargs):
        from .env import make_env
        kwargs.setdefault("obs_cfg", self.obs_cfg); kwargs.setdefault("action_cfg", self.action_cfg)
        return make_env(**kwargs)

    @torch.no_grad()
    def act(self, obs):
        batched = obs["own"].ndim == 2
        o = {k: torch.as_tensor(np.asarray(v, dtype=np.float32), device=self.dev) for k, v in obs.items()}
        if not batched:
            o = {k: v[None] for k, v in o.items()}
        idx = self.model.logits(o).argmax(dim=1)
        a = self.model.to_competition_action(idx, self.action_cfg).cpu().numpy()
        return a if batched else a[0]


class EnsemblePolicy(StudentPolicy):
    """Several student checkpoints acting together: per state, the candidate with the highest mean
    log-probability across members (one deterministic policy; checkpoints share the observation and lattice)."""

    def __init__(self, ckpt_paths, device="cuda"):
        super().__init__(ckpt_paths[0], device=device)
        self.members = [self.model]
        for p in ckpt_paths[1:]:
            m = StudentPolicy(p, device=device)
            assert m.model.nA == self.model.nA
            self.members.append(m.model)

    @torch.no_grad()
    def act(self, obs):
        import torch.nn.functional as F
        batched = obs["own"].ndim == 2
        o = {k: torch.as_tensor(np.asarray(v, dtype=np.float32), device=self.dev) for k, v in obs.items()}
        if not batched:
            o = {k: v[None] for k, v in o.items()}
        lp = torch.stack([F.log_softmax(m.logits(o), dim=1) for m in self.members]).mean(0)
        a = self.model.to_competition_action(lp.argmax(dim=1), self.action_cfg).cpu().numpy()
        return a if batched else a[0]
