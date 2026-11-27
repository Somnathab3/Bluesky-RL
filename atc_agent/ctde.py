"""Centralised training, decentralised execution for the multi-agent student.

The actor is the shared Student: each aircraft acts on its own observation. The twin critics exist only in training and
see the whole episode: for aircraft i, Q_i(., a_-i) over the 63 candidates from the encoded observations, positions,
velocities and actions of all aircraft still flying (attention over the others, after Iqbal & Sha, MAAC, 2019).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import EntityExtractor
from .student import DiscreteSACTrainer


class CentralCritic(nn.Module):
    def __init__(self, obs_space, n_actions, hidden=256, dim=128, heads=4):
        super().__init__()
        self.ext = EntityExtractor(obs_space); f = self.ext.features_dim
        self.act_emb = nn.Embedding(n_actions, 32)
        self.tok = nn.Sequential(nn.Linear(f + 32 + 5, dim), nn.LayerNorm(dim), nn.SiLU())
        self.q = nn.Linear(f, dim); self.k = nn.Linear(dim, dim); self.v = nn.Linear(dim, dim)
        self.h = heads
        self.head = nn.Sequential(nn.Linear(f + dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, n_actions))

    def forward(self, obs, state, act, alive):
        """obs: dict of (B*A, ...); state (B, A, 4) = x, y [NM], heading [deg], speed [m/s]; act, alive (B, A)
        -> Q (B, A, n_actions). Q[i] does not depend on act[i] nor on aircraft that are not alive."""
        B, A = act.shape
        e = self.ext(obs).view(B, A, -1)
        x, y, h, v = state.unbind(-1); h = torch.deg2rad(h); vx, vy = v * torch.cos(h), v * torch.sin(h)
        diff = lambda t: t[:, None, :] - t[:, :, None]                       # (B, i, j): j relative to i
        dx, dy = diff(x), diff(y)
        rel = torch.stack([dx / 20, dy / 20, torch.hypot(dx, dy).clamp(max=100) / 20, diff(vx) / 200, diff(vy) / 200], -1)
        src = torch.cat([e, self.act_emb(act)], -1)[:, None].expand(B, A, A, -1)
        t = self.tok(torch.cat([src, rel], -1))
        q = self.q(e).view(B, A, 1, self.h, -1); k = self.k(t).view(B, A, A, self.h, -1); val = self.v(t).view(B, A, A, self.h, -1)
        s = (q * k).sum(-1) / k.shape[-1] ** 0.5                             # (B, i, j, heads)
        ok = alive[:, None, :] & ~torch.eye(A, dtype=torch.bool, device=act.device)[None]
        w = torch.softmax(s.masked_fill(~ok[..., None], -1e9), 2) * ok[..., None]
        ctx = (w[..., None] * val).sum(2).reshape(B, A, -1)
        return self.head(torch.cat([e, ctx], -1))


class JointBuffer:
    """Replay of whole-episode steps: one entry = the A aircraft of one group at one decision."""

    def __init__(self, obs_space, A, n_actions, capacity, dev):
        self.cap = int(capacity); self.A = A; self.n = self.ptr = 0; self.dev = dev
        z = lambda *s, t=torch.float32: torch.zeros((self.cap, A, *s), dtype=t, device=dev)
        self.obs = {k: z(*sp.shape) for k, sp in obs_space.spaces.items()}
        self.next_obs = {k: torch.zeros_like(v) for k, v in self.obs.items()}
        self.f = dict(state=z(4), next_state=z(4), act=z(t=torch.long), rew=z(), done=z(), table=z(n_actions),
                      alive=z(t=torch.bool), label=z(t=torch.bool))

    def add(self, obs, next_obs, **kw):
        """Every tensor is (N, ...) with N = groups * A; groups with no aircraft flying are dropped."""
        A = self.A; g = kw["alive"].view(-1, A).any(1).nonzero()[:, 0]
        if not len(g):
            return
        i = (self.ptr + torch.arange(len(g), device=self.dev)) % self.cap
        pick = lambda v: v.reshape(-1, A, *v.shape[1:])[g]
        for k in self.obs:
            self.obs[k][i] = pick(obs[k]).float(); self.next_obs[k][i] = pick(next_obs[k]).float()
        for k, v in kw.items():
            self.f[k][i] = pick(v)
        self.ptr = (self.ptr + len(g)) % self.cap; self.n = min(self.n + len(g), self.cap)

    def sample(self, B):
        i = torch.randint(0, self.n, (B,), device=self.dev); flat = lambda d: {k: v[i].flatten(0, 1) for k, v in d.items()}
        return flat(self.obs), flat(self.next_obs), {k: v[i] for k, v in self.f.items()}


class CTDETrainer(DiscreteSACTrainer):
    """DiscreteSACTrainer with joint replay and central twin critics; the actor update keeps the teacher KL anchor."""

    def __init__(self, sim, planner, obs_space, device, team=0.25, lr=3e-4, buffer_size=1_000_000, **kw):
        super().__init__(sim, planner, obs_space, device, lr=lr, buffer_size=1, **kw)
        self.A = sim.A; self.team = float(team)
        self.buf = JointBuffer(obs_space, self.A, self.nA, buffer_size // self.A, device)
        self.critics = nn.ModuleList([CentralCritic(obs_space, self.nA) for _ in range(2)]).to(device)
        self.c_targ = copy.deepcopy(self.critics).requires_grad_(False)
        self.opt_c = torch.optim.Adam(self.critics.parameters(), lr=3e-4)

    def load_demo_set(self, path, weight, margin, batch=4096):
        """Recorded flights to keep: every actor update adds weight * large-margin loss on a batch of them."""
        z = np.load(path); self.demo_w, self.demo_m, self.demo_b = float(weight), float(margin), int(batch)
        self.demo = {k[4:]: torch.as_tensor(z[k], device=self.dev).float() for k in z.files if k.startswith("obs_")}
        self.demo_act = torch.as_tensor(z["act"], device=self.dev).long(); self.demo_hard = torch.empty(0, dtype=torch.long, device=self.dev)

    def keep_loss(self):
        i = torch.randint(0, len(self.demo_act), (self.demo_b,), device=self.dev); h = self.demo_hard
        if h.numel():                                       # half of the batch: decisions still below the margin
            i[: self.demo_b // 2] = h[torch.randint(0, h.numel(), (self.demo_b // 2,), device=self.dev)]
        lg = self.model.logits({k: v[i] for k, v in self.demo.items()}); y = self.demo_act[i]; oh = F.one_hot(y, self.nA).float()
        return ((lg + self.demo_m * (1 - oh)).max(1).values - lg.gather(1, y[:, None])[:, 0]).mean()

    def update(self, B, kl_weight, rl=True):
        """B aircraft-decisions (B // A joint steps). rl=False: the actor follows the teacher KL only, the critics still learn."""
        draw = lambda logp: torch.distributions.Categorical(logits=logp).sample()
        obs, nobs, f = self.buf.sample(B // self.A); sh = f["act"].shape; m = f["alive"]; w = m.float(); nw = w.sum().clamp_min(1)
        logp = F.log_softmax(self.model.logits(obs), 1).view(*sh, -1)
        lw = (m & f["label"]).float()
        p_t = torch.where(lw[..., None] > 0, self.teacher_probs(f["table"].flatten(0, 1)).view(*sh, -1), torch.zeros_like(logp))
        kl = ((p_t * (torch.log(p_t + 1e-8) - logp)).sum(-1) * lw).sum() / lw.sum().clamp_min(1)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            done = f["done"]; na = m & (done < 0.5)
            nlogp = F.log_softmax(self.model.logits(nobs), 1).view(*sh, -1); nact = draw(nlogp)
            qn = torch.minimum(*[c(nobs, f["next_state"], nact, na) for c in self.c_targ])
            v = (nlogp.exp() * (qn - alpha * nlogp)).sum(-1)
            r = f["rew"] * w
            r = r + self.team * (r.sum(1, keepdim=True) - r) / (w.sum(1, keepdim=True) - w).clamp_min(1)  # others' mean reward
            y = r + self.gamma * (1 - done) * v
        lq = sum((((c(obs, f["state"], f["act"], m).gather(-1, f["act"][..., None])[..., 0] - y) ** 2) * w).sum() / nw
                 for c in self.critics)
        self.opt_c.zero_grad(set_to_none=True); lq.backward(); self.opt_c.step()
        loss = kl_weight * kl
        if self.demo is not None:
            loss = loss + self.demo_w * self.keep_loss()
        if rl:
            with torch.no_grad():
                a = draw(logp); q = torch.minimum(*[c(obs, f["state"], a, m) for c in self.critics])
            loss = loss + ((logp.exp() * (alpha * logp - q)).sum(-1) * w).sum() / nw
        self.opt_pi.zero_grad(set_to_none=True); loss.backward(); self.opt_pi.step()
        ent = -((logp.exp() * logp).sum(-1) * w).sum().detach() / nw
        if rl:
            la = -(self.log_alpha * (self.target_entropy - ent))
            self.opt_alpha.zero_grad(set_to_none=True); la.backward(); self.opt_alpha.step()
        with torch.no_grad():
            for t, s in zip(self.c_targ.parameters(), self.critics.parameters()):
                t.lerp_(s, self.polyak)
        return dict(kl=float(kl.detach()), q=float((y * w).sum() / nw), lq=float(lq.detach()), alpha=float(alpha), ent=float(ent))

    def save(self, path, meta):
        torch.save({"model": self.model.state_dict(), "meta": meta, "critics": self.critics.state_dict()}, path)
