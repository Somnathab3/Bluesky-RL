"""Per-scenario checkpoint teacher for self-distillation (Route 1).

Every achievable official scenario has been flown clean on BlueSky by at least one saved student checkpoint
(union of the evaluated checkpoints = 892). This teacher labels each environment with the output distribution
of the checkpoint assigned to its scenario. The label is returned in the trainer's cost-table form,
table = -tau * log_softmax(logits), so that softmax(-table / tau) is exactly that checkpoint's policy.
Labels are network forward passes, so they cost almost nothing next to the planner.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .evaluation import scenario_id


class CheckpointTeacher:
    def __init__(self, sim, ckpt_paths, assign, scenario_ids, tau, device="cuda"):
        from .student import StudentPolicy
        self.sim = sim; self.dev = torch.device(device); self.tau = float(tau)
        self.models = [StudentPolicy(p, device=device).model.eval() for p in ckpt_paths]
        self.assign = torch.as_tensor(np.asarray(assign), dtype=torch.long, device=self.dev)
        self.id_to_idx = {sid: k for k, sid in enumerate(scenario_ids)}
        m0 = self.models[0]
        self.offsets = m0.offsets.to(self.dev); self.speeds = tuple(float(s) for s in m0.speeds.tolist())
        self.K, self.S = m0.K, m0.S; self.P = len(ckpt_paths)
        self._idx = torch.full((sim.N,), -1, dtype=torch.long, device=self.dev); self._ptr = [None] * sim.N
        self.prev_a = torch.zeros(sim.N, dtype=torch.long, device=self.dev); self.prev_s = torch.zeros_like(self.prev_a)

    def _scenario_indices(self):
        if len(self.models) == 1:                           # one anchor network: labels every scenario, also ones outside the list
            return self._idx.clamp_min(0)
        for i in range(self.sim.N):
            s = self.sim.scen[i]
            if s is not None and self._ptr[i] is not s:
                self._ptr[i] = s; self._idx[i] = self.id_to_idx[scenario_id(s)]
        return self._idx

    @torch.no_grad()
    def cost_table(self):
        obs = self.sim.observe()
        cfg = self.assign[self._scenario_indices().clamp_min(0)]
        out = torch.zeros(self.sim.N, self.K * self.S, device=self.dev)
        for k, m in enumerate(self.models):
            idx = torch.nonzero(cfg == k).flatten()
            if idx.numel():
                o = {key: v[idx] for key, v in obs.items()}
                out[idx] = -self.tau * F.log_softmax(m.logits(o), dim=1)
        return out.reshape(self.sim.N, self.K, self.S)

    @torch.no_grad()
    def act(self):
        tbl = self.cost_table()
        flat = tbl.reshape(self.sim.N, -1).argmin(dim=1)
        a_idx = flat // self.S; s_idx = flat % self.S
        off = self.offsets[a_idx]
        frac = torch.clamp(off / self.sim.ac.residual_deg, -1.0, 1.0)
        a_hdg = torch.sign(frac) * frac.abs() ** (1.0 / self.sim.ac.residual_exponent)
        spd = torch.tensor(self.speeds, device=self.dev)[s_idx]
        return torch.stack([a_hdg, spd], dim=1), tbl

    def reset_envs(self, idx):
        pass
