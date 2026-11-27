"""Portfolio teacher: several GPU planner configurations, each environment labelled by the configuration
assigned to its scenario (the one measured clean on it). The teacher is training-time only, so a per-scenario
choice is legitimate; it turns the union of the configurations' clean sets into one label source.
"""
from __future__ import annotations

import numpy as np
import torch


class PortfolioPlanner:
    def __init__(self, planners, assign):
        """planners: list of FastPlanner on the same sim; assign: int array, official scenario index -> planner."""
        self.planners = planners
        self.p0 = planners[0]
        self.assign = torch.as_tensor(np.asarray(assign), dtype=torch.long, device=self.p0.dev)
        self.offsets = self.p0.offsets; self.speeds = self.p0.speeds; self.K = self.p0.K; self.S = self.p0.S; self.P = self.p0.P
        self.sim = self.p0.sim

    def _groups(self):
        sidx = self.p0._scenario_indices()
        cfg = self.assign[sidx.clamp_min(0)]
        return [torch.nonzero(cfg == k).flatten() for k in range(len(self.planners))]

    @torch.no_grad()
    def cost_table(self):
        N = self.sim.N
        out = torch.full((N, self.K, self.S), float("inf"), device=self.p0.dev)
        for k, idx in enumerate(self._groups()):
            if idx.numel():
                pl = self.planners[k]
                if k:
                    pl._scenario_indices()
                t = pl.cost_table(env_idx=idx)
                out[idx] = t[idx]
        return out

    @torch.no_grad()
    def act(self):
        tbl = self.cost_table()
        flat = tbl.reshape(self.sim.N, -1).argmin(dim=1)
        a_idx = flat // self.S; s_idx = flat % self.S
        for pl in self.planners:
            pl.prev_a = a_idx; pl.prev_s = s_idx
        off = self.offsets[a_idx]
        frac = torch.clamp(off / self.sim.ac.residual_deg, -1.0, 1.0)
        a_hdg = torch.sign(frac) * frac.abs() ** (1.0 / self.sim.ac.residual_exponent)
        spd = torch.tensor(self.speeds, device=self.p0.dev)[s_idx]
        return torch.stack([a_hdg, spd], dim=1), tbl

    def reset_envs(self, idx):
        for pl in self.planners:
            pl.reset_envs(idx)
