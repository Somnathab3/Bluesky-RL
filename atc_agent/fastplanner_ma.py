"""Multi-agent GPU teacher: the lattice planner per aircraft in FastSimMA.

Static obstacle / sector clearance comes from the scenario's grids, the cost-to-go from that aircraft's own
goal field (scripts/build_ma_cache.py), and the traffic channel from the live siblings, forecast along their
current heading for the plan horizon (no routes exist in multi-agent). Every aircraft plans independently;
mirrored manoeuvres are left to the student's training to resolve, since 291 of the 404 feasible restricted
failures of the zero-shot policy involved no traffic at all (runs/ma_diag).
"""

from __future__ import annotations

import os

import torch

from .evaluation import scenario_id
from .fastplanner import FastPlanner


class FastPlannerMA(FastPlanner):
    def __init__(self, sim, cache_path, priority=True, **kw):
        self.priority = bool(priority)
        c = torch.load(cache_path) if isinstance(cache_path, (str, os.PathLike)) else cache_path   # a dict can be shared between planners
        dummy = dict(grids=torch.zeros(1, 3, 2, 2, dtype=torch.float16), origin=torch.zeros(1, 2), cell=1.0, ids=["_"])
        super().__init__(sim, dummy, **kw)
        dev = sim.dev
        self.static = c["static"].to(dev); self.o_static = c["origin_static"].to(dev).float(); self.c_static = float(c["cell_static"])
        self.ctg = c["ctg"].to(dev); self.o_ctg = c["origin_ctg"].to(dev).float(); self.c_ctg = float(c["cell_ctg"])
        self.SX, self.SY = self.static.shape[2], self.static.shape[3]
        self.CX, self.CY = self.ctg.shape[1], self.ctg.shape[2]
        self.A = int(c["n_agents"]); assert self.A == sim.A
        self.ma_id_to_idx = {sid: k for k, sid in enumerate(c["ids"])}
        self._grp_ptr = [None] * sim.G

    def _scenario_indices(self):
        """Per slot: scenario_index * A + agent (static grids use // A, cost-to-go uses the full code)."""
        sim = self.sim
        for g in range(sim.G):
            s = sim.scen_group[g]
            if s is not None and self._grp_ptr[g] is not s:
                self._grp_ptr[g] = s
                k = self.ma_id_to_idx[scenario_id(s)]
                for a in range(self.A):
                    self._scen_idx[g * self.A + a] = k * self.A + a
        return self._scen_idx

    def _bilinear(self, flat, nX, nY, ox, oy, cell, x, y):
        n = flat.shape[0]
        fx = ((x - ox[:, None]) / cell).clamp(0, nX - 1.001); fy = ((y - oy[:, None]) / cell).clamp(0, nY - 1.001)
        i0 = fx.floor().long(); j0 = fy.floor().long(); u = fx - i0.float(); v = fy - j0.float()
        def at(i, j):
            return flat.gather(1, (i * nY + j).reshape(n, -1)).reshape(x.shape)
        return (1 - u) * (1 - v) * at(i0, j0) + u * (1 - v) * at(i0 + 1, j0) + (1 - u) * v * at(i0, j0 + 1) + u * v * at(i0 + 1, j0 + 1)

    def _lookup(self, sidx, ch, x, y):
        if ch < 2:
            k = sidx // self.A
            flat = self.static[k, ch].reshape(k.shape[0], -1).float()
            return self._bilinear(flat, self.SX, self.SY, self.o_static[k, 0], self.o_static[k, 1], self.c_static, x, y)
        flat = self.ctg[sidx].reshape(sidx.shape[0], -1).float()
        return self._bilinear(flat, self.CX, self.CY, self.o_ctg[sidx, 0], self.o_ctg[sidx, 1], self.c_ctg, x, y)

    @torch.no_grad()
    def cost_table(self, tracks_override=None, export_best=False, env_idx=None):
        """Prioritised planning: pass 1 plans every aircraft against straight-line forecasts of the others and
        keeps each one's best plan; pass 2 replans every aircraft against the pass-1 plans of the
        higher-priority (lower-index) aircraft, keeping straight lines for the lower-priority ones. Two aircraft
        in conflict therefore stop making the same mirrored choice (75 of the 144 avoidable failures of the
        independent planner were intrusions in pairs)."""
        if not self.priority or tracks_override is not None:
            return super().cost_table(tracks_override=tracks_override, export_best=export_best, env_idx=env_idx)
        sim = self.sim; A = self.A; k = A - 1
        if env_idx is not None:
            # plan whole groups: pass 2 reads the pass-1 plans of the siblings
            g = torch.unique(env_idx.to(sim.dev) // A)
            env_idx = (g[:, None] * A + torch.arange(A, device=sim.dev)[None, :]).reshape(-1)
        straight = sim.intruder_tracks(self.T, self.dt)                                   # (N, I, T, 2)
        super().cost_table(tracks_override=straight, export_best=True, env_idx=env_idx)
        planned = self.best_xy                                                            # (N, T, 2)
        e = torch.arange(sim.N, device=sim.dev); a = e % A
        sib = sim.sib                                                                      # (N, A-1) slot of each sibling
        sib_agent = sib % A
        use_plan = (sib_agent < a[:, None])                                                # higher priority
        tr = straight.clone()
        tr[:, :k] = torch.where(use_plan[:, :, None, None], planned[sib], straight[:, :k])
        return super().cost_table(tracks_override=tr, export_best=export_best, env_idx=env_idx)
