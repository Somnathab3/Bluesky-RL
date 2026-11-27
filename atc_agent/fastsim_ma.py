"""Multi-aircraft GPU replica: FastSim slots grouped per scenario, siblings mirrored as traffic.

A multi-agent scenario (CompetitionZooEnv: A controlled aircraft, 5 restricted areas, no scripted
intruders) occupies A consecutive FastSim slots that share the geometry. After every simulated second the
intruder arrays of each slot are overwritten with the live state of its A-1 siblings, so separation,
observations and rewards see the real traffic. Each sibling's forecast route is [its start, its goal]:
"flies straight to its goal" is the prior until shared-policy roll-outs replace it. An aircraft that reaches
its goal is parked (inactive, removed from the siblings' traffic) and the group resets when all A are done
or the time limit passes, as in the official environment.
"""

from __future__ import annotations

from types import SimpleNamespace

import math
import numpy as np
import torch

from .config import ReplayConfig
from .fastsim import (GOAL_CAPTURE_NM, TIME_LIMIT, TURN, FastSim, _wrap180, step_speed)


def ma_generator(n_agents=10, n_obstacles=5):
    from core.scenario import ScenarioGenerator
    return ScenarioGenerator(n_obstacles=n_obstacles, n_intruders=0, n_agents=n_agents, agent_speed=150.0, center=(52.0, 4.0))


class FastSimMA(FastSim):
    def __init__(self, n_scen, n_agents=10, n_obstacles=5, pool=None, device="cuda", seed=0, sibling_forecast="straight", **kw):
        self.G = int(n_scen); self.A = int(n_agents); self.sibling_forecast = sibling_forecast
        super().__init__(self.G * self.A, n_intruders=self.A - 1, n_obstacles=n_obstacles, scenario_mix=None,
                         replay_cfg=ReplayConfig(enabled=False, skip_doomed=False), device=device, seed=seed, **kw)
        self.ma_gen = ma_generator(self.A, n_obstacles)
        self.ma_pool = list(pool) if pool else None
        self.ma_fixed = None; self.ma_cursor = 0
        e = torch.arange(self.N, device=self.dev)
        g = e // self.A; a = e % self.A
        sib = torch.stack([(g * self.A + ((a + 1 + k) % self.A)) for k in range(self.A - 1)], dim=1)   # (N, A-1)
        self.sib = sib
        self.alive = torch.zeros(self.N, dtype=torch.bool, device=self.dev)     # not yet reached / parked
        self.group_done = torch.zeros(self.G, dtype=torch.bool, device=self.dev)
        self.scen_group = [None] * self.G

    # --------------------------------------------------------- route features
    def attach_path_field(self, cache):
        """Use the multi-agent cost-to-go cache (build_ma_cache.py: ctg (S*A, nX, nY), origin_ctg, cell_ctg, ids) for the
        route observation (ObsConfig.path_fan). Same field and bilinear lookup as the BlueSky side."""
        if "_ctg_flat" not in cache:           # one float copy per cache, shared by every sim attached to it
            cache["_ctg_flat"] = cache["ctg"].to(self.dev).float().reshape(cache["ctg"].shape[0], -1)
        self.path_ctg = cache["_ctg_flat"]     # (S*A, nX*nY), shared
        self.path_nX, self.path_nY = int(cache["ctg"].shape[1]), int(cache["ctg"].shape[2])
        self.path_origin = cache["origin_ctg"].to(self.dev).float(); self.path_cell = float(cache["cell_ctg"])
        self.path_ids = {sid: k for k, sid in enumerate(cache["ids"])}
        self.path_code = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        for g in range(self.G):
            if self.scen_group[g] is not None:
                self._set_path_code(g, self.scen_group[g])

    def _set_path_code(self, g, s):
        from .evaluation import scenario_id
        k = self.path_ids[scenario_id(s)]
        self.path_code[g * self.A: (g + 1) * self.A] = k * self.A + torch.arange(self.A, device=self.dev)

    def _path_features(self, c):
        from .pathfield import features_torch, make_torch_lookup
        code = self.path_code
        look = make_torch_lookup(self.path_ctg, code, self.path_nX, self.path_nY, self.path_origin[code, 0], self.path_origin[code, 1], self.path_cell)
        return features_torch(look, self.x, self.y, c["gb"], c["tas"], c["gd"])

    # --------------------------------------------------------- scenarios
    def set_scenarios(self, scenarios):
        self.ma_fixed = list(scenarios); self.ma_cursor = 0

    def _next_ma_scenario(self):
        if self.ma_fixed is not None:
            if self.ma_cursor >= len(self.ma_fixed):
                return None
            s = self.ma_fixed[self.ma_cursor]; self.ma_cursor += 1; return s
        if self.ma_pool:
            return self.ma_pool[int(self.rng.integers(len(self.ma_pool)))]
        return self.ma_gen.generate(self.rng)

    def _agent_view(self, s, a):
        # the k-th traffic slot of agent a mirrors sibling (a + 1 + k) % A (see self.sib): the forecast routes
        # must be listed in that same order or slot k would carry another aircraft's goal
        others = [s.agents[(a + 1 + k) % self.A] for k in range(self.A - 1)]
        if self.sibling_forecast == "goal":
            routes = [SimpleNamespace(waypoints=[tuple(o.start), tuple(o.goal)], speed=float(o.speed)) for o in others]
        else:   # "straight": no route, so the forecast extrapolates the sibling's current heading, as the BlueSky adapter does
            routes = []
        return SimpleNamespace(center=s.center, agents=[s.agents[a]], obstacles=s.obstacles, sector=s.sector, intruder_routes=routes)

    def reset_groups(self, groups):
        idx_all = []
        for g in groups:
            s = self._next_ma_scenario()
            if s is None:
                self.group_done[g] = True
                continue
            self.scen_group[g] = s
            if getattr(self, "path_ctg", None) is not None:
                self._set_path_code(g, s)
            for a in range(self.A):
                e = g * self.A + a
                self._load(e, self._agent_view(s, a))
                idx_all.append(e)
            self.group_done[g] = False
        if idx_all:
            idx = torch.as_tensor(idx_all, device=self.dev, dtype=torch.long)
            self.alive[idx] = True
            self._sync_siblings()
            self._update_edges_initial(idx_all)

    def reset_envs(self, idx_list):
        """Group semantics: resetting any slot resets its whole group."""
        groups = sorted({int(i) // self.A for i in idx_list})
        self.reset_groups(groups)

    # --------------------------------------------------------- dynamics
    def _sync_siblings(self):
        sib = self.sib; k = self.A - 1          # the intruder arrays may hold more slots than siblings
        self.ix[:, :k] = self.x[sib]; self.iy[:, :k] = self.y[sib]
        self.ilat[:, :k] = self.lat[sib]; self.ilon[:, :k] = self.lon[sib]
        self.ihdg[:, :k] = self.hdg[sib]; self.ileg_dir[:, :k] = self.hdg[sib]
        self.intr_cas[:, :k] = self.cas[sib]
        self.intr_mask[:, :k] = self.alive[sib]; self.intr_mask[:, k:] = False

    def _move_substep(self, active):
        idx = active.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return
        self.cas[idx], tas = step_speed(self.cas[idx], self.tgt_cas[idx])
        ceil = TURN / tas.clamp_min(1.0)
        self.hdg[idx] = (self.hdg[idx] + torch.clamp(_wrap180(self.tgt_hdg[idx] - self.hdg[idx]), -ceil, ceil)) % 360.0
        self.lat[idx], self.lon[idx] = self._geo_step(self.lat[idx], self.lon[idx], self.hdg[idx], tas)
        self.x[idx], self.y[idx] = self._to_nm(self.lat[idx], self.lon[idx], idx)
        self.t[idx] += 1.0
        self._sync_siblings()
        self._metrics_substep(idx, dt=1.0)

    def step(self, actions):
        """One 10 s decision for all slots. Returns (reward, terminated, truncated, alive_before) where
        alive_before marks the slots whose transition is real (parked slots return zeros)."""
        alive_before = self.alive.clone()
        base = self._snapshot()
        self.apply_action(actions)
        for _ in range(self.ac.action_frequency):
            active = self.alive & ~self.reached & (self.t < TIME_LIMIT)
            self._move_substep(active)
            # park aircraft that reached their goal this second (the official env deletes them)
            newly = self.alive & self.reached
            if bool(newly.any()):
                self.alive &= ~newly
                self._sync_siblings()
        terminated = alive_before & self.reached
        # group time limit: every slot of the group truncates together
        t_group = self.t.view(self.G, self.A).amax(1)
        timed_out = (t_group >= TIME_LIMIT)
        truncated = alive_before & ~terminated & timed_out.repeat_interleave(self.A)
        self.alive &= ~truncated
        self._ctx = self.compute_context()
        reward, violated = self.reward(base)
        self.ep_viol |= violated
        reward = torch.where(alive_before, reward, torch.zeros_like(reward))
        done_groups = (~self.alive).view(self.G, self.A).all(1) & ~self.group_done
        self.group_done |= done_groups
        return reward, terminated, truncated, alive_before

    def finished_groups(self):
        return self.group_done.nonzero(as_tuple=True)[0]

    def group_metrics(self, g):
        rows = []
        for a in range(self.A):
            e = g * self.A + a
            rows.append(dict(agent=a, reached=bool(self.reached[e]), flight_time=float(self.t[e]),
                             intrusion_events=float(self.m_intr_ev[e]), intrusion_time=float(self.m_intr_t[e]),
                             restricted_area_events=float(self.m_rest_ev[e]), time_in_restricted_area=float(self.m_rest_t[e]),
                             sector_exit_events=float(self.m_sec_ev[e]), time_outside_sector=float(self.m_sec_t[e])))
        return rows
