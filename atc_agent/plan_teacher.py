"""Joint-plan teacher for multi-agent RL distillation.

On the scenarios that have a plan set flown clean on BlueSky (scripts/ma_joint_plan.py, one plan per aircraft from the
spawn, or scripts/ma_receding.py, a sequence of re-plans), each aircraft is labelled with that plan's controller
evaluated at the student's own state: pursue the plan's route around the restricted areas, with its parallel-offset or
speed window, snapped to the 63 candidates. A plan entry adopted at decision n is routed from wherever the student is
at decision n, so the label stays a closed-loop controller after the student leaves the planned track. Every other
scenario is labelled by a frozen reference network (CheckpointTeacher semantics), so the flights it already flies
clean are anchored where they are.

Labels are returned in the trainer's cost-table form: softmax(-table / tau) is the teacher's distribution. For a plan
label the cost grows by one per heading step and per speed step away from the plan's candidate.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .evaluation import scenario_id


class PlanTeacher:
    def __init__(self, sim, plans, scenarios, ref_path, tau, device="cuda", tracks=None, gate_nm=1.0, ref2_path=None):
        """plans: {episode: {aircraft: [[decision, spec], ...]}} for the scenarios in `scenarios` (indexed by episode)."""
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from planner_bench_ma import Geometry
        from .student import StudentPolicy
        self.Geometry = Geometry
        self.sim = sim; self.dev = torch.device(device); self.tau = float(tau)
        self.ref = StudentPolicy(ref_path, device=device).model.eval()
        # optional second frozen network: labels the episodes in `scenarios`, the first one labels all others
        self.ref2 = StudentPolicy(ref2_path, device=device).model.eval() if ref2_path else None
        self.ref2_ids = {scenario_id(s) for s in scenarios} if ref2_path else set()
        self.offsets = self.ref.offsets.to(self.dev); self.speeds = tuple(float(s) for s in self.ref.speeds.tolist())
        self.K, self.S = self.ref.K, self.ref.S; self.OFFS = self.offsets.cpu().numpy()
        self.plans = {scenario_id(scenarios[int(e)]): {int(k): sorted(v, key=lambda q: q[0]) for k, v in p.items()} for e, p in plans.items()}
        self.geo = {}
        # gating: a group is labelled by its plan only while every aircraft in it is within gate_nm of where the plan
        # put it (the teacher's own replica track): off the planned tracks the plans no longer keep separation
        self.tracks = {scenario_id(scenarios[int(e)]): tracks[str(e)] for e in plans if tracks is not None and str(e) in tracks.files} if tracks is not None else None
        self.gate = float(gate_nm)
        self._ptr = [None] * sim.N; self._entry = [-1] * sim.N; self._pur = [None] * sim.N; self._t0 = [0] * sim.N
        self.prev_a = torch.zeros(sim.N, dtype=torch.long, device=self.dev); self.prev_s = torch.zeros_like(self.prev_a)
        self.n_plan_slots = 0

    def _plan_actions(self):
        """(slots, candidate index) of the alive slots whose scenario has a plan."""
        from planner_bench_ma import Pursuit, heading_off
        sim = self.sim; A = sim.A
        alive = sim.alive.cpu().numpy(); t = sim.t.cpu().numpy(); x = sim.x.cpu().numpy(); y = sim.y.cpu().numpy()
        gb = sim._goal_bearing_dist()[0].cpu().numpy(); goal = sim.goal.cpu().numpy() if hasattr(sim, "goal") else None
        slots, idx = [], []
        for g in range(sim.G):
            s = sim.scen_group[g]
            if s is None:
                continue
            sid = scenario_id(s); P = self.plans.get(sid)
            if P is not None and self.tracks is not None:
                tr = self.tracks.get(sid); n = int(round(t[g * A:(g + 1) * A].max() / 10.0))   # parked aircraft stop their clock
                ok = tr is not None
                for k in range(A):
                    e = g * A + k
                    if ok and alive[e]:
                        q = tr[k, n] if n < tr.shape[1] else (np.nan, np.nan)
                        ok = bool(np.isfinite(q[0])) and float(np.hypot(x[e] - q[0], y[e] - q[1])) <= self.gate
                if not ok:
                    P = None
            for k in range(A):
                e = g * A + k
                if self._ptr[e] is not s:                   # a new episode in this slot
                    self._ptr[e] = s; self._entry[e] = -1; self._pur[e] = None
                if P is None or not alive[e] or k not in P:
                    continue
                n = int(round(t[e] / 10.0)); seq = P[k]
                j = max(i for i in range(len(seq)) if seq[i][0] <= n) if seq[0][0] <= n else 0
                spec = seq[j][1]
                if j != self._entry[e] or self._pur[e] is None:
                    if sid not in self.geo:
                        self.geo[sid] = self.Geometry(s)
                    geo = self.geo[sid]
                    from .geometry import latlon_to_nm
                    gxy = np.array(latlon_to_nm(geo.c, *s.agents[k].goal), float); p0 = np.array([x[e], y[e]], float)
                    _, r = geo.route(p0, gxy, float(spec["route_c"]))
                    self._pur[e] = Pursuit(np.vstack([r if r is not None else np.array([p0, gxy]), gxy[None]]), L=float(spec["route_L"]))
                    self._entry[e] = j; self._t0[e] = seq[j][0]
                pu = self._pur[e]; ls = n - self._t0[e]
                tx, ty = pu.target(x[e], y[e])
                if "lat" in spec and spec["lat"][0] <= ls < spec["lat"][0] + spec["lat"][1]:
                    q = float(np.clip(pu.s + pu.L, 0, pu.cum[-1])); si_ = min(int(np.searchsorted(pu.cum, q, side="right")) - 1, len(pu.len) - 1)
                    dv = pu.p[si_ + 1] - pu.p[si_]; dsh = float(spec["lat"][2]) / max(pu.len[si_], 1e-9)
                    tx, ty = tx - dsh * dv[1], ty + dsh * dv[0]
                off = heading_off(tx, ty, x[e], y[e], gb[e])
                si = int(spec["spd"][2]) if "spd" in spec and spec["spd"][0] <= ls < spec["spd"][0] + spec["spd"][1] else 2
                slots.append(e); idx.append(int(np.argmin(np.abs(self.OFFS - np.clip(off, -150, 150)))) * self.S + si)
        return slots, idx

    @torch.no_grad()
    def cost_table(self):
        obs = self.sim.observe()
        out = -self.tau * F.log_softmax(self.ref.logits(obs), dim=1)
        if self.ref2 is not None:
            known = torch.tensor([s is not None and scenario_id(s) in self.ref2_ids for s in self.sim.scen_group], device=self.dev).repeat_interleave(self.sim.A)
            out = torch.where(known[:, None], -self.tau * F.log_softmax(self.ref2.logits(obs), dim=1), out)
        slots, idx = self._plan_actions(); self.n_plan_slots = len(slots)
        if slots:
            sl = torch.as_tensor(slots, device=self.dev); ix = torch.as_tensor(idx, device=self.dev)
            ko = torch.arange(self.K, device=self.dev); ks = torch.arange(self.S, device=self.dev)
            c = (ko[None, :, None] - (ix // self.S)[:, None, None]).abs() + (ks[None, None, :] - (ix % self.S)[:, None, None]).abs()
            out[sl] = c.reshape(len(slots), -1).float()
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
        for e in (idx.tolist() if torch.is_tensor(idx) else idx):
            self._ptr[int(e)] = None
