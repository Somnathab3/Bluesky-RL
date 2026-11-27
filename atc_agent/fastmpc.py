"""The MPC teacher batched over FastSim environments (same cost as atc_agent.mpc.MPCController)."""

from __future__ import annotations

import numpy as np
import torch

from .fastsim import FastSim, _wrap180, INTRUSION_NM, TAS_OVER_CAS


class FastMPC:
    def __init__(self, sim: FastSim, offsets_deg=None, speeds=(-1.0, 0.0, 1.0), windows=None,
                 w_violation=100.0, w_margin=4.0, w_goal=1.0, w_commit=1.5, w_speed=0.15, buffers_nm=(1.5, 1.5, 2.0)):
        self.sim = sim
        self.offsets = torch.tensor(offsets_deg if offsets_deg is not None else np.arange(-150.0, 150.1, 15.0),
                                    dtype=torch.float32, device=sim.dev)
        self.speeds = tuple(speeds)
        self.windows = windows or ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, 90.0))
        self.dt = sim.fan_dt
        self.T = int(round(max(b for _, b in self.windows) / self.dt))
        times = (torch.arange(self.T, device=sim.dev) + 1) * self.dt
        self.masks = [((times > a) & (times <= b)) for a, b in self.windows]
        self.wweight = torch.linspace(5.0, 1.0, len(self.windows), device=sim.dev)
        self.w_violation, self.w_margin, self.w_goal, self.w_commit, self.w_speed = w_violation, w_margin, w_goal, w_commit, w_speed
        self.buffers = buffers_nm
        self.prev_offset = torch.zeros(sim.N, device=sim.dev)

    def _speed_ms(self, s):
        ac = self.sim.ac
        return ac.v_nominal_ms + s * ((ac.v_max_ms - ac.v_nominal_ms) if s >= 0 else (ac.v_nominal_ms - ac.v_min_ms))

    def act(self):
        """Teacher action (N, 2) for the current simulator state. One batched fan pass over all
        offset x speed candidates (speed enters the projection through TAS)."""
        sim = self.sim
        gb, _ = sim._goal_bearing_dist()
        K = self.offsets.shape[0]; S = len(self.speeds)
        targets = ((gb[:, None] + self.offsets[None, :]) % 360.0).repeat(1, S)                 # (N, K*S)
        tracks = sim.intruder_tracks(self.T, self.dt)
        tas_s = torch.tensor([self._speed_ms(s) * TAS_OVER_CAS for s in self.speeds], device=sim.dev)
        # project per speed (TAS differs per candidate block), then score all blocks together
        xs_list, ys_list = [], []
        for si in range(S):
            tas = torch.full((sim.N,), float(tas_s[si]), device=sim.dev)
            xs, ys = sim.project(targets[:, :K], tas, self.T, self.dt)
            xs_list.append(xs); ys_list.append(ys)
        xs = torch.cat(xs_list, 1); ys = torch.cat(ys_list, 1)                                    # (N, K*S, T)
        obs_c, sec_c, traf_c = sim.fan_clearances(xs, ys, tracks)
        cost = torch.zeros(sim.N, K * S, device=sim.dev)
        for c, buf in zip((obs_c, sec_c, traf_c), self.buffers):
            win = torch.stack([c[:, :, m].amin(2) for m in self.masks], 2)
            cost += self.w_violation * ((win < 0.0).float() * self.wweight).sum(2)
            cost += self.w_margin * (torch.clamp(1.0 - win / buf, 0.0, 1.0) * self.wweight / self.wweight.sum()).sum(2)
        gx, gy = sim.goal[:, 0], sim.goal[:, 1]
        cost += self.w_goal * torch.hypot(xs[:, :, -1] - gx[:, None], ys[:, :, -1] - gy[:, None]) / 10.0
        offs = self.offsets.repeat(S)                                                              # (K*S,)
        spds = torch.tensor(self.speeds, device=sim.dev).repeat_interleave(K)                     # (K*S,)
        rev = (torch.sign(offs)[None, :] != torch.sign(self.prev_offset)[:, None]) & (offs.abs()[None, :] > 20) & (self.prev_offset.abs()[:, None] > 20)
        cost += self.w_commit * rev.float() + self.w_speed * spds.abs()[None, :]
        k = cost.argmin(dim=1)
        best_off = offs[k]; best_spd = spds[k]
        self.prev_offset = best_off
        frac = torch.clamp(best_off / sim.ac.residual_deg, -1.0, 1.0)
        a_hdg = torch.sign(frac) * frac.abs() ** (1.0 / sim.ac.residual_exponent)
        return torch.stack([a_hdg, best_spd], dim=1)

    def reset_envs(self, idx):
        self.prev_offset[idx] = 0.0
