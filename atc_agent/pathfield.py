"""Route-level observation features from the shortest-path (cost-to-go) field to the aircraft's goal.

The teacher scores plans with a Dijkstra cost-to-go field over the legally flyable space, so it knows which way
round an obstacle is shorter and which gaps lead somewhere. The student's other inputs (obstacle summaries and a
90 s clearance fan) do not carry that, and every one of the multi-agent student's time-outs had an obstacle across
the straight line to its goal. These 45 numbers give the student the same route information:

    [0:2]   cos, sin of the shortest-path direction relative to the goal bearing (steepest descent of the field,
            searched over 72 headings at PROBE_NM)
    [2]     detour ratio: path length / straight distance - 1, clipped to [0, 3]
    [3:45]  for each of the 21 candidate heading offsets (-150..150 by 15 deg, the action set) and for 60 s and
            120 s of straight flight at the current speed: (field now - field there) / distance flown, in [-1.5, 1.5]
            (1 = all of the flight is progress along the shortest path, < 0 = moving away from the goal)

The field is the one the multi-agent teacher uses (DistanceField, 1 NM cells, 0.5 NM obstacle inflation, 0.5 NM
sector margin), looked up bilinearly in exactly the same way on BlueSky (numpy) and in the replica (torch), so the
features agree between the two. Coordinates are the environment's: x = north, y = east (NM).
"""
from __future__ import annotations

import numpy as np

OFFSETS = np.arange(-150.0, 150.1, 15.0)
HORIZONS_S = (60.0, 120.0)
PROBE_NM = 2.0
DIRS = np.arange(0.0, 360.0, 5.0)
N_FEATURES = 3 + len(OFFSETS) * len(HORIZONS_S)     # 45
FIELD_KW = dict(cell_nm=1.0, inflate_nm=0.5, sector_margin_nm=0.5)
NM2M = 1852.0


def ma_cache_for(obs_cfg):
    """Replica cache holding the route-feature field for this observation config (build_ma_cache.py)."""
    w = float(getattr(obs_cfg, "path_clear_weight", 0.0))
    return "runs/cache/planner_grids_ma42.pt" if w <= 0 else f"runs/cache/planner_grids_ma42_cw{w:g}.pt"


def bilinear_np(grid, x0, y0, cell, x, y):
    nx, ny = grid.shape
    fx = np.clip((np.asarray(x) - x0) / cell, 0, nx - 1.001); fy = np.clip((np.asarray(y) - y0) / cell, 0, ny - 1.001)
    i0 = np.floor(fx).astype(int); j0 = np.floor(fy).astype(int); u = fx - i0; v = fy - j0
    return ((1 - u) * (1 - v) * grid[i0, j0] + u * (1 - v) * grid[i0 + 1, j0] + (1 - u) * v * grid[i0, j0 + 1]
            + u * v * grid[i0 + 1, j0 + 1])


def features_np(grid, x0, y0, cell, x, y, goal_bearing_deg, tas_ms, goal_dist_nm):
    """45 route features for one aircraft (numpy; BlueSky side)."""
    look = lambda px, py: bilinear_np(grid, x0, y0, cell, px, py)
    c0 = float(look(np.array([x]), np.array([y]))[0])
    h = np.radians(DIRS)
    drop = c0 - look(x + PROBE_NM * np.cos(h), y + PROBE_NM * np.sin(h))
    best = DIRS[int(np.argmax(drop))]
    rel = np.radians(((best - goal_bearing_deg + 180.0) % 360.0) - 180.0)
    out = [np.cos(rel), np.sin(rel), np.clip(c0 / max(goal_dist_nm, 1.0) - 1.0, 0.0, 3.0)]
    v_nm_s = max(tas_ms, 1.0) / NM2M
    for t in HORIZONS_S:
        d = v_nm_s * t; hh = np.radians(goal_bearing_deg + OFFSETS)
        prog = (c0 - look(x + d * np.cos(hh), y + d * np.sin(hh))) / d
        out.extend(np.clip(prog, -1.5, 1.5).tolist())
    return np.asarray(out, np.float32)


def make_torch_lookup(flat_all, code, nX, nY, ox, oy, cell):
    """Bilinear field lookup for aircraft i at points (px[i, q], py[i, q]); flat_all: (S, nX*nY) fields shared by all
    aircraft, code: (n,) row of each aircraft's field. Indexes the flat tensor directly (no per-aircraft copy)."""
    base = (code * (nX * nY))[:, None]
    flat = flat_all.reshape(-1)

    def look(px, py):
        fx = ((px - ox[:, None]) / cell).clamp(0, nX - 1.001); fy = ((py - oy[:, None]) / cell).clamp(0, nY - 1.001)
        i0 = fx.floor().long(); j0 = fy.floor().long(); u = fx - i0.float(); v = fy - j0.float()
        at = lambda i, j: flat[base + i * nY + j]
        return (1 - u) * (1 - v) * at(i0, j0) + u * (1 - v) * at(i0 + 1, j0) + (1 - u) * v * at(i0, j0 + 1) + u * v * at(i0 + 1, j0 + 1)
    return look


def features_torch(look, x, y, goal_bearing_deg, tas_ms, goal_dist_nm):
    """Batched route features (torch; replica side); `look` from make_torch_lookup. Same arithmetic as features_np."""
    import torch
    dev = x.device
    c0 = look(x[:, None], y[:, None])[:, 0]
    h = torch.deg2rad(torch.as_tensor(DIRS, dtype=torch.float32, device=dev))[None, :]
    drop = c0[:, None] - look(x[:, None] + PROBE_NM * torch.cos(h), y[:, None] + PROBE_NM * torch.sin(h))
    best = torch.as_tensor(DIRS, dtype=torch.float32, device=dev)[drop.argmax(1)]
    rel = torch.deg2rad(((best - goal_bearing_deg + 180.0) % 360.0) - 180.0)
    parts = [torch.cos(rel)[:, None], torch.sin(rel)[:, None], (c0 / goal_dist_nm.clamp_min(1.0) - 1.0).clamp(0.0, 3.0)[:, None]]
    v = tas_ms.clamp_min(1.0) / NM2M
    offs = torch.as_tensor(OFFSETS, dtype=torch.float32, device=dev)[None, :]
    for t in HORIZONS_S:
        d = (v * t)[:, None]; hh = torch.deg2rad(goal_bearing_deg[:, None] + offs)
        prog = (c0[:, None] - look(x[:, None] + d * torch.cos(hh), y[:, None] + d * torch.sin(hh))) / d
        parts.append(prog.clamp(-1.5, 1.5))
    return torch.cat(parts, dim=1)
