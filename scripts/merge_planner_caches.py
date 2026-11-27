"""Merge planner grid caches (different rasters) into one file: pads to the largest raster.

    python scripts/merge_planner_caches.py runs/cache/planner_grids_seed42.pt runs/cache/planner_grids_mixed.pt --out runs/cache/planner_grids_all.pt
"""
import argparse, torch
p = argparse.ArgumentParser(); p.add_argument("caches", nargs="+"); p.add_argument("--out", required=True)
a = p.parse_args()
cs = [torch.load(c) for c in a.caches]
cell = cs[0]["cell"]; assert all(abs(c["cell"] - cell) < 1e-9 for c in cs)
nx = max(c["grids"].shape[2] for c in cs); ny = max(c["grids"].shape[3] for c in cs)
grids, origin, ids = [], [], []
for c in cs:
    g = c["grids"]; S, _, a_, b_ = g.shape
    out = torch.empty(S, 3, nx, ny, dtype=g.dtype)
    out[:, :, :a_, :b_] = g
    out[:, :, a_:, :b_] = g[:, :, a_ - 1:a_, :]; out[:, :, :a_, b_:] = g[:, :, :, b_ - 1:b_]; out[:, :, a_:, b_:] = g[:, :, a_ - 1:a_, b_ - 1:b_]
    grids.append(out); origin.append(c["origin"]); ids += list(c["ids"])
torch.save(dict(grids=torch.cat(grids), origin=torch.cat(origin), cell=cell, ids=ids), a.out)
print(f"merged {len(ids)} scenarios, raster {nx}x{ny}, {sum(g.numel() for g in grids) * 2 / 1e6:.0f} MB -> {a.out}")
