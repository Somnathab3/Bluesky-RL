"""Static grids for the multi-agent GPU planner: per scenario the obstacle and sector clearance (0.5 NM), and
per (scenario, agent) the shortest-path cost-to-go field to that agent's goal (1.0 NM cells, since ten
fields per scenario must fit on the GPU).

    python scripts/build_ma_cache.py --out runs/cache/planner_grids_ma42.pt
Writes: static (S, 2, NX, NY) fp16 [obs, sec] + origin_static (S, 2) + cell_static,
        ctg (S*A, NXc, NYc) fp16 + origin_ctg (S*A, 2) + cell_ctg, ids (scenario ids), n_agents.
"""
import argparse, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, torch
from atc_agent.geometry import HazardField, Polygon2D, latlon_to_nm
from atc_agent.planner import DistanceField, StaticClearanceGrid
from atc_agent.evaluation import scenario_id

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_ma import materialize_ma
    p = argparse.ArgumentParser(); p.add_argument("--out", default="runs/cache/planner_grids_ma42.pt"); p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--ctg-cell", type=float, default=1.0)
    p.add_argument("--inflate", type=float, default=0.5, help="obstacle inflation of the cost-to-go field (NM); 0.2 = the planner clearance floor")
    p.add_argument("--sector-margin", type=float, default=0.5, help="sector-edge margin of the cost-to-go field (NM)")
    p.add_argument("--clear-weight", type=float, default=0.0, help="clearance weighting (route features: ObsConfig.path_clear_weight)")
    a = p.parse_args()
    sc = materialize_ma(a.n, a.seed); A = len(sc[0].agents)
    stat, ctgs, o_s, o_c = [], [], [], []
    nx = ny = nxc = nyc = 0; t0 = time.time()
    for k, s in enumerate(sc):
        c = np.asarray(s.center, float)
        hz = HazardField(c, [Polygon2D.from_latlon(c, o.vertices) for o in s.obstacles], Polygon2D.from_latlon(c, s.sector), 5.0)
        g = StaticClearanceGrid(hz, cell_nm=0.5, pad_nm=6.0)
        stat.append(np.stack([g.obs, g.sec])); o_s.append((g.x0, g.y0)); nx = max(nx, g.nx); ny = max(ny, g.ny)
        for ag in s.agents:
            gx, gy = latlon_to_nm(c, *ag.goal)
            df = DistanceField(hz, (float(gx), float(gy)), cell_nm=a.ctg_cell, inflate_nm=a.inflate, sector_margin_nm=a.sector_margin,
                               clear_weight=a.clear_weight, clear_sigma_nm=2.0)
            ctgs.append(df.dist); o_c.append((df.x0, df.y0)); nxc = max(nxc, df.nx); nyc = max(nyc, df.ny)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{a.n}  {time.time() - t0:.0f}s", flush=True)

    def pad(arrs, nX, nY, ch=None):
        out = torch.empty(len(arrs), *( (ch, nX, nY) if ch else (nX, nY) ), dtype=torch.float16)
        for i, g in enumerate(arrs):
            g = torch.from_numpy(np.nan_to_num(np.asarray(g, dtype=np.float32), posinf=1e4, neginf=-1e4)).to(torch.float16)
            if ch:
                a_, b_ = g.shape[1], g.shape[2]; out[i, :, :a_, :b_] = g
                out[i, :, a_:, :b_] = g[:, a_ - 1:a_, :]; out[i, :, :a_, b_:] = g[:, :, b_ - 1:b_]; out[i, :, a_:, b_:] = g[:, a_ - 1:a_, b_ - 1:b_]
            else:
                a_, b_ = g.shape; out[i, :a_, :b_] = g
                out[i, a_:, :b_] = g[a_ - 1:a_, :]; out[i, :a_, b_:] = g[:, b_ - 1:b_]; out[i, a_:, b_:] = g[a_ - 1:a_, b_ - 1:b_]
        return out

    static = pad(stat, nx, ny, ch=2); ctg = pad(ctgs, nxc, nyc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(static=static, origin_static=torch.tensor(o_s), cell_static=0.5, ctg=ctg, origin_ctg=torch.tensor(o_c), cell_ctg=a.ctg_cell,
                    ids=[scenario_id(s) for s in sc], n_agents=A), a.out)
    print(f"saved {a.out}: static {tuple(static.shape)} ({static.numel() * 2 / 1e6:.0f} MB), ctg {tuple(ctg.shape)} ({ctg.numel() * 2 / 1e6:.0f} MB)", flush=True)
