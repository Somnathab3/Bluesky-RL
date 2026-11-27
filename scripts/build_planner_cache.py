"""Build the GPU planner's static grid cache for the official seed-42 scenarios.

    python scripts/build_planner_cache.py --out runs/cache/planner_grids_seed42.pt
"""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atc_agent.evaluation import materialize
from atc_agent.fastplanner import build_grid_cache

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", default="runs/cache/planner_grids_seed42.pt"); p.add_argument("--n", type=int, default=1000); p.add_argument("--inflate", type=float, default=0.5)
    a = p.parse_args()
    sc, _ = materialize(a.n, 42, 10, 5)
    build_grid_cache(sc, a.out, inflate_nm=a.inflate, sector_margin_nm=a.inflate)
