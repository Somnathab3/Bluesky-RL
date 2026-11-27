"""Fly the multi-agent GPU teacher on the official MA scenarios in the multi-aircraft replica.

    python scripts/eval_ma_teacher.py --episodes 1000 --groups 100 --horizon 160
    python scripts/eval_ma_teacher.py --episodes 1000 --groups 100 --horizon 160 --goal-time --w-goal 4 --commit-bonus 0.1   # flight-time teacher
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from atc_agent.fastplanner_ma import FastPlannerMA
from atc_agent.fastsim_ma import FastSimMA
from evaluate_ma import materialize_ma, summarize_ma

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=1000); p.add_argument("--groups", type=int, default=100)
    p.add_argument("--horizon", type=float, default=160.0); p.add_argument("--cache", default="runs/cache/planner_grids_ma42.pt")
    p.add_argument("--out", default=None); p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--goal-time", action="store_true", help="time-based goal term (see FastPlanner)")
    p.add_argument("--only", default=None, help="CSV with an episode column: run just those episodes")
    p.add_argument("--w-goal", type=float, default=2.0); p.add_argument("--w-speed", type=float, default=0.15)
    p.add_argument("--commit-bonus", type=float, default=0.4, help="bonus for keeping the previous decision (0.4 = original)")
    a = p.parse_args()
    sc = materialize_ma(a.episodes, 42)
    ep_ids = list(range(a.episodes))
    if a.only:
        import pandas as _pd
        ep_ids = sorted(_pd.read_csv(a.only).episode.unique().tolist()); sc = [sc[e] for e in ep_ids]
    n_eps = len(sc)
    a.groups = min(a.groups, n_eps)
    sim = FastSimMA(a.groups, device="cuda")
    fp = FastPlannerMA(sim, a.cache, horizon_s=a.horizon, env_chunk=a.chunk, goal_time=a.goal_time, w_goal=a.w_goal, w_speed=a.w_speed, commit_bonus=a.commit_bonus)
    sim.set_scenarios(sc)
    A = sim.A; ep_of_group = {}
    KEYS = ("flight_time", "intrusion_events", "intrusion_time", "restricted_area_events", "time_in_restricted_area",
            "sector_exit_events", "time_outside_sector")

    def assign(groups):
        base = sim.ma_cursor
        sim.reset_groups(groups)
        for i, g in enumerate(groups):
            ep_of_group[g] = ep_ids[base + i] if base + i < n_eps else None
        slots = torch.as_tensor([g * A + k for g in groups for k in range(A)], device=sim.dev)
        sim._ctx = sim.compute_context(); sim.reset_reward_state(slots); fp.reset_envs(slots)

    assign(list(range(a.groups)))
    rows = []; t0 = time.time(); steps = 0; done_eps = 0
    while any(v is not None for v in ep_of_group.values()):
        act, _ = fp.act()
        sim.step(act); steps += 1
        fin = [g for g in sim.finished_groups().tolist() if ep_of_group.get(g) is not None]
        if fin:
            for g in fin:
                for r in sim.group_metrics(g):
                    rows.append({"episode": ep_of_group[g], "agent_id": f"KL00{r['agent'] + 1}", "waypoint_reached": float(r["reached"]),
                                 **{k: r[k] for k in KEYS}, "total_reward": 0.0})
            done_eps += len(fin); assign(fin)
        if steps % 50 == 0:
            print(f"  episodes done {done_eps}/{n_eps}  {time.time() - t0:.0f}s", flush=True)
    summary, df = summarize_ma(rows)
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True); df.to_csv(Path(a.out) / "episodes.csv", index=False)
        (Path(a.out) / "summary.json").write_text(json.dumps(summary, indent=1))
