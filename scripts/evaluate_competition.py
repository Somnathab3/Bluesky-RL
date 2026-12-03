"""Official reporting protocol for this entry: the first 1000 episodes of seed 42.

    python -m scripts.evaluate_competition --env sa            # single agent
    python -m scripts.evaluate_competition --env ma            # multi agent (the shared multi-agent network)

Seed 42 is set on the first reset only and the RNG stream then continues, exactly as the organisers'
harness does, so the 1000 scenarios are the official sequence (each row carries the scenario
fingerprint, as in the official evaluation script). Doomed scenarios are kept. The policy is our RL
network run on CPU in float32 with argmax over its 63 candidates; no planner or search is used.

Writes a per-episode CSV (default results/official_<env>_seed42.csv) and prints the metrics table.
Set the network with --model (default: models/sa_final.pt for sa, models/ma_final.pt for ma).
Use --seed N to run the same protocol on another scenario stream (default 42, the official one):

    python -m scripts.evaluate_competition --env ma --seed 510511 --episodes 1000

For many seeds, scripts/evaluate_seeds.py flies the same protocol in parallel workers.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

SEED = 42
N_EPISODES = 1000
DEFAULT_MODELS = {"sa": "models/sa_final.pt", "ma": "models/ma_final.pt"}   # the submitted network per track


def _clean(r):
    return r["waypoint_reached"] > 0.5 and r["intrusion_events"] == 0 and r["restricted_area_events"] == 0 \
        and r["sector_exit_events"] == 0


def summarise(rows):
    keys = ["waypoint_reached", "intrusion_events", "intrusion_time", "restricted_area_events",
            "time_in_restricted_area", "sector_exit_events", "time_outside_sector", "flight_time"]
    out = {"flights": len(rows), "clean_pct": round(100 * float(np.mean([_clean(r) for r in rows])), 2)}
    for k in keys:
        out[k] = round(float(np.mean([r[k] for r in rows])), 4)
    out["goal_completion_pct"] = round(100 * out.pop("waypoint_reached"), 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["sa", "ma"], default="sa")
    p.add_argument("--model", default=None, help="default: models/sa_final.pt for --env sa, models/ma_final.pt for --env ma")
    p.add_argument("--episodes", type=int, default=N_EPISODES)
    p.add_argument("--seed", type=int, default=SEED, help="scenario seed, set on the first reset only (official: 42)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    a.model = a.model or DEFAULT_MODELS[a.env]
    os.environ["ATC_MODEL"] = a.model                      # read by the evaluation runner's edit block
    from scripts import evaluate_official as lb
    lb._MODEL = a.model
    lb.SEED = a.seed                                       # the runner seeds its first reset with this
    act = lb.load_policy(a.env)
    t0 = time.time()
    rows = (lb.run_single_agent if a.env == "sa" else lb.run_multi_agent)(a.episodes, act)
    out = a.out or f"results/official_{a.env}_seed{a.seed}.csv"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    import csv
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "agent_id", "scenario_hash"] + lb.METRIC_KEYS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    s = summarise(rows)
    s.update(model=a.model, env=a.env, episodes=a.episodes, seed=a.seed, wall_time_s=round(time.time() - t0))
    print(json.dumps(s, indent=2))
    with open(os.path.splitext(out)[0] + ".summary.json", "w") as f:
        json.dump(s, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
