"""Evaluate the candidate-scoring student checkpoint on pinned scenarios.

    python scripts/evaluate_student.py --model runs/x.pt --seed 42 --episodes 1000 --workers 6 --mode official

Not a submission candidate (see atc_agent/mpc.py). Writes episodes.csv,
manifest.json and summary.json under --out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atc_agent.evaluation import evaluate, save_result, summarize
from atc_agent.student import StudentPolicy, EnsemblePolicy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2042)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--mode", default="dev", help="'official' is required for seed 42")
    p.add_argument("--out", default=None)
    p.add_argument("--model", required=True, nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--params", type=json.loads, default={},
                   help="LatticePlanner kwargs as JSON, e.g. {\"w_goal\": 2.0}")
    a = p.parse_args()
    out = a.out or f"runs/student_seed{a.seed}_{a.episodes}"
    t0 = time.time()
    df, manifest = evaluate((EnsemblePolicy(a.model, device=a.device) if len(a.model) > 1 else StudentPolicy(a.model[0], device=a.device)), a.episodes, a.seed, n_workers=a.workers, mode=a.mode)
    summary = summarize(df, manifest)
    summary["wall_time_s"] = round(time.time() - t0)
    summary["params"] = a.params
    save_result(out, df, manifest, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
