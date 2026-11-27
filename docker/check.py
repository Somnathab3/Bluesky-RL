"""Quick reproducibility check inside the container: fly the first official seed-42 episodes with the submitted networks
and compare every metric with the submitted result files. Exits with status 1 on any difference.

    python docker/check.py [--sa 5] [--ma 2]
"""
import argparse, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pandas as pd

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--sa", type=int, default=5); p.add_argument("--ma", type=int, default=2)
    a = p.parse_args()
    from scripts import evaluate_official as ev
    keys = [k for k in ev.METRIC_KEYS if k != "total_reward"]                  # total_reward is not a scored metric
    ok = True
    for kind, n, run in (("sa", a.sa, ev.run_single_agent), ("ma", a.ma, ev.run_multi_agent)):
        if n <= 0:
            continue
        got = pd.DataFrame(run(n, ev.load_policy(kind)))
        ref = pd.read_csv(ROOT / f"results/official_{kind}_seed42.csv")
        m = got.merge(ref[ref.episode < n], on=["episode", "agent_id"], suffixes=("", "_ref"))
        same = all((m[k].astype(float).round(6) == m[k + "_ref"].astype(float).round(6)).all() for k in keys)
        same = same and len(m) == len(got) == (n if kind == "sa" else 10 * n) and (m.scenario_hash == m.scenario_hash_ref).all()
        print(f"{kind.upper()}: {len(m)} flights of {n} official episode(s): "
              + ("identical to the submitted file" if same else "DIFFERENT from the submitted file"), flush=True)
        ok &= bool(same)
    sys.exit(0 if ok else 1)
