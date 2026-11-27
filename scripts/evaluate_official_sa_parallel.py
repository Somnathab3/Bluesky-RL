"""The official single-agent CSV (python -m scripts.evaluate_competition --env sa) in parallel BlueSky workers.

The official runner seeds the scenario generator on the first reset only, so episode k depends on the k-1 resets
before it and the run is sequential (about 30 min). Here the 1000 seed-42 scenarios are generated up front, each
worker flies its share with the official loop (same environment, policy and final `info`), and the rows are written
with the official writer: episode order, scenario fingerprint, total reward, number formatting. With --check the
result is compared row for row (line endings aside) with an official file.

    python scripts/evaluate_official_sa_parallel.py --model models/sa_final.pt --out results/official_sa_seed42_parallel.csv --workers 12
    python scripts/evaluate_official_sa_parallel.py --out results/x.csv --check results/official_sa_seed42.csv
"""
from __future__ import annotations
import argparse, csv, io, json, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _work(args):
    eps, model, n = args
    os.environ["ATC_MODEL"] = model
    import torch; torch.set_num_threads(1)
    from atc_agent.evaluation import materialize
    from scripts import evaluate_official as lb
    lb._MODEL = model
    sc, _ = materialize(n, lb.SEED, 10, 5)
    env, act = lb.make_env("sa"), lb.load_policy("sa")
    rows = []
    for ep in eps:
        env.unwrapped._fixed_scenario = sc[ep]
        obs, info = env.reset()
        h = lb.scenario_hash(env); done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(act(obs, "KL001"))
            done = terminated or truncated
        rows.append({"episode": ep, "agent_id": "KL001", "scenario_hash": h, **info})
    env.close()
    return rows


if __name__ == "__main__":
    from multiprocessing import get_context
    from scripts.evaluate_competition import summarise
    from scripts.evaluate_official import METRIC_KEYS, SEED
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/sa_final.pt"); p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=1000); p.add_argument("--workers", type=int, default=12)
    p.add_argument("--check", default=None, help="an official CSV to compare byte for byte")
    a = p.parse_args()
    t0 = time.time()
    slices = [(list(range(w, a.episodes, a.workers)), a.model, a.episodes) for w in range(a.workers)]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = sorted((r for part in pool.map(_work, slices) for r in part), key=lambda r: r["episode"])
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=["episode", "agent_id", "scenario_hash"] + METRIC_KEYS, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
    data = buf.getvalue().encode()
    open(a.out, "wb").write(data)
    s = summarise(rows)
    s.update(model=a.model, env="sa", episodes=a.episodes, seed=SEED, wall_time_s=round(time.time() - t0),
             source=f"evaluate_official_sa_parallel.py, {a.workers} workers")
    json.dump(s, open(os.path.splitext(a.out)[0] + ".summary.json", "w"), indent=2)
    print(json.dumps(s, indent=2)); print(f"wrote {a.out}")
    if a.check:
        same = open(a.check, "rb").read().replace(b"\r\n", b"\n") == data.replace(b"\r\n", b"\n")   # git may store LF
        print("byte-identical to", a.check, "->", same)
        sys.exit(0 if same else 1)
