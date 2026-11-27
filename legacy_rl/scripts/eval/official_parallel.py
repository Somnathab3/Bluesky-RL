"""Official-format CSV for the official 1000-episode seed-42 stream, in parallel.

The official harness is strictly sequential -- reset(seed=42) on episode 0
and None thereafter -- and takes about 45 minutes. It does not have to be: the
`scenario_hash` it publishes is a fingerprint of the scenario DATACLASS, not of
the RNG state, so materialising the 1000 scenarios once (cheap, generation
only) and flying them on workers reproduces the identical hash sequence.

This is checked, not assumed: --verify-against compares every hash against an
already-submitted CSV and refuses to write unless all 1000 match in order.

Per-aircraft `act`, never `act_batch`: batching ten observations into one
forward pass changes the GEMM reduction order, moves the action by ~5e-07 and
flips about 2% of clean verdicts over a full episode.

    cd legacy_rl
    python scripts/eval/official_parallel.py --kind sa --sector-nm 6.0 \
        --verify-against results/official_sa_seed42_760.csv --out results/check_sa.csv
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO.parent)]  # legacy package + shared environment

NM2M = 1852.0
METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events",
               "intrusion_time", "restricted_area_events",
               "time_in_restricted_area", "sector_exit_events",
               "time_outside_sector", "total_reward"]


def _round(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def scenario_hash(scenario) -> str:
    """Byte-identical to the official scenario_hash(env)."""
    payload = json.dumps(_round(dataclasses.asdict(scenario)),
                         sort_keys=True, default=float)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _chunk(indexed, margins):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path[:0] = [str(REPO), str(REPO.parent)]  # legacy package + shared environment
    from competition_entry.env import make_sa_env
    from competition_entry.policy import load_final_policy
    from competition_agent.inference.hazard_margin import inflate

    bundle = load_final_policy("sa", apply_margins=False)   # applied explicitly
    env = make_sa_env()
    rows = []
    for ep, sc in indexed:
        env.unwrapped._fixed_scenario = sc
        obs, info = env.reset()
        done = False
        while not done:
            act = bundle.act(inflate(obs, **margins), deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        rows.append({"episode": ep, "agent_id": "KL001",
                     "scenario_hash": scenario_hash(env.unwrapped.scenario),
                     **{k: info[k] for k in METRIC_KEYS}})
    env.close()
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", default="sa", choices=["sa"])
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--obs-nm", type=float, default=2.0)
    p.add_argument("--traffic-nm", type=float, default=1.0)
    p.add_argument("--cone-nm", type=float, default=2.0)
    p.add_argument("--sector-nm", type=float, default=0.0)
    p.add_argument("--verify-against", default=None,
                   help="an existing official-format CSV; every hash must match in order")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    margins = dict(obs_m=a.obs_nm * NM2M, traffic_m=a.traffic_nm * NM2M,
                   sector_m=a.sector_nm * NM2M, cone_nm=a.cone_nm, tpz_s=0.0)

    from competition_entry.evaluate_parallel import materialize
    scen, manifest = materialize(a.episodes, a.seed)
    print(f"seed {a.seed}  manifest {manifest['scenario_manifest_sha256'][:8]}  "
          f"{a.episodes} episodes on {a.workers} workers")
    print(f"margins NM: obstacle {a.obs_nm}  traffic {a.traffic_nm}  "
          f"cone {a.cone_nm}  sector {a.sector_nm}", flush=True)

    indexed = list(enumerate(scen))
    w = max(1, min(a.workers, len(indexed)))
    chunks = [indexed[i::w] for i in range(w)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=w,
                             mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(_chunk, c, margins) for c in chunks]
        for n, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            print(f"  worker {n}/{w} done  {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["episode"])

    # ---- the hash chain must reproduce the official sequence exactly
    if a.verify_against:
        ref = list(csv.DictReader(open(a.verify_against)))
        ref = [r for r in ref if r["agent_id"] == "KL001"][:len(rows)]
        if len(ref) != len(rows):
            raise SystemExit(f"reference has {len(ref)} rows, got {len(rows)}")
        bad = [(r["episode"], r["scenario_hash"], g["scenario_hash"])
               for r, g in zip(rows, ref)
               if r["scenario_hash"] != g["scenario_hash"]]
        if bad:
            raise SystemExit(
                f"REFUSING to write: {len(bad)} of {len(rows)} hashes differ "
                f"from {a.verify_against}. First: {bad[0]}")
        print(f"  hash chain verified {len(rows)}/{len(rows)} against "
              f"{Path(a.verify_against).name}")

    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["episode", "agent_id",
                                            "scenario_hash"] + METRIC_KEYS)
        wr.writeheader()
        wr.writerows(rows)

    VIOL = ["intrusion_events", "restricted_area_events", "sector_exit_events"]
    clean = sum(1 for r in rows
                if r["waypoint_reached"] > 0 and sum(r[k] for k in VIOL) == 0)
    goal = sum(1 for r in rows if r["waypoint_reached"] > 0)
    print(f"\n{len(rows)} episodes in {(time.time()-t0)/60:.1f} min")
    print(f"  goal            {goal}  ({100*goal/len(rows):.1f}%)")
    print(f"  VIOLATION-FREE  {clean}  ({100*clean/len(rows):.1f}%)")
    for k in VIOL:
        n = sum(1 for r in rows if r[k] > 0)
        print(f"  {k:<24}{n:>5} episodes")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
