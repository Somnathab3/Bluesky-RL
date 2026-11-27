"""Official seed-42 multi-agent evaluation with observation inflation.

The pinned-manifest shortcut used elsewhere is verified equivalent to the
official protocol for single-agent and is NOT equivalent for multi-agent: the
official run resets with seed 42 only on the first episode and lets the RNG
stream continue, which 39 of 50 spot-checked scenarios do not reproduce. So this
drives `competition_entry.evaluate.run_multi_agent` directly and leaves that
module untouched; only the policy is wrapped.

The inflation is a pure observation transform applied between the environment
and the actor. The environment, the scenario stream and the scored metrics are
all unmodified - the policy simply believes hazards are larger than they are.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO.parent)]  # legacy package + shared environment
sys.path.insert(0, str(REPO / "scripts"))

from _inflate_obs import inflate                                   # noqa: E402
from competition_entry.policy import load_final_policy  # noqa: E402
from competition_entry.config import OFFICIAL_SEED                 # noqa: E402
from competition_entry.evaluate import run_multi_agent, summarize, write_csv  # noqa: E402

NM2M = 1852.0
METRICS = ["waypoint_reached", "intrusion_events", "intrusion_time",
           "restricted_area_events", "time_in_restricted_area",
           "sector_exit_events", "time_outside_sector", "flight_time"]
VIOL = ["intrusion_events", "restricted_area_events", "sector_exit_events"]


class InflatedBundle:
    """Delegates to the real bundle, inflating the observation on the way in.

    Subclassing is avoided deliberately: assert_policy_matches_env inspects the
    wrapped model, so the wrapper must expose it unchanged.
    """

    def __init__(self, bundle, margins):
        self._b = bundle
        self._m = margins

    def __getattr__(self, name):
        return getattr(self._b, name)

    def act(self, observation, deterministic=True):
        return self._b.act(inflate(observation, **self._m), deterministic)

    def act_batch(self, batched_observation, deterministic=True):
        n = len(next(iter(batched_observation.values())))
        rows = [inflate({k: v[i] for k, v in batched_observation.items()}, **self._m)
                for i in range(n)]
        stacked = {k: np.stack([r[k] for r in rows]) for k in batched_observation}
        return self._b.act_batch(stacked, deterministic)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--obs-nm", type=float, default=1.5)
    p.add_argument("--traffic-nm", type=float, default=1.0)
    p.add_argument("--sector-nm", type=float, default=0.0)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--baseline",
                   default="artifacts/final/results/multi_agent/"
                           "official_seed42_1000_c4_100k.csv")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    margins = dict(obs_m=args.obs_nm * NM2M,
                   traffic_m=args.traffic_nm * NM2M,
                   sector_m=args.sector_nm * NM2M)

    bundle = load_final_policy("ma", apply_margins=False)
    actor = bundle if not any(margins.values()) else InflatedBundle(bundle, margins)
    print(f"official seed {OFFICIAL_SEED}  {args.episodes} scenarios x "
          f"{args.n_agents} aircraft  |  margins NM: obs {args.obs_nm} "
          f"traffic {args.traffic_nm} sector {args.sector_nm}", flush=True)

    t0 = time.time()
    records = run_multi_agent(args.episodes, actor, OFFICIAL_SEED, args.n_agents)
    print(f"{len(records)} agent-episodes in {(time.time()-t0)/60:.1f} min", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(records, out, "ma")
    summary = summarize(records, "ma", OFFICIAL_SEED, args.n_agents)
    out.with_name(out.stem + "_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    infl = pd.read_csv(out)
    base = pd.read_csv(args.baseline)
    clean = lambda d: (d.waypoint_reached > 0) & (d[VIOL].sum(axis=1) == 0)

    # A short run is a valid smoke test, but it must be compared against the
    # matching prefix of the baseline. The official stream is sequential, so the
    # first N scenarios of a 1000-run are the first N of any run - comparing 50
    # records against 10,000 is how you get a 16482% "improvement".
    if len(base) > len(infl):
        print(f"  (partial run: comparing against the first {len(infl)} "
              f"of {len(base)} baseline records)")
        base = base.iloc[:len(infl)].reset_index(drop=True)

    if not any(margins.values()):
        same = np.allclose(base[METRICS].to_numpy(), infl[METRICS].to_numpy(),
                           atol=1e-6)
        print(f"\nZERO-MARGIN SELF-TEST: reproduces the official baseline "
              f"exactly: {same}")
        if not same:
            d = np.abs(base[METRICS].to_numpy() - infl[METRICS].to_numpy())
            print(f"  max abs diff {d.max():.6g} on "
                  f"{METRICS[int(d.max(axis=0).argmax())]}")
            raise SystemExit("zero-margin run does not reproduce the baseline; "
                             "the harness is not faithful - fix before trusting "
                             "any inflated result")

    print(f"\n{'':28s} {'baseline':>12s} {'inflated':>12s} {'change':>10s}")
    for m in METRICS:
        b, i = base[m].mean(), infl[m].mean()
        pct = f"{100*(i-b)/b:+.1f}%" if b else "--"
        print(f"  {m:26s} {b:12.4f} {i:12.4f} {pct:>10s}")

    bc, ic = int(clean(base).sum()), int(clean(infl).sum())
    n = len(infl)
    print(f"\n  violation-free aircraft    {bc:5d} -> {ic:5d}  of {n}"
          f"   ({100*bc/n:.1f}% -> {100*ic/n:.1f}%)")

    # Pairing is valid only when both arms saw the same scenario stream. Both
    # arms are driven by the same sequential seed-42 stream and written in
    # order, so episode_index aligns them record for record.
    paired = (len(base) == len(infl)
              and (base.episode_index.to_numpy() == infl.episode_index.to_numpy()).all())
    delta = {"protocol": "official sequential, seed 42",
             "margins_nm": {"obs": args.obs_nm, "traffic": args.traffic_nm,
                            "sector": args.sector_nm},
             "episodes": args.episodes, "n_agents": args.n_agents,
             "records": n, "paired": bool(paired),
             "baseline_clean": bc, "inflated_clean": ic,
             "baseline_means": {m: float(base[m].mean()) for m in METRICS},
             "inflated_means": {m: float(infl[m].mean()) for m in METRICS}}
    if paired:
        b_, i_ = clean(base).to_numpy(), clean(infl).to_numpy()
        delta |= {"fixed": int((~b_ & i_).sum()), "broken": int((b_ & ~i_).sum()),
                  "net": int(i_.sum() - b_.sum())}
        print(f"  fixed {delta['fixed']}  broken {delta['broken']}  "
              f"net {delta['net']:+d}")
    else:
        print("  NOTE: arms not aligned per-record; reporting marginals only")

    Path(f"{out.with_suffix('')}_delta.json").write_text(
        json.dumps(delta, indent=2), encoding="utf-8")
    print(f"\nwrote {out} and its delta")


if __name__ == "__main__":
    main()
