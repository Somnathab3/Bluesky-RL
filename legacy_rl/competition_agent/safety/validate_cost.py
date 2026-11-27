"""Does the cost signal separate clean episodes from violating ones?

    python -m competition_agent.safety.validate_cost --episodes 120 --seed 3042

This is the gate before any Lagrangian machinery is built. If episode cost does
not discriminate, a cost critic trained on it cannot help, and the whole
constrained-RL direction is dead before a single gradient step.

Reported:
  * cost distributions for clean vs violating episodes
  * AUC of episode cost as a violation classifier (0.5 = useless, 1.0 = perfect)
  * how much of the cost is margin occupancy vs true violation seconds -- the
    margin part must be substantial on CLEAN episodes, otherwise the signal is
    just a restatement of the metric and adds no early warning
"""

from __future__ import annotations

import argparse

import numpy as np

from competition_entry.env import make_sa_env
from competition_entry.evaluate_parallel import materialize
from competition_agent.safety.cost import CostConfig
from competition_agent.safety.wrapper import CostEnv


def _auc(pos, neg):
    """Mann-Whitney U / ROC-AUC, no sklearn dependency."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1.0
    rpos = ranks[:len(pos)].sum()
    return float((rpos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=120)
    p.add_argument("--seed", type=int, default=3042)
    p.add_argument("--model", default="runs/c4_full_20260912_102354/c4_step_100000.zip")
    p.add_argument("--vecnorm", default="runs/c4_full_20260912_102354/c4_step_100000_vecnorm.pkl")
    args = p.parse_args()

    from competition_agent.inference.policy_loader import load_policy_bundle
    bundle = load_policy_bundle({
        "algorithm": "tqc", "checkpoint": args.model,
        "normalization": args.vecnorm, "environment": {"max_intruders": 10}})

    scenarios, manifest = materialize(n_episodes=args.episodes, seed=args.seed)
    print(f"pinned manifest {manifest['scenario_manifest_sha256'][:16]} "
          f"n={args.episodes} seed={args.seed}")

    env = CostEnv(make_sa_env(), CostConfig())
    rows = []
    for ep in range(args.episodes):
        env.unwrapped._fixed_scenario = scenarios[ep]
        obs, info = env.reset()
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated):
            obs, _, terminated, truncated, info = env.step(
                bundle.act(obs, deterministic=True))
            steps += 1
        clean = (info["waypoint_reached"] > 0 and info["intrusion_events"] == 0
                 and info["restricted_area_events"] == 0 and info["sector_exit_events"] == 0)
        rows.append(dict(clean=bool(clean), cost=info["episode_cost"],
                         viol_s=info["episode_violation_s"],
                         margin_s=info["episode_margin_s"], steps=steps))
        if (ep + 1) % 30 == 0:
            print(f"  {ep + 1}/{args.episodes}", flush=True)
    env.close()

    import pandas as pd
    d = pd.DataFrame(rows)
    c, v = d[d.clean], d[~d.clean]
    print(f"\nclean={len(c)}  violating={len(v)}  ({100*len(c)/len(d):.1f}% clean)\n")
    print(f"{'':16s} {'median':>9} {'mean':>9} {'p90':>9}")
    for lab, sub in (("clean", c), ("violating", v)):
        if len(sub) == 0:
            continue
        print(f"  cost  {lab:9s} {sub.cost.median():>9.3f} {sub.cost.mean():>9.3f} {sub.cost.quantile(.9):>9.3f}")
    print(f"\n  AUC (episode cost as violation classifier): {_auc(v.cost, c.cost):.4f}")

    print("\n=== signal composition (is there early warning, or just the metric restated?) ===")
    for lab, sub in (("clean", c), ("violating", v)):
        if len(sub) == 0:
            continue
        tot = sub.viol_s.mean() + 0.35 * sub.margin_s.mean()
        share = 0.35 * sub.margin_s.mean() / tot if tot > 0 else float("nan")
        print(f"  {lab:9s}: violation_s={sub.viol_s.mean():7.1f}  margin_s={sub.margin_s.mean():7.1f}  "
              f"margin share of cost={100*share:5.1f}%")
    print("\n  Margin share on CLEAN episodes is the number that matters: it is the")
    print("  part of the signal that exists BEFORE anything is scored.")


if __name__ == "__main__":
    main()
