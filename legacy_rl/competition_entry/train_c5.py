"""C5: Lagrangian consolidation of C4@100k under a learned cost constraint.

    python -m competition_entry.train_c5 \
        --warmstart runs/c4_full_20260912_102354/c4_step_100000.zip \
        --cost-critic runs/lagrangian_20260925/cost_critic_g90.pt \
        --cost-gamma 0.90 --cost-budget 0.005 --steps 300000

WHAT THIS CHANGES vs C4
-----------------------
Only the training objective. Observation space, action mapping and the scoring
layer are untouched, so the C4 checkpoint warm-starts exactly and the product
is still a plain TQC actor -- which is what the rules require.

    maximise E[sum r]   subject to   E[sum c] <= cost_budget

with the multiplier learned rather than hand-set. The reward-component audit
measured `progress` at ~60% of reward mass and predictive safety under 1%, and
the A/B/C ablation failed to fix that ratio by hand.

SCENARIO SEEDS -- READ THIS BEFORE CHANGING
-------------------------------------------
The 239 episodes that no checkpoint has ever flown clean are SEED-42 episodes,
i.e. the official evaluation set, and this legacy pipeline
(competition_entry/config.py) kept seed 42 for final
reporting. So hard scenarios are discovered ADAPTIVELY on the training seed
(default 1042): every training scenario keeps a short outcome history, and the
sampler biases toward the ones this policy currently fails.

That is prioritised level replay over levels we are allowed to train on. It
targets the same *kind* of geometry that defeats the policy on seed 42 without
ever observing a seed-42 scenario.

A fraction of sampling stays uniform (``--stock-frac``) because 427 of 1000
seed-42 episodes are clean in every checkpoint; training only on failures is
how that asset gets forgotten.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import gymnasium as gym

from competition_entry.config import OFFICIAL_SEED, assert_seed_allowed
from competition_entry.env import make_sa_env
from competition_entry.evaluate_parallel import materialize
from competition_agent.safety.cost import CostConfig
from competition_agent.safety.wrapper import CostEnv
from competition_agent.safety.lagrangian_tqc import LagrangianTQC


# ---------------------------------------------------------------- sampler
class PrioritisedScenarioSampler:
    """Prioritised level replay over a fixed pool of training scenarios.

    Each scenario keeps a short history of clean/unsafe outcomes. Sampling is a
    mixture: ``stock_frac`` uniform over the whole pool, the rest drawn in
    proportion to recent failure rate. Unvisited scenarios carry an optimistic
    prior so the pool is explored before it is exploited.
    """

    def __init__(self, n_scenarios, stock_frac=0.7, history=5, rng=None):
        self.n = n_scenarios
        self.stock_frac = float(stock_frac)
        self.history = defaultdict(lambda: deque(maxlen=history))
        self.rng = rng or np.random.default_rng(0)
        self.visits = np.zeros(n_scenarios, dtype=np.int64)

    def failure_rate(self, i):
        h = self.history[i]
        if not h:
            return 1.0          # optimistic: unseen levels look hard
        return 1.0 - (sum(h) / len(h))

    def sample(self):
        if self.rng.random() < self.stock_frac:
            idx = int(self.rng.integers(0, self.n))
        else:
            w = np.array([self.failure_rate(i) for i in range(self.n)], dtype=np.float64)
            total = w.sum()
            idx = int(self.rng.integers(0, self.n)) if total <= 0 else \
                int(self.rng.choice(self.n, p=w / total))
        self.visits[idx] += 1
        return idx

    def record(self, idx, clean: bool):
        self.history[idx].append(1 if clean else 0)

    def stats(self):
        seen = [i for i in range(self.n) if self.history[i]]
        rates = [self.failure_rate(i) for i in seen]
        return {"pool": self.n, "visited": len(seen),
                "mean_failure_rate": float(np.mean(rates)) if rates else float("nan"),
                "hard_levels": int(sum(r >= 0.8 for r in rates))}


class PrioritisedScenarioEnv(gym.Wrapper):
    """Injects a sampled training scenario at each reset and reports the outcome.

    Also forwards finished-episode cost to the algorithm, which is what drives
    the Lagrange multiplier update.
    """

    def __init__(self, env, scenarios, sampler: PrioritisedScenarioSampler):
        super().__init__(env)
        self.scenarios = scenarios
        self.sampler = sampler
        self.model = None           # set after the algorithm exists
        self._idx = None
        self._steps = 0
        self.episode_log = deque(maxlen=200)

    def reset(self, **kwargs):
        self._idx = self.sampler.sample()
        self.env.unwrapped._fixed_scenario = self.scenarios[self._idx]
        self._steps = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        if terminated or truncated:
            clean = (info["waypoint_reached"] > 0 and info["intrusion_events"] == 0
                     and info["restricted_area_events"] == 0
                     and info["sector_exit_events"] == 0)
            self.sampler.record(self._idx, bool(clean))
            self.episode_log.append(bool(clean))
            if self.model is not None:
                self.model.record_episode_cost(info.get("episode_cost", 0.0), self._steps)
        return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------- evaluation
def evaluate(model_path, vecnorm_path, out_dir, episodes, seed, workers, device):
    """Pinned-scenario dev evaluation. Never seed 42 -- see the module docstring."""
    assert_seed_allowed(seed, "development")
    from competition_entry.evaluate_parallel import main as eval_main
    import subprocess, sys
    cmd = [sys.executable, "-m", "competition_entry.evaluate_parallel",
           "--model", str(model_path), "--vecnorm", str(vecnorm_path),
           "--episodes", str(episodes), "--seed", str(seed),
           "--workers", str(workers), "--device", device,
           "--out-dir", str(out_dir)]
    subprocess.run(cmd, check=True, capture_output=True)
    import pandas as pd
    d = pd.read_csv(Path(out_dir) / "episodes.csv")
    clean = int(((d.waypoint_reached > 0) & (d.intrusion_events == 0)
                 & (d.restricted_area_events == 0) & (d.sector_exit_events == 0)).sum())
    return {"clean": clean, "episodes": len(d),
            "completion": int((d.waypoint_reached > 0).sum()),
            "intrusion_eps": int((d.intrusion_events > 0).sum()),
            "restricted_eps": int((d.restricted_area_events > 0).sum()),
            "sector_eps": int((d.sector_exit_events > 0).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmstart", default="runs/c4_full_20260912_102354/c4_step_100000.zip")
    p.add_argument("--warmstart-vecnorm",
                   default="runs/c4_full_20260912_102354/c4_step_100000_vecnorm.pkl")
    p.add_argument("--cost-critic", default="runs/lagrangian_20260925/cost_critic_g90.pt")
    p.add_argument("--cost-gamma", type=float, default=0.90)
    p.add_argument("--cost-budget", type=float, default=0.005)
    p.add_argument("--lambda-lr", type=float, default=2e-2)
    p.add_argument("--init-lambda", type=float, default=2.0,
                   help="Starting multiplier. NOT 0: measured Q_c ~0.27 against "
                        "Q_r ~3.2, so lambda must be O(10) for equal weight. "
                        "Starting at 0 with a small lr leaves the constraint "
                        "inert for the whole run -- see "
                        "runs/c5_20260925_lambda_too_small/, where lambda "
                        "reached only 0.0047 and contributed 0.04% of the "
                        "actor gradient.")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=500)
    p.add_argument("--train-seed", type=int, default=1042)
    p.add_argument("--eval-seed", type=int, default=2042)
    p.add_argument("--pool", type=int, default=2000, help="training scenario pool size")
    p.add_argument("--stock-frac", type=float, default=0.7)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.train_seed == OFFICIAL_SEED or args.eval_seed == OFFICIAL_SEED:
        raise SystemExit("seed 42 is reserved for final reporting; refusing to train or "
                         "select on it")
    assert_seed_allowed(args.train_seed, "train")
    assert_seed_allowed(args.eval_seed, "development")

    out = Path(args.out or f"runs/c5_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    scenarios, manifest = materialize(n_episodes=args.pool, seed=args.train_seed)
    print(f"training pool: {args.pool} scenarios, seed {args.train_seed}, "
          f"manifest {manifest['scenario_manifest_sha256'][:16]}")

    sampler = PrioritisedScenarioSampler(args.pool, stock_frac=args.stock_frac,
                                         rng=np.random.default_rng(args.train_seed))
    base = CostEnv(make_sa_env(), CostConfig())
    env = PrioritisedScenarioEnv(base, scenarios, sampler)

    print(f"warm-starting from {args.warmstart}")
    model = LagrangianTQC.load(args.warmstart, env=env, device=args.device,
                               learning_rate=args.lr,
                               cost_budget=args.cost_budget,
                               cost_gamma=args.cost_gamma,
                               lambda_lr=args.lambda_lr,
                               init_lambda=args.init_lambda,
                               cost_critic_only=False)
    model.set_env(env)
    env.model = model
    model.load_cost_critic(args.cost_critic)
    # Print the multiplier the model ACTUALLY holds, not the flag we passed.
    # load_cost_critic used to restore lambda=0 from the pre-training blob and
    # silently discard --init-lambda; this line makes that visible.
    print(f"cost critic loaded from {args.cost_critic} (gamma={args.cost_gamma}), "
          f"budget={args.cost_budget}/step, lambda_lr={args.lambda_lr}")
    print(f"  lambda requested={args.init_lambda}  ACTUAL={model.lagrange_multiplier}")
    if abs(model.lagrange_multiplier - args.init_lambda) > 1e-9:
        raise SystemExit("lambda was overwritten during load; refusing to train")

    provenance = {"warmstart": args.warmstart, "cost_critic": args.cost_critic,
                  "cost_gamma": args.cost_gamma, "cost_budget": args.cost_budget,
                  "lambda_lr": args.lambda_lr, "init_lambda": args.init_lambda,
                  "lr": args.lr,
                  "train_seed": args.train_seed, "eval_seed": args.eval_seed,
                  "pool": args.pool, "stock_frac": args.stock_frac,
                  "train_manifest_sha256": manifest["scenario_manifest_sha256"],
                  "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))

    # Baseline: the hero must be measured through THIS harness, not quoted from
    # another run. C4.1 recorded a baseline that turned out to be a different
    # checkpoint entirely; measuring here removes that class of error.
    print(f"\nmeasuring warm-start baseline on dev seed {args.eval_seed}...")
    baseline = evaluate(args.warmstart, args.warmstart_vecnorm, out / "baseline",
                        args.eval_episodes, args.eval_seed, args.workers, args.device)
    print(f"  baseline: {baseline}")
    (out / "baseline.json").write_text(json.dumps(baseline, indent=2))

    best = baseline["clean"]
    history = []
    done = 0
    while done < args.steps:
        chunk = min(args.eval_every, args.steps - done)
        model.learn(total_timesteps=chunk, reset_num_timesteps=False, log_interval=50)
        done += chunk

        ckpt = out / f"c5_step_{done}.zip"
        model.save(ckpt)
        model.save_cost_critic(out / f"c5_step_{done}_cost.pt")
        vec = out / f"c5_step_{done}_vecnorm.pkl"
        import shutil
        shutil.copyfile(args.warmstart_vecnorm, vec)   # norm_obs=False: identity

        res = evaluate(ckpt, vec, out / f"eval_{done}", args.eval_episodes,
                       args.eval_seed, args.workers, args.device)
        recent = list(env.episode_log)
        measured = float(np.mean(model._episode_costs)) if model._episode_costs else None
        row = {"step": done, "lambda": model.lagrange_multiplier,
               "measured_cost_per_step": measured,
               "train_clean_rate": float(np.mean(recent)) if recent else None,
               "sampler": sampler.stats(), **res}
        history.append(row)
        (out / "history.json").write_text(json.dumps(history, indent=2))

        flag = ""
        if res["clean"] > best:
            best = res["clean"]
            flag = "  <- NEW BEST"
            model.save(out / "hero.zip")
            shutil.copyfile(vec, out / "hero_vecnorm.pkl")
        print(f"[{done}] clean={res['clean']}/{res['episodes']} "
              f"(baseline {baseline['clean']}) comp={res['completion']} "
              f"lambda={model.lagrange_multiplier:.4f} "
              f"cost={measured if measured is None else round(measured, 5)}"
              f"/{args.cost_budget} "
              f"rest={res['restricted_eps']} intr={res['intrusion_eps']} "
              f"sect={res['sector_eps']}{flag}", flush=True)

    print(f"\ndone. best dev clean={best} vs baseline {baseline['clean']} "
          f"({best - baseline['clean']:+d})")
    print("The hero is replaced only if a checkpoint beats the baseline measured "
          "through this same harness. Seed 42 is untouched throughout.")


if __name__ == "__main__":
    main()
