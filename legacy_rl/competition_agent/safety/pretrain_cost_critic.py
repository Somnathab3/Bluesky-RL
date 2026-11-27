"""Offline cost-critic pre-training from a frozen checkpoint.

    python -m competition_agent.safety.pretrain_cost_critic \
        --model runs/c4_full_20260912_102354/c4_step_100000.zip \
        --steps 40000 --seed 3042

Why this runs BEFORE lambda is ever enabled: the multiplier drives the actor
through ``Q_c``. If ``Q_c`` is random at the moment lambda starts rising, the
policy is pushed by noise, which is the standard way Lagrangian methods
destabilise. So: freeze the actor, collect on-policy transitions, fit ``Q_c``
alone, and check it predicts violations before anything else is switched on.

The gate is the AUC at the bottom of the run. ``validate_cost`` already showed
the *realised* episode cost separates clean from violating at AUC 0.987; the
question here is whether the critic can predict that from (s, a) in advance.
An AUC near 0.5 means the constrained direction is not viable and should be
abandoned rather than tuned.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch as th

from competition_entry.env import make_sa_env
from competition_entry.evaluate_parallel import materialize
from competition_agent.safety.cost import CostConfig
from competition_agent.safety.lagrangian_tqc import LagrangianTQC
from competition_agent.safety.wrapper import CostEnv


def _auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.concatenate([pos, neg]).argsort().argsort().astype(float) + 1.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0)
                 / (len(pos) * len(neg)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="runs/c4_full_20260912_102354/c4_step_100000.zip")
    p.add_argument("--episodes", type=int, default=150, help="rollout episodes to collect")
    p.add_argument("--grad-steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=3042)
    p.add_argument("--out", default="runs/lagrangian_20260925/cost_critic.pt")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    env = CostEnv(make_sa_env(), CostConfig())
    print(f"loading {args.model}")
    model = LagrangianTQC.load(args.model, env=env, device=args.device,
                               buffer_size=400_000, cost_critic_only=True)
    model.set_env(env)
    # train() is called directly here rather than through learn(), so no
    # logger has been configured yet; attach a silent one.
    from stable_baselines3.common.logger import configure
    model.set_logger(configure(folder=None, format_strings=[]))

    # ---- parity check: the warm-started actor must be byte-equivalent -------
    from sb3_contrib import TQC
    ref = TQC.load(args.model, device=args.device)
    rng = np.random.default_rng(0)
    probe = {k: rng.normal(0, 1, (8,) + v.shape).astype(np.float32)
             for k, v in env.observation_space.spaces.items()}
    a_ref, _ = ref.predict(probe, deterministic=True)
    a_new, _ = model.predict(probe, deterministic=True)
    drift = float(np.abs(a_ref - a_new).max())
    print(f"actor parity vs source checkpoint: max|da| = {drift:.2e}"
          f"  {'OK' if drift < 1e-6 else 'MISMATCH -- investigate before training'}")
    if drift >= 1e-6:
        raise SystemExit("actor did not warm-start cleanly; aborting")

    # ---- collect on-policy transitions with the FROZEN actor ---------------
    scenarios, manifest = materialize(n_episodes=args.episodes, seed=args.seed)
    print(f"collecting {args.episodes} episodes on pinned manifest "
          f"{manifest['scenario_manifest_sha256'][:16]}")

    episode_rows = []
    for ep in range(args.episodes):
        env.unwrapped._fixed_scenario = scenarios[ep]
        obs, info = env.reset()
        first_obs, first_act = None, None
        terminated = truncated = False
        n = 0
        while not (terminated or truncated):
            action = model.predict(obs, deterministic=True)[0]
            if first_obs is None:
                first_obs, first_act = obs, action
            nxt, reward, terminated, truncated, info = env.step(action)
            model.replay_buffer.add(obs, nxt, np.asarray([action]),
                                    np.asarray([reward]),
                                    np.asarray([terminated]), [info])
            obs = nxt
            n += 1
        clean = (info["waypoint_reached"] > 0 and info["intrusion_events"] == 0
                 and info["restricted_area_events"] == 0
                 and info["sector_exit_events"] == 0)
        episode_rows.append(dict(ep=ep, clean=bool(clean), steps=n,
                                 episode_cost=info["episode_cost"],
                                 first_obs=first_obs, first_act=first_act))
        if (ep + 1) % 25 == 0:
            buf = model.replay_buffer
            filled = buf.buffer_size if buf.full else buf.pos
            print(f"  {ep + 1}/{args.episodes} episodes, {filled} transitions", flush=True)

    buf = model.replay_buffer
    filled = buf.buffer_size if buf.full else buf.pos
    print(f"\ncollected {filled} transitions; "
          f"cost mean={buf.costs[:filled].mean():.4f} nonzero={(buf.costs[:filled] > 0).mean():.1%}")

    # ---- fit the cost critic alone ----------------------------------------
    print(f"training cost critic for {args.grad_steps} gradient steps "
          f"(actor and reward critic frozen)")
    model.train(gradient_steps=args.grad_steps, batch_size=args.batch_size)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save_cost_critic(out)
    print(f"saved -> {out}")

    # ---- the gate ----------------------------------------------------------
    print("\n=== does Q_c predict the episode outcome from (s0, a0)? ===")
    qc = []
    with th.no_grad():
        for r in episode_rows:
            o = {k: th.as_tensor(np.asarray(v, dtype=np.float32)[None],
                                 device=model.device)
                 for k, v in r["first_obs"].items()}
            a = th.as_tensor(np.asarray(r["first_act"], dtype=np.float32)[None],
                             device=model.device)
            q = th.cat(model.cost_critic(o, a), dim=1).max(dim=1).values
            qc.append(float(q.item()))
    qc = np.asarray(qc)
    clean = np.array([r["clean"] for r in episode_rows])
    realised = np.array([r["episode_cost"] for r in episode_rows])

    print(f"  Q_c at episode start:  clean median={np.median(qc[clean]):.3f}   "
          f"violating median={np.median(qc[~clean]):.3f}")
    print(f"  AUC (Q_c(s0,a0) predicting violation): {_auc(qc[~clean], qc[clean]):.4f}")
    corr = np.corrcoef(qc, realised)[0, 1]
    print(f"  corr(Q_c(s0,a0), realised episode cost): {corr:.4f}")
    print("\n  Q_c from the FIRST state is the hardest possible test -- the whole")
    print("  episode is still unwritten. Mid-episode prediction will be stronger.")


if __name__ == "__main__":
    main()
