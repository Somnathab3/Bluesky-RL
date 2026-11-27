"""Where inference time goes: 10 official seed-42 episodes (SA and MA), one CPU thread, split by component.

    python scripts/profile_inference.py [--episodes 10] [--device cpu|cuda]

Components (wall time, summed): BlueSky physics (bs.sim.step, 1 s steps), context = clearance forecast and fans
(build_context), route field = Dijkstra field per aircraft, built once at its first observation (DistanceField) plus
its per-decision read-out (features_np), observation assembly (ObservationBuilder.build), network (policy act), and
the rest of the environment step (scoring metrics, reward bookkeeping, action mapping).
"""
import argparse, os, sys, time
from collections import defaultdict
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch

T = defaultdict(float); N = defaultdict(int)


def timed(name, fn):
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] += time.perf_counter() - t; N[name] += 1
    return w


def patch():
    import bluesky as bs
    import atc_agent.env as E, atc_agent.ma_env as M, atc_agent.planner as P, atc_agent.pathfield as F
    from atc_agent.observation import ObservationBuilder
    E.build_context = M.build_context = timed("context (clearance forecast, fans)", E.build_context)
    P.DistanceField = timed("route field: Dijkstra build", P.DistanceField)
    F.features_np = timed("route field: read-out", F.features_np)
    ObservationBuilder.build = timed("observation assembly", ObservationBuilder.build)
    bs.sim.step = timed("BlueSky physics", bs.sim.step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--episodes", type=int, default=10); p.add_argument("--device", default="cpu")
    a = p.parse_args(); os.chdir(ROOT); torch.set_num_threads(1)
    from scripts import evaluate_official as lb
    from atc_agent.student import StudentPolicy
    for kind, model in (("sa", "models/sa_final.pt"), ("ma", "models/ma_final.pt")):
        lb._MODEL = model; pol = StudentPolicy(model, device=a.device); env = lb.make_env(kind)
        patch() if kind == "sa" else None
        T.clear(); N.clear(); act = timed("network", pol.act); t0 = time.perf_counter(); dec = 0
        for ep in range(a.episodes):
            obs, _ = env.reset(seed=42 if ep == 0 else None)
            if kind == "sa":
                done = False
                while not done:
                    t = time.perf_counter(); obs, _, te, tr, _ = env.step(act(obs)); T["env step"] += time.perf_counter() - t
                    dec += 1; done = te or tr
            else:
                while env.agents:
                    acts = {g: act(obs[g]) for g in env.agents}; dec += len(acts)
                    t = time.perf_counter(); obs, *_ = env.step(acts); T["env step"] += time.perf_counter() - t
        tot = time.perf_counter() - t0
        parts = [k for k in T if k not in ("env step",)]
        inner = sum(T[k] for k in parts if k != "network")
        print(f"\n{kind.upper()} ({a.device}): {a.episodes} episodes, {dec} decisions, total {tot:.1f} s")
        for k in sorted(parts, key=lambda k: -T[k]):
            print(f"  {k:<36}{T[k]:7.2f} s  {100 * T[k] / tot:5.1f}%   calls {N[k]}")
        rest = tot - inner - T["network"]
        print(f"  {'rest (metrics, reward, actions, reset)':<36}{rest:7.2f} s  {100 * rest / tot:5.1f}%")
        env.close()
