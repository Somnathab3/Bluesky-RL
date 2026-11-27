"""Record multi-agent demonstrations on BlueSky for imitation (the multi-agent refinement stage).

Two sources, both flown on BlueSky so every recorded state is a real BlueSky state and a network that reproduces every
decision replays the whole episode exactly:

  --source teacher : the portfolio teacher's action sequences (recorded in the replica by record_ma_teacher.py),
                     replayed open-loop per aircraft on BlueSky. After the sequence ends, the aircraft flies direct.
  --source model   : the network --obs-model flies closed-loop (CPU float32, argmax).

Observations are built in the format of --obs-model (e.g. the route features), so the network trained on them sees
exactly what it will see at evaluation. Per worker the shard runs/demos/<out>_w<k>.npz holds obs_*, act and flight
(episode * 10 + aircraft); <out>_flights.csv holds every flight's metrics.

    python scripts/record_ma_bluesky.py --source teacher --obs-model models/ma_final.pt --out runs/demos/ma_bs_teacher
    python scripts/record_ma_bluesky.py --source model --obs-model models/ma_final.pt --out runs/demos/ma_bs_student
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

METRIC_KEYS = ("waypoint_reached", "flight_time", "intrusion_events", "intrusion_time", "restricted_area_events",
               "time_in_restricted_area", "sector_exit_events", "time_outside_sector")


def _worker(args):
    wid, source, obs_model, teacher_npz, out, items, temperature, rng_seed = args
    import torch; torch.set_num_threads(1)
    from atc_agent.ma_env import AtcZooEnv
    from atc_agent.student import StudentPolicy
    pol = StudentPolicy(obs_model, device="cpu")
    gen = torch.Generator().manual_seed(int(rng_seed) * 1000 + int(wid))
    env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg)
    seqs = None
    if source == "teacher":
        z = np.load(teacher_npz); act_all = z["act"]; fl_all = z["scenario"]
        eps = {e for e, _ in items}
        keep = np.isin(fl_all // 10, list(eps))
        seqs = {}
        for f, a in zip(fl_all[keep], act_all[keep]):
            seqs.setdefault(int(f), []).append(int(a))
    O, A, F, rows = {}, [], [], []
    for ep, sc in items:
        env._fixed_scenario = sc
        obs, infos = env.reset(seed=None)
        ptr = {}; done_info = {}
        while env.agents:
            ids = list(env.agents)
            batch = {k: np.stack([obs[a][k] for a in ids]) for k in obs[ids[0]]}
            if source == "model":
                with torch.no_grad():
                    lg = pol.model.logits({k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()})
                    if temperature > 0:      # sample the network's own distribution: a different flight per seed
                        idx = torch.multinomial(torch.softmax(lg / temperature, 1), 1, generator=gen)[:, 0].numpy()
                    else:
                        idx = lg.argmax(1).numpy()
            else:
                idx = []
                for a in ids:
                    f = ep * 10 + int(a[4:]) - 1; s = seqs.get(f, []); i = ptr.get(a, 0); ptr[a] = i + 1
                    idx.append(s[i] if i < len(s) else 31)        # past the recorded sequence: direct (offset 0, nominal)
                idx = np.asarray(idx)
            acts = pol.model.to_competition_action(torch.as_tensor(idx), pol.action_cfg).numpy()
            for k, v in batch.items():
                O.setdefault(k, []).append(v.astype(np.float32))
            A.append(idx.astype(np.int64)); F.append(np.asarray([ep * 10 + int(a[4:]) - 1 for a in ids], np.int64))
            obs, rew, term, trunc, infos = env.step({a: acts[i] for i, a in enumerate(ids)})
            for a in infos:
                if term.get(a) or trunc.get(a):
                    done_info[a] = infos[a]
        for a, info in done_info.items():
            rows.append({"episode": ep, "agent_id": a, "flight": ep * 10 + int(a[4:]) - 1, **{k: float(info.get(k, 0.0)) for k in METRIC_KEYS}})
    env.close()
    np.savez(f"{out}_w{wid}.npz", **{f"obs_{k}": np.concatenate(v) for k, v in O.items()}, act=np.concatenate(A), flight=np.concatenate(F))
    return rows


if __name__ == "__main__":
    from multiprocessing import get_context
    import pandas as pd
    from evaluate_ma import materialize_ma
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["teacher", "model"], required=True); p.add_argument("--obs-model", default="models/ma_final.pt")
    p.add_argument("--teacher-npz", default="runs/demos/ma42_teacher.npz"); p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6); p.add_argument("--out", required=True)
    p.add_argument("--only", default=None, help="CSV with an episode column: record just those episodes")
    p.add_argument("--temperature", type=float, default=0.0, help="> 0: sample the network's softmax at this temperature (model source)")
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--scenarios", default=None, help="pickle of scenarios (e.g. runs/mine/ma_hard.pkl) instead of the seed-42 episodes")
    p.add_argument("--episode-offset", type=int, default=1000, help="episode index of the first --scenarios entry (keeps flight ids apart from seed 42)")
    a = p.parse_args()
    if a.scenarios:
        import pickle
        items = [(a.episode_offset + i, s) for i, s in enumerate(pickle.load(open(a.scenarios, "rb")))]
    else:
        items = list(enumerate(materialize_ma(a.episodes, 42)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.only:
        keep = set(pd.read_csv(a.only).episode.astype(int)); items = [it for it in items if it[0] in keep]
    jobs = [(w, a.source, a.obs_model, a.teacher_npz, a.out, items[w::a.workers], a.temperature, a.rng_seed) for w in range(a.workers)
            if items[w::a.workers]]
    t0 = time.time(); rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(_worker, jobs):
            rows += r; print(f"  worker done: {len(rows)} flights  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["episode", "agent_id"])
    df.to_csv(f"{a.out}_flights.csv", index=False)
    clean = (df.waypoint_reached > 0.5) & (df.intrusion_events == 0) & (df.restricted_area_events == 0) & (df.sector_exit_events == 0)
    print(f"{a.source}: {len(df)} flights, clean {100 * clean.mean():.2f}%, episodes all ten clean {100 * clean.groupby(df.episode).all().mean():.1f}%", flush=True)
