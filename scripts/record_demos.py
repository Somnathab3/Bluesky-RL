"""Record clean BlueSky flights for imitation (the refinement stage).

For each official seed-42 scenario that some saved student checkpoint flew clean on BlueSky, replay that
checkpoint on BlueSky with CPU float32 inference (as at final evaluation) and store every decision:
observation, chosen candidate index, reward, next observation, done. A flight is kept only if the replay is
clean again (determinism check).

    python scripts/record_demos.py --workers 6 --out runs/demos/seed42_clean.npz
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

R = "runs"
CANDIDATES = [  # (checkpoint, its official BlueSky episodes), in preference order
    (f"{R}/student_v11_4M.pt", f"{R}/20261017_230921_student_v11_selfdistill/eval/step_04001792*/episodes.csv"),
    (f"{R}/student_v11_2M.pt", f"{R}/20261017_230921_student_v11_selfdistill/eval/step_02000896*/episodes.csv"),
    (f"{R}/student_v3_4M.pt", f"{R}/final_eval/student_v3_4M_seed42/episodes.csv"),
    (f"{R}/student_v9_1M.pt", f"{R}/20261017_184414_student_v9_portfolio_doomed/eval/step_01001472*/episodes.csv"),
    (f"{R}/20261017_131632_student_v7_seed42_h300/step_02000896.pt", f"{R}/20261017_131632_student_v7_seed42_h300/eval/step_02000896*/episodes.csv"),
    (f"{R}/student_v5_2M.pt", f"{R}/final_eval/student_v5_2M_seed42/episodes.csv"),
    (f"{R}/student_v3_3M.pt", f"{R}/final_eval/student_v3_3M_seed42/episodes.csv"),
    (f"{R}/student_v8_2M.pt", f"{R}/20261017_174137_student_v8_portfolio/eval/step_02000896*/episodes.csv"),
    (f"{R}/20261017_184414_student_v9_portfolio_doomed/step_02000896.pt", f"{R}/20261017_184414_student_v9_portfolio_doomed/eval/step_02000896*/episodes.csv"),
    (f"{R}/student_v3_1M.pt", f"{R}/final_eval/student_v3_1M_seed42/episodes.csv"),
    (f"{R}/20261017_131632_student_v7_seed42_h300/step_01001472.pt", f"{R}/20261017_131632_student_v7_seed42_h300/eval/step_01001472*/episodes.csv"),
    (f"{R}/student_v2_7M.pt", f"{R}/final_eval/student_v2_7M_seed42/episodes.csv"),
]


def clean_mask(path):
    t = pd.read_csv(glob.glob(path)[0]).set_index("episode_index").sort_index()
    return ((t.waypoint_reached > 0.5) & (t.intrusion_events == 0) & (t.restricted_area_events == 0) & (t.sector_exit_events == 0)).values


def _work(args):
    jobs = args
    import torch; torch.set_num_threads(1)
    from atc_agent.env import make_env
    from atc_agent.evaluation import materialize
    from atc_agent.student import StudentPolicy
    sc, _ = materialize(1000, 42, 10, 5)
    pols = {}; out = []
    for s, ck in jobs:
        if ck not in pols:
            pols[ck] = StudentPolicy(ck, device="cpu")
        pol = pols[ck]
        env = pol.make_env(); u = env.unwrapped; u._fixed_scenario = sc[s]
        obs, _ = env.reset(); done = False
        O, A, Rw, NO, D = [], [], [], [], []
        while not done:
            o = {k: torch.as_tensor(np.asarray(v, dtype=np.float32))[None] for k, v in obs.items()}
            with torch.no_grad():
                idx = int(pol.model.logits(o).argmax(dim=1)[0])
            a = pol.model.to_competition_action(torch.tensor([idx]), pol.action_cfg).numpy()[0]
            nobs, r, term, trunc, info = env.step(a); done = term or trunc
            O.append(obs); A.append(idx); Rw.append(float(r)); NO.append(nobs); D.append(float(term))
            obs = nobs
        m = u.metrics[next(iter(u.metrics))]
        clean = bool(m["waypoint_reached"]) and m["intrusion_events"] == 0 and m["restricted_area_events"] == 0 and m["sector_exit_events"] == 0
        env.close()
        events = int(m["intrusion_events"] + m["restricted_area_events"] + m["sector_exit_events"] + (not bool(m["waypoint_reached"])))
        out.append(dict(scenario=s, ckpt=ck, clean=clean, events=events, n=len(A),
                        obs={k: np.stack([o[k] for o in O]).astype(np.float32) for k in O[0]},
                        next_obs={k: np.stack([o[k] for o in NO]).astype(np.float32) for k in NO[0]},
                        act=np.asarray(A, np.int64), rew=np.asarray(Rw, np.float32), done=np.asarray(D, np.float32)))
    return out


if __name__ == "__main__":
    from multiprocessing import get_context
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=6); p.add_argument("--out", default="runs/demos/seed42_clean.npz")
    a = p.parse_args()
    masks = [clean_mask(e) for _, e in CANDIDATES]
    pick = {}
    for s in range(1000):
        for (ck, _), m in zip(CANDIDATES, masks):
            if m[s]:
                pick[s] = ck; break
    print(f"scenarios with a clean checkpoint: {len(pick)}; per checkpoint: "
          + str({Path(ck).name if 'step_' not in ck else ck.split('/')[-2][-22:] + '/' + Path(ck).name: sum(1 for v in pick.values() if v == ck) for ck, _ in CANDIDATES if any(v == ck for v in pick.values())}), flush=True)
    jobs = sorted(pick.items(), key=lambda kv: kv[1])
    slices = [jobs[w::a.workers] for w in range(a.workers)]
    t0 = time.time(); res = []
    with get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(_work, slices):
            res += r; print(f"  recorded {len(res)}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    ok = [r for r in res if r["clean"]]
    print(f"replays clean again: {len(ok)}/{len(res)}; not reproduced: {sorted(r['scenario'] for r in res if not r['clean'])}", flush=True)
    keys = list(ok[0]["obs"].keys())
    pack = {f"obs_{k}": np.concatenate([r["obs"][k] for r in ok]) for k in keys}
    pack.update({f"next_obs_{k}": np.concatenate([r["next_obs"][k] for r in ok]) for k in keys})
    pack.update(act=np.concatenate([r["act"] for r in ok]), rew=np.concatenate([r["rew"] for r in ok]), done=np.concatenate([r["done"] for r in ok]),
                scenario=np.concatenate([np.full(r["n"], r["scenario"]) for r in ok]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.out, **pack)
    json.dump({"scenarios": sorted(r["scenario"] for r in ok), "ckpt": {str(r["scenario"]): r["ckpt"] for r in ok}, "decisions": int(len(pack["act"]))},
              open(a.out.replace(".npz", ".json"), "w"))
    print(f"saved {a.out}: {len(ok)} flights, {len(pack['act'])} decisions", flush=True)
