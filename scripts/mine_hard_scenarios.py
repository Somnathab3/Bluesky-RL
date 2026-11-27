"""Mine avoidable single-agent failures on fresh generator seeds (GPU only, no BlueSky).

    python scripts/mine_hard_scenarios.py --seeds 100001 --n 200            # timing test
    python scripts/mine_hard_scenarios.py                                   # seeds 100001..100020, 1000 each

Per seed:
  1. the student (argmax, deterministic) flies all n scenarios in the FastSim replica, same loop as
     scripts/train_student.py replica_score;
  2. the GPU FastPlanner teacher flies the scenarios the student failed (doomed ones skipped: lost before
     the first command). Teacher = a small portfolio as in runs/portfolio (assign_gpu): horizon 160 s on the
     0.5 NM inflated grids first, then horizon 300 s on the scenarios h160 still fails. A scenario counts as
     teacher-clean if any portfolio member flies it clean; the member is recorded;
  3. student-fail & teacher-clean = avoidable -> runs/mine/sa_hard.pkl.

The static planner grids are built only for the student-failed, non-doomed scenarios
(runs/cache/mine/grids_seed<seed>.pt); at the end the avoidable ones are collected into
runs/cache/mine/planner_grids_sa_hard.pt. Training with --pool-extra runs/mine/sa_hard.pkl needs a --cache that
holds these ids too, e.g.
    python scripts/merge_planner_caches.py runs/cache/planner_grids_seed42.pt runs/cache/mine/planner_grids_sa_hard.pt \
        --out runs/cache/mine/planner_grids_seed42_sa_hard.pt

sa_hard.pkl is a plain list of core.scenario.Scenario (the --pool-extra format); each object also carries a
`mine_info` dict (seed, index, scenario_id, failure type, teacher member). scenario_id() hashes dataclass
fields only, so the extra attribute does not change ids. The same info is in sa_hard_meta.json.
Per-seed results are written to runs/mine/seeds/ as they finish; a rerun skips finished seeds.

Opt-in (defaults unchanged):
  --tag r2          output files get a suffix: runs/mine/sa_hard_r2.pkl, sa_hard_meta_r2.json, sa_mining_summary_r2.json,
                    runs/mine/seeds_r2/, runs/cache/mine/planner_grids_sa_hard_r2.pt (the round-1 seeds 100001..100020
                    are then refused as well);
  --goal-time-also  after the plain horizons, retry what still fails with FastPlanner goal_time=True at the same
                    horizons (members "h160gt", "h300gt").
Round 2:
    python scripts/mine_hard_scenarios.py --model runs/student_v15.pt --seeds $(seq 100021 100040) --tag r2 --goal-time-also
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch

from atc_agent.config import ReplayConfig, RewardConfig
from atc_agent.evaluation import materialize, scenario_id
from atc_agent.fastplanner import FastPlanner, build_grid_cache
from atc_agent.fastsim import FastSim
from atc_agent.student import StudentPolicy

FORBIDDEN = {42, 7, 2024, 1042, 2042, 3042, 5042, 7042, 9042, 314159, 271828}
ROUND1 = set(range(100001, 100021))
TYPES = ("intrusion", "restricted", "sector", "no_goal")


def outcome(sim):
    intr = (sim.m_intr_ev > 0).cpu().numpy(); rest = (sim.m_rest_ev > 0).cpu().numpy()
    sect = (sim.m_sec_ev > 0).cpu().numpy(); reached = sim.reached.cpu().numpy()
    clean = reached & ~intr & ~rest & ~sect
    return clean, dict(intrusion=intr, restricted=rest, sector=sect, no_goal=~reached)


def primary_type(flags, i):
    for t in TYPES:
        if flags[t][i]:
            return t
    return "clean"


def new_sim(n):
    return FastSim(n, replay_cfg=ReplayConfig(enabled=False, skip_doomed=False), device="cuda")


def start(sim, scenarios):
    n = len(scenarios)
    sim.set_scenarios(scenarios); sim.reset_envs(list(range(n)))
    sim._ctx = sim.compute_context(); sim.reset_reward_state(torch.arange(n, device=sim.dev))


@torch.no_grad()
def fly_student(pol, scenarios):
    n = len(scenarios)
    sim = FastSim(n, obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg, reward_cfg=RewardConfig(),
                  replay_cfg=ReplayConfig(enabled=False, skip_doomed=False), device="cuda")
    start(sim, scenarios)
    done = torch.zeros(n, dtype=torch.bool, device=sim.dev)
    while not bool(done.all()):
        obs = sim.observe()
        idx = pol.model.logits(obs).argmax(dim=1)
        a = pol.model.to_competition_action(idx, sim.ac)
        _, te, tr = sim.step(a); done |= (te | tr)
    out = outcome(sim); ft = sim.t.cpu().numpy(); del sim
    return out + (ft,)


@torch.no_grad()
def fly_teacher(scenarios, cache, horizon, chunk, goal_time=False):
    n = len(scenarios)
    sim = new_sim(n); start(sim, scenarios)
    fp = FastPlanner(sim, cache, horizon_s=horizon, env_chunk=chunk, goal_time=goal_time)
    done = torch.zeros(n, dtype=torch.bool, device=sim.dev)
    while not bool(done.all()):
        act, _ = fp.act(); _, te, tr = sim.step(act); done |= (te | tr)
    out = outcome(sim); del sim, fp
    return out


def mine_seed(seed, a, pol, seed_dir, cache_dir):
    t0 = time.time()
    sc, man = materialize(a.n, seed, 10, 5)
    doomed = np.asarray(man["doomed"], bool)
    s_clean, s_flags, s_ft = fly_student(pol, sc)
    t_student = time.time() - t0
    failed = np.nonzero(~s_clean)[0]
    fail_nd = [int(i) for i in failed if not doomed[i]]
    rec = dict(seed=seed, n=a.n, doomed=int(doomed.sum()), student_clean=int(s_clean.sum()),
               student_failed=int(len(failed)), student_failed_doomed=int(doomed[failed].sum()),
               student_failed_nondoomed=len(fail_nd),
               student_fail_flags={t: int(s_flags[t][failed].sum()) for t in TYPES},
               student_fail_primary={t: int(sum(primary_type(s_flags, i) == t for i in failed)) for t in TYPES},
               student_fail_nondoomed_primary={t: int(sum(primary_type(s_flags, i) == t for i in fail_nd)) for t in TYPES},
               student_timeouts=int(s_flags["no_goal"].sum()), student_timeouts_nondoomed=int(s_flags["no_goal"][~doomed].sum()),
               student_mean_flight_s=round(float(s_ft.mean()), 1),
               student_mean_flight_reached_s=round(float(s_ft[~s_flags["no_goal"]].mean()), 1) if (~s_flags["no_goal"]).any() else None)
    # teacher on student-failed, non-doomed scenarios
    t1 = time.time()
    sub = [sc[i] for i in fail_nd]
    cache_path = cache_dir / f"grids_seed{seed}.pt"
    teacher_ok = np.zeros(len(sub), bool); member = [None] * len(sub); t_flags_last = None
    if sub:
        if not cache_path.exists():
            build_grid_cache(sub, str(cache_path), verbose=False)
        t_cache = time.time() - t1
        cache = torch.load(cache_path)
        todo = np.arange(len(sub))
        members = [(h, False) for h in a.horizons] + ([(h, True) for h in a.horizons] if a.goal_time_also else [])
        for h, gt in members:
            name = f"h{int(h)}" + ("gt" if gt else "")
            if todo.size == 0:
                break
            c, fl = fly_teacher([sub[k] for k in todo], cache, h, a.chunk, goal_time=gt)
            for j, k in enumerate(todo):
                if c[j]:
                    teacher_ok[k] = True; member[k] = name
            rec[f"teacher_tried_{name}"] = int(len(todo))
            rec[f"teacher_clean_{name}"] = int(c.sum())
            t_flags_last = {t: int(fl[t][~c].sum()) for t in TYPES}
            todo = todo[~c]
        del cache
    else:
        t_cache = 0.0
    rec["teacher_clean_on_student_failed"] = int(teacher_ok.sum())
    rec["teacher_fail_flags_on_student_failed"] = t_flags_last or {t: 0 for t in TYPES}
    hard, meta = [], []
    for k, i in enumerate(fail_nd):
        if teacher_ok[k]:
            info = dict(seed=seed, index=i, scenario_id=scenario_id(sc[i]), failure=primary_type(s_flags, i),
                        flags=[t for t in TYPES if s_flags[t][i]], teacher=member[k])
            meta.append(info); hard.append(sc[i])
    rec["avoidable"] = len(hard)
    rec["avoidable_primary"] = {t: sum(m["failure"] == t for m in meta) for t in TYPES}
    rec["avoidable_flags"] = {t: sum(t in m["flags"] for m in meta) for t in TYPES}
    rec["avoidable_by_teacher_primary"] = {h: {t: sum(m["failure"] == t for m in meta if m["teacher"] == h) for t in TYPES}
                                           for h in sorted({m["teacher"] for m in meta})}
    rec["timing_s"] = dict(student=round(t_student, 1), cache=round(t_cache, 1),
                           teacher=round(time.time() - t1 - t_cache, 1), total=round(time.time() - t0, 1))
    rec["cache_mb"] = round(cache_path.stat().st_size / 1e6, 1) if cache_path.exists() else 0.0
    (seed_dir / f"seed_{seed}.json").write_text(json.dumps(dict(summary=rec, hard=meta), indent=1))
    pickle.dump(hard, open(seed_dir / f"seed_{seed}_hard.pkl", "wb"))
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/sa_final.pt")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(100001, 100021)))
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--horizons", type=float, nargs="+", default=[160.0, 300.0], help="teacher portfolio, tried in order")
    p.add_argument("--chunk", type=int, default=256, help="planner env chunk (larger = fewer kernel launches)")
    p.add_argument("--out-dir", default="runs/mine")
    p.add_argument("--cache-dir", default="runs/cache/mine")
    p.add_argument("--budget-min", type=float, default=None, help="stop starting new seeds once the projected end exceeds this")
    p.add_argument("--keep-seed-caches", action="store_true", help="keep the per-seed grid caches after collecting the hard one")
    p.add_argument("--tag", default=None, help="suffix for all output files (e.g. r2 -> sa_hard_r2.pkl, seeds_r2/); also refuses the round-1 seeds")
    p.add_argument("--goal-time-also", action="store_true", help="add goal_time=True members after the plain horizons, same horizons")
    a = p.parse_args()
    bad = (FORBIDDEN | (ROUND1 if a.tag else set())) & set(a.seeds); assert not bad, f"forbidden seeds {bad}"
    sfx = f"_{a.tag}" if a.tag else ""
    out = Path(a.out_dir); seed_dir = out / f"seeds{sfx}"; seed_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(a.cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    pol = StudentPolicy(a.model, device="cuda")
    T0 = time.time(); recs = []
    for k, s in enumerate(a.seeds):
        f = seed_dir / f"seed_{s}.json"
        if f.exists() and json.loads(f.read_text())["summary"]["n"] == a.n:
            recs.append(json.loads(f.read_text())["summary"]); print(f"[mine] seed {s}: done earlier", flush=True); continue
        if a.budget_min is not None and recs:
            per = (time.time() - T0) / max(1, sum(r.get("_ran", False) for r in recs))
            if (time.time() - T0 + per) / 60 > a.budget_min:
                print(f"[mine] budget reached, stopping before seed {s}", flush=True); break
        r = mine_seed(s, a, pol, seed_dir, cache_dir); r["_ran"] = True; recs.append(r)
        print(f"[mine] seed {s}: student clean {r['student_clean']}/{r['n']} (doomed {r['doomed']}), failed non-doomed "
              f"{r['student_failed_nondoomed']}, teacher clean {r['teacher_clean_on_student_failed']}, avoidable {r['avoidable']} "
              f"{r['avoidable_primary']}  times {r['timing_s']}  cache {r['cache_mb']} MB  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    for r in recs:
        r.pop("_ran", None)
    # collect
    hard, meta = [], []
    for r in recs:
        s = r["seed"]
        h = pickle.load(open(seed_dir / f"seed_{s}_hard.pkl", "rb")); m = json.loads((seed_dir / f"seed_{s}.json").read_text())["hard"]
        for sc_, mi in zip(h, m):
            sc_.mine_info = mi; hard.append(sc_); meta.append(mi)
    pickle.dump(hard, open(out / f"sa_hard{sfx}.pkl", "wb"))
    (out / f"sa_hard_meta{sfx}.json").write_text(json.dumps(meta, indent=1))
    # hard-only grid cache from the per-seed caches
    hard_cache = cache_dir / f"planner_grids_sa_hard{sfx}.pt"
    if meta:
        want = {m["scenario_id"] for m in meta}; parts = []
        for r in recs:
            cp = cache_dir / f"grids_seed{r['seed']}.pt"
            if not cp.exists():
                continue
            c = torch.load(cp); keep = [i for i, sid in enumerate(c["ids"]) if sid in want]
            parts.append(dict(grids=c["grids"][keep], origin=c["origin"][keep], ids=[c["ids"][i] for i in keep], cell=c["cell"]))
        nx = max(q["grids"].shape[2] for q in parts); ny = max(q["grids"].shape[3] for q in parts); gs = []
        for q in parts:
            g = q["grids"]; S, _, a_, b_ = g.shape; o = torch.empty(S, 3, nx, ny, dtype=g.dtype); o[:, :, :a_, :b_] = g
            o[:, :, a_:, :b_] = g[:, :, a_ - 1:a_, :]; o[:, :, :a_, b_:] = g[:, :, :, b_ - 1:b_]; o[:, :, a_:, b_:] = g[:, :, a_ - 1:a_, b_ - 1:b_]
            gs.append(o)
        torch.save(dict(grids=torch.cat(gs), origin=torch.cat([q["origin"] for q in parts]), cell=parts[0]["cell"],
                        ids=sum((q["ids"] for q in parts), [])), hard_cache)
        if not a.keep_seed_caches:
            for r in recs:
                (cache_dir / f"grids_seed{r['seed']}.pt").unlink(missing_ok=True)
    tot = dict(seeds=[r["seed"] for r in recs], n=sum(r["n"] for r in recs), doomed=sum(r["doomed"] for r in recs),
               student_clean=sum(r["student_clean"] for r in recs), student_failed=sum(r["student_failed"] for r in recs),
               student_failed_nondoomed=sum(r["student_failed_nondoomed"] for r in recs),
               teacher_clean_on_student_failed=sum(r["teacher_clean_on_student_failed"] for r in recs),
               avoidable=len(meta),
               avoidable_primary={t: sum(m["failure"] == t for m in meta) for t in TYPES},
               avoidable_flags={t: sum(t in m["flags"] for m in meta) for t in TYPES},
               avoidable_by_teacher={h: sum(m["teacher"] == h for m in meta) for h in sorted({m["teacher"] for m in meta})},
               student_fail_primary={t: sum(r["student_fail_primary"][t] for r in recs) for t in TYPES},
               student_fail_flags={t: sum(r["student_fail_flags"][t] for r in recs) for t in TYPES},
               teacher_fail_flags_on_student_failed={t: sum(r["teacher_fail_flags_on_student_failed"][t] for r in recs) for t in TYPES},
               avoidable_by_teacher_primary={h: {t: sum(m["failure"] == t for m in meta if m["teacher"] == h) for t in TYPES}
                                             for h in sorted({m["teacher"] for m in meta})},
               student_fail_nondoomed_primary={t: sum(r.get("student_fail_nondoomed_primary", {}).get(t, 0) for r in recs) for t in TYPES},
               student_timeouts=sum(r.get("student_timeouts", 0) for r in recs),
               student_timeouts_nondoomed=sum(r.get("student_timeouts_nondoomed", 0) for r in recs),
               wall_min=round((time.time() - T0) / 60, 1),
               hard_cache=str(hard_cache) if meta else None,
               hard_cache_mb=round(hard_cache.stat().st_size / 1e6, 1) if meta and hard_cache.exists() else 0.0)
    summary = dict(model=a.model, teacher_horizons=a.horizons, goal_time_also=a.goal_time_also, tag=a.tag, per_seed=recs, overall=tot)
    (out / f"sa_mining_summary{sfx}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(tot, indent=1), flush=True)


if __name__ == "__main__":
    main()
