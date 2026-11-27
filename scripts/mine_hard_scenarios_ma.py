"""Mine multi-agent episodes the student loses but an MA teacher setting flies better (GPU FastSimMA only, no BlueSky).

    python scripts/mine_hard_scenarios_ma.py --seeds 200001                    # one seed (timing)
    python scripts/mine_hard_scenarios_ma.py --seeds 200001 200002 200003      # all three (finished seeds are reused)

Per seed (1000 episodes x 10 aircraft from materialize_ma(n, seed)):
  1. the student (deterministic argmax, the replica_score_ma loop of train_student_ma.py) flies every episode in FastSimMA
     with its route-feature field runs/cache/planner_grids_ma<seed>_cw<w>.pt (as pathfield.ma_cache_for, for this seed);
     per flight: clean flag and failure flags (intrusion / restricted / sector / no_goal);
  2. on the episodes with at least one non-clean student flight the prioritised FastPlannerMA teacher flies the settings
     of train_student_ma.CONFIGS in --configs order; a setting is only run on the episodes the earlier settings have not
     yet flown 10/10 clean. The teacher caches of those settings ("OLD" = 0.5 NM inflation, no clearance weight; "NEW" =
     i02: 0.2 NM inflation, 0.25 NM sector margin) exist only for seed 42, so their cost-to-go fields are built here on
     the CPU for the student-failed episodes only, with exactly the build_ma_cache.py arguments; the static grids do not
     depend on those arguments and are taken from the seed's cw2 cache;
  3. teacher-better = the best setting has more clean flights than the student (ties -> earliest in --prefer).

Outputs (runs/mine/):
  ma_hard.json            teacher-better episodes (seed, episode, scenario_id, student / best-teacher clean counts, best
                          setting, per-flight student and teacher failure types, clean count of every setting tried)
  ma_mining_summary.json  per seed and overall: student clean flight %, teacher-better episodes, flights gained, failure mix
  ma_hard_assign.csv      row k = k-th scenario of ma_hard.pkl -> teacher setting (first data column, as the --assign CSVs
                          are read: index_col=0, iloc[:, 0]), plus seed / seed_episode / scenario_id columns
  ma_hard.pkl             list of core.scenario.Scenario (each with a mine_info dict), same order as the CSV
  seeds_ma/seed_<s>.json  per-seed raw results incl. all student-loss episodes (a rerun skips finished seeds)
runs/cache/mine/planner_grids_ma_hard_{old,i02,cw2}.pt: build_ma_cache.py-format caches holding only the teacher-better
  episodes (the two teacher field variants and the student's route field), to be merged with the seed-42 caches.
"""
from __future__ import annotations
import argparse, csv, json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch

FORBIDDEN = {42, 7, 2024}
TYPES = ("intrusion", "restricted", "sector", "no_goal")
CACHE_VARIANTS = {   # train_student_ma cache path -> (tag, build_ma_cache.py arguments that produced it, docs/REPRODUCE.md)
    "runs/cache/planner_grids_ma42.pt": ("old", dict(inflate=0.5, sector_margin=0.5, clear_weight=0.0)),
    "runs/cache/planner_grids_ma42_i02.pt": ("i02", dict(inflate=0.2, sector_margin=0.25, clear_weight=0.0)),
}


def flight_types(r):
    t = []
    if r["intrusion_events"] > 0: t.append("intrusion")
    if r["restricted_area_events"] > 0: t.append("restricted")
    if r["sector_exit_events"] > 0: t.append("sector")
    if not r["reached"]: t.append("no_goal")
    return t


def primary(types):
    return types[0] if types else "clean"


@torch.no_grad()
def fly(sim, scenarios, act_fn, on_reset=None):
    """Fly every scenario once (groups refill as episodes end); returns per episode its 10 group_metrics rows."""
    n = len(scenarios); A = sim.A; sim.set_scenarios(scenarios); ep_of = {}; out = [None] * n

    def assign(groups):
        base = sim.ma_cursor; sim.reset_groups(groups)
        for i, g in enumerate(groups):
            ep_of[g] = base + i if base + i < n else None
        slots = torch.as_tensor([g * A + k for g in groups for k in range(A)], device=sim.dev)
        sim._ctx = sim.compute_context(); sim.reset_reward_state(slots)
        if on_reset is not None:
            on_reset(slots)
    assign(list(range(sim.G)))
    while any(v is not None for v in ep_of.values()):
        sim.step(act_fn())
        fin = [g for g in sim.finished_groups().tolist() if ep_of.get(g) is not None]
        for g in fin:
            out[ep_of[g]] = sim.group_metrics(g)
        if fin:
            assign(fin)
    return out


def _ctg_one(args):
    """The 10 cost-to-go fields of one scenario, exactly as scripts/build_ma_cache.py builds them."""
    s, kw = args
    from atc_agent.geometry import HazardField, Polygon2D, latlon_to_nm
    from atc_agent.planner import DistanceField
    c = np.asarray(s.center, float)
    hz = HazardField(c, [Polygon2D.from_latlon(c, o.vertices) for o in s.obstacles], Polygon2D.from_latlon(c, s.sector), 5.0)
    out = []
    for ag in s.agents:
        gx, gy = latlon_to_nm(c, *ag.goal)
        df = DistanceField(hz, (float(gx), float(gy)), cell_nm=1.0, inflate_nm=kw["inflate"], sector_margin_nm=kw["sector_margin"],
                           clear_weight=kw["clear_weight"], clear_sigma_nm=2.0)
        out.append((np.nan_to_num(np.asarray(df.dist, np.float32), posinf=1e4, neginf=-1e4), (df.x0, df.y0)))
    return out


def pad2(g, nX, nY):
    """Edge-replicating pad of the last two dims (as build_ma_cache.py)."""
    a_, b_ = g.shape[-2], g.shape[-1]; assert a_ <= nX and b_ <= nY
    out = torch.empty(*g.shape[:-2], nX, nY, dtype=g.dtype)
    out[..., :a_, :b_] = g; out[..., a_:, :b_] = g[..., a_ - 1:a_, :]; out[..., :a_, b_:] = g[..., :, b_ - 1:b_]
    out[..., a_:, b_:] = g[..., a_ - 1:a_, b_ - 1:b_]
    return out


def build_subset_cache(scs, ids, full, kw, workers):
    """build_ma_cache.py-format cache for the scenarios `scs`: static grids from `full` (same seed), ctg built with kw."""
    A = int(full["n_agents"]); pos = {sid: k for k, sid in enumerate(full["ids"])}; rows = [pos[i] for i in ids]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_ctg_one, [(s, kw) for s in scs]))
    else:
        res = [_ctg_one((s, kw)) for s in scs]
    flat = [f for r in res for f in r]
    nX = max(full["ctg"].shape[1], max(f[0].shape[0] for f in flat)); nY = max(full["ctg"].shape[2], max(f[0].shape[1] for f in flat))
    ctg = torch.stack([pad2(torch.from_numpy(f[0]).to(torch.float16), nX, nY) for f in flat])
    return dict(static=full["static"][rows].clone(), origin_static=full["origin_static"][rows].clone(), cell_static=full["cell_static"],
                ctg=ctg, origin_ctg=torch.tensor([f[1] for f in flat]), cell_ctg=1.0, ids=list(ids), n_agents=A)


def subset_of(full, ids):
    A = int(full["n_agents"]); pos = {sid: k for k, sid in enumerate(full["ids"])}; rows = [pos[i] for i in ids]
    crow = [r * A + a for r in rows for a in range(A)]
    return dict(static=full["static"][rows].clone(), origin_static=full["origin_static"][rows].clone(), cell_static=full["cell_static"],
                ctg=full["ctg"][crow].clone(), origin_ctg=full["origin_ctg"][crow].clone(), cell_ctg=full["cell_ctg"], ids=list(ids), n_agents=A)


def concat_caches(parts):
    nX = max(p["ctg"].shape[1] for p in parts); nY = max(p["ctg"].shape[2] for p in parts)
    sX = max(p["static"].shape[2] for p in parts); sY = max(p["static"].shape[3] for p in parts)
    return dict(static=torch.cat([pad2(p["static"], sX, sY) for p in parts]), origin_static=torch.cat([p["origin_static"] for p in parts]),
                cell_static=parts[0]["cell_static"], ctg=torch.cat([pad2(p["ctg"], nX, nY) for p in parts]),
                origin_ctg=torch.cat([p["origin_ctg"] for p in parts]), cell_ctg=parts[0]["cell_ctg"],
                ids=sum((p["ids"] for p in parts), []), n_agents=parts[0]["n_agents"])


def gpu_mb():
    return round(torch.cuda.max_memory_allocated() / 2 ** 20)


def mine_seed(seed, a, pol, seed_dir, cache_dir):
    from atc_agent.config import RewardConfig
    from atc_agent.evaluation import scenario_id
    from atc_agent.fastplanner_ma import FastPlannerMA
    from atc_agent.fastsim_ma import FastSimMA
    from evaluate_ma import materialize_ma
    from train_student_ma import CONFIGS
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    sc = materialize_ma(a.n, seed); ids = [scenario_id(s) for s in sc]
    w = float(getattr(pol.obs_cfg, "path_clear_weight", 0.0))
    full_path = f"runs/cache/planner_grids_ma{seed}_cw{w:g}.pt"
    full = torch.load(full_path)
    assert list(full["ids"][:a.n]) == ids, f"{full_path} does not hold materialize_ma({a.n}, {seed})"
    # 1. student
    sim = FastSimMA(a.groups, device="cuda", obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg, reward_cfg=RewardConfig())
    if pol.obs_cfg.path_fan:
        sim.attach_path_field({k: v for k, v in full.items() if k != "static"})
    act = lambda: pol.model.to_competition_action(pol.model.logits(sim.observe()).argmax(1), pol.action_cfg)
    s_rows = fly(sim, sc, act)
    del sim; torch.cuda.empty_cache()
    t_student = time.time() - t0; mem_student = gpu_mb()
    s_types = [[flight_types(r) for r in rows] for rows in s_rows]
    s_clean = np.array([sum(not t for t in ft) for ft in s_types])
    failed = [int(i) for i in np.nonzero(s_clean < 10)[0]]
    print(f"[mine-ma] seed {seed}: student {int(s_clean.sum())}/{10 * a.n} clean flights, {len(failed)} episodes with a loss "
          f"({t_student:.0f}s, peak {mem_student} MB)", flush=True)
    # 2. teacher caches for the failed episodes (cost-to-go built on the CPU)
    t1 = time.time(); sub = [sc[i] for i in failed]; sub_ids = [ids[i] for i in failed]
    names = list(a.configs); need = {CONFIGS[n]["cache"] for n in names}; caches = {}
    for path in sorted(need):
        tag, kw = CACHE_VARIANTS[path]; cp = cache_dir / f"ma_grids_seed{seed}_{tag}.pt"
        c = torch.load(cp) if cp.exists() else None
        if c is None or c["ids"] != sub_ids:
            c = build_subset_cache(sub, sub_ids, full, kw, a.build_workers); torch.save(c, cp)
        caches[path] = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in c.items()}
    torch.save(subset_of(full, sub_ids), cache_dir / f"ma_grids_seed{seed}_cw{w:g}.pt")
    del full
    t_cache = time.time() - t1
    print(f"  teacher fields for {len(sub)} episodes: {t_cache:.0f}s", flush=True)
    # 3. teacher settings, in order, on the episodes not yet flown 10/10 clean
    t2 = time.time(); per_set = {n: [None] * len(sub) for n in names}; t_types = {n: [None] * len(sub) for n in names}
    best = np.full(len(sub), -1); todo = list(range(len(sub))); timing_set = {}
    for n in names:
        todo = [k for k in todo if best[k] < 10]
        if not todo:
            break
        ts = time.time()
        sim = FastSimMA(min(a.groups, len(todo)), device="cuda")
        fp = FastPlannerMA(sim, caches[CONFIGS[n]["cache"]], env_chunk=a.chunk, **{k: v for k, v in CONFIGS[n].items() if k != "cache"})
        rows = fly(sim, [sub[k] for k in todo], lambda: fp.act()[0], on_reset=fp.reset_envs)
        for j, k in enumerate(todo):
            ft = [flight_types(r) for r in rows[j]]; c = sum(not t for t in ft)
            per_set[n][k] = c; t_types[n][k] = [primary(t) for t in ft]; best[k] = max(best[k], c)
        del sim, fp; torch.cuda.empty_cache()
        timing_set[n] = dict(episodes=len(todo), s=round(time.time() - ts, 1))
        print(f"  teacher {n:>9}: {len(todo)} episodes, {sum(per_set[n][k] for k in todo)} clean flights "
              f"({time.time() - ts:.0f}s, peak {gpu_mb()} MB)", flush=True)
    t_teacher = time.time() - t2
    del caches; torch.cuda.empty_cache()
    hard = []
    for k, i in enumerate(failed):
        tried = {n: per_set[n][k] for n in names if per_set[n][k] is not None}
        top = max(tried.values())
        bn = min((n for n in tried if tried[n] == top), key=lambda n: a.prefer.index(n) if n in a.prefer else 99)
        hard.append(dict(seed=seed, episode=i, scenario_id=ids[i], student_clean=int(s_clean[i]), teacher_clean=int(top), best_setting=bn,
                         gain=int(top - s_clean[i]), student_flights=[primary(t) for t in s_types[i]],
                         student_flags=s_types[i], teacher_flights=t_types[bn][k], per_setting=tried))
    better = [h for h in hard if h["gain"] > 0]
    mix = lambda eps, key: {t: sum(f == t for h in eps for f in h[key]) for t in TYPES}
    rec = dict(seed=seed, n=a.n, flights=10 * a.n, student_clean_flights=int(s_clean.sum()),
               student_clean_pct=round(100.0 * s_clean.sum() / (10 * a.n), 3), student_clean_episodes=int((s_clean == 10).sum()),
               student_episodes_with_loss=len(failed),
               student_fail_primary={t: sum(primary(ft) == t for e in s_types for ft in e) for t in TYPES},
               student_fail_flags={t: sum(t in ft for e in s_types for ft in e) for t in TYPES},
               student_clean_flights_on_loss_eps=int(s_clean[failed].sum()) if failed else 0,
               teacher_best_clean_flights_on_loss_eps=int(best.sum()) if len(sub) else 0,
               teacher_better_episodes=len(better), teacher_tie_episodes=sum(h["gain"] == 0 for h in hard),
               teacher_worse_episodes=sum(h["gain"] < 0 for h in hard), flights_gained=sum(h["gain"] for h in better),
               teacher_better_student_fail_primary=mix(better, "student_flights"),
               teacher_better_teacher_fail_primary=mix(better, "teacher_flights"),
               teacher_better_by_setting={n: sum(h["best_setting"] == n for h in better) for n in names},
               replica_clean_pct_if_teacher_better_fixed=round(100.0 * (s_clean.sum() + sum(h["gain"] for h in better)) / (10 * a.n), 3),
               timing_s=dict(student=round(t_student, 1), cache_build=round(t_cache, 1), teacher=round(t_teacher, 1),
                             teacher_per_setting=timing_set, total=round(time.time() - t0, 1)),
               gpu_peak_mb=gpu_mb())
    (seed_dir / f"seed_{seed}.json").write_text(json.dumps(dict(summary=rec, episodes=hard), indent=1))
    return rec


def main():
    from train_student_ma import CONFIGS
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ma_final.pt")
    p.add_argument("--seeds", type=int, nargs="+", default=[200001, 200002, 200003])
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--groups", type=int, default=100, help="parallel episodes in FastSimMA (x10 aircraft)")
    p.add_argument("--chunk", type=int, default=128, help="FastPlannerMA env chunk (eval_ma_teacher.py default)")
    p.add_argument("--configs", nargs="+", default=["before", "time", "both", "time_h240", "time_h300", "g4", "g6", "g8", "g4h300", "bothg4"],
                   help="teacher settings (train_student_ma.CONFIGS) in the order they are tried")
    p.add_argument("--prefer", nargs="+", default=["time", "before", "both", "time_h240", "time_h300", "g4", "g6", "g4h300", "g8", "bothg4"],
                   help="tie-break order for the best setting (time first, as portfolio_time_first_assign.csv)")
    p.add_argument("--build-workers", type=int, default=4, help="CPU processes for the teacher cost-to-go fields")
    p.add_argument("--out-dir", default="runs/mine"); p.add_argument("--cache-dir", default="runs/cache/mine")
    a = p.parse_args()
    bad = FORBIDDEN & set(a.seeds); assert not bad, f"forbidden seeds {bad}"
    assert all(n in CONFIGS for n in a.configs)
    from atc_agent.student import StudentPolicy
    out = Path(a.out_dir); seed_dir = out / "seeds_ma"; seed_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(a.cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    pol = StudentPolicy(a.model, device="cuda")
    T0 = time.time(); recs = []
    for s in a.seeds:
        f = seed_dir / f"seed_{s}.json"
        if f.exists() and json.loads(f.read_text())["summary"]["n"] == a.n:
            recs.append(json.loads(f.read_text())["summary"]); print(f"[mine-ma] seed {s}: done earlier", flush=True); continue
        r = mine_seed(s, a, pol, seed_dir, cache_dir); recs.append(r)
        print(f"[mine-ma] seed {s}: student {r['student_clean_pct']}% clean flights, teacher-better {r['teacher_better_episodes']} "
              f"episodes (+{r['flights_gained']} flights)  {r['timing_s']}  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    # collect
    from evaluate_ma import materialize_ma
    hard, scen, parts = [], [], {}
    for r in recs:
        eps = [h for h in json.loads((seed_dir / f"seed_{r['seed']}.json").read_text())["episodes"] if h["gain"] > 0]
        if not eps:
            continue
        hard += eps; sc = materialize_ma(r["n"], r["seed"]); want = [h["scenario_id"] for h in eps]
        for h in eps:
            s_ = sc[h["episode"]]
            s_.mine_info = {k: h[k] for k in ("seed", "episode", "scenario_id", "student_clean", "teacher_clean", "best_setting")}
            scen.append(s_)
        for cp in sorted(cache_dir.glob(f"ma_grids_seed{r['seed']}_*.pt")):
            parts.setdefault(cp.stem.split("_")[-1], []).append(subset_of(torch.load(cp), want))
    (out / "ma_hard.json").write_text(json.dumps(hard, indent=1))
    pickle.dump(scen, open(out / "ma_hard.pkl", "wb"))
    with open(out / "ma_hard_assign.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["episode", "setting", "seed", "seed_episode", "scenario_id"])
        for k, h in enumerate(hard):
            wr.writerow([k, h["best_setting"], h["seed"], h["episode"], h["scenario_id"]])
    hard_caches = {}
    for tag, ps in parts.items():
        cp = cache_dir / f"planner_grids_ma_hard_{tag}.pt"; torch.save(concat_caches(ps), cp); hard_caches[tag] = str(cp)
    S = lambda k: sum(r[k] for r in recs)
    TY = lambda k: {t: sum(r[k][t] for r in recs) for t in TYPES}
    tot = dict(seeds=[r["seed"] for r in recs], episodes=S("n"), flights=S("flights"), student_clean_flights=S("student_clean_flights"),
               student_clean_pct=round(100.0 * S("student_clean_flights") / S("flights"), 3), student_clean_episodes=S("student_clean_episodes"),
               student_episodes_with_loss=S("student_episodes_with_loss"), student_fail_primary=TY("student_fail_primary"),
               student_fail_flags=TY("student_fail_flags"), teacher_better_episodes=S("teacher_better_episodes"),
               teacher_tie_episodes=S("teacher_tie_episodes"), teacher_worse_episodes=S("teacher_worse_episodes"),
               flights_gained=S("flights_gained"),
               replica_clean_pct_if_teacher_better_fixed=round(100.0 * (S("student_clean_flights") + S("flights_gained")) / S("flights"), 3),
               teacher_better_student_fail_primary=TY("teacher_better_student_fail_primary"),
               teacher_better_teacher_fail_primary=TY("teacher_better_teacher_fail_primary"),
               teacher_better_by_setting={n: sum(h["best_setting"] == n for h in hard) for n in a.configs},
               gain_histogram={str(g): sum(h["gain"] == g for h in hard) for g in sorted({h["gain"] for h in hard})},
               wall_min=round((time.time() - T0) / 60, 1), hard_caches=hard_caches)
    summary = dict(model=a.model, configs=a.configs, prefer=a.prefer, groups=a.groups, per_seed=recs, overall=tot)
    (out / "ma_mining_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(tot, indent=1), flush=True)


if __name__ == "__main__":
    main()
