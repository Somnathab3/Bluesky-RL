"""Multi-agent teacher-student training: discrete SAC + KL anchor on the 10-aircraft replica (FastSimMA).

One shared network flies every aircraft from its own observation (the same 63-candidate student as the single-agent
entry). The teacher is the per-episode portfolio of multi-agent planner settings (runs/ma_diag/portfolio_all_assign.csv,
99.43% clean in the replica). Only transitions of aircraft still flying are stored; an episode resets when all ten
aircraft have finished. Checkpoints are scored on all 1000 official multi-agent episodes in the replica.

    python scripts/train_student_ma.py --run-name student_ma --init runs/student_v3_4M.pt
"""
from __future__ import annotations
import argparse, pickle, csv, json, os, sys, time
from dataclasses import asdict
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch

from atc_agent.config import ActionConfig, ObsConfig, RewardConfig
from atc_agent.evaluation import scenario_id
from atc_agent.fastplanner_ma import FastPlannerMA
from atc_agent.fastsim_ma import FastSimMA
from atc_agent.observation import ObservationBuilder
from atc_agent.portfolio import PortfolioPlanner
from atc_agent.student import DiscreteSACTrainer
from evaluate_ma import materialize_ma

OLD = "runs/cache/planner_grids_ma42.pt"; NEW = "runs/cache/planner_grids_ma42_i02.pt"
CONFIGS = {   # name -> FastPlannerMA kwargs (the settings evaluated in scripts/eval_ma_teacher.py)
    "before": dict(cache=OLD, horizon_s=160.0),
    "both": dict(cache=NEW, horizon_s=160.0, goal_time=True),
    "time": dict(cache=OLD, horizon_s=160.0, goal_time=True),
    "time_h240": dict(cache=OLD, horizon_s=240.0, goal_time=True),
    "time_h300": dict(cache=OLD, horizon_s=300.0, goal_time=True),
    "g4": dict(cache=OLD, horizon_s=160.0, goal_time=True, w_goal=4.0),
    "g6": dict(cache=OLD, horizon_s=160.0, goal_time=True, w_goal=6.0),
    "g4h300": dict(cache=OLD, horizon_s=300.0, goal_time=True, w_goal=4.0),
    "g8": dict(cache=OLD, horizon_s=160.0, goal_time=True, w_goal=8.0),
    "bothg4": dict(cache=NEW, horizon_s=160.0, goal_time=True, w_goal=4.0),
    # flight-time teacher, assigned only where scripts/select_teacher_eff.py finds it better
    "time_eff": dict(cache=OLD, horizon_s=160.0, goal_time=True, w_goal=4.0, commit_bonus=0.1),
}


def replica_score_ma(sim, trainer, scenarios, act_cfg):
    """Deterministic student on every scenario; returns (clean %, clean flights, flights)."""
    sim.set_scenarios(scenarios); G, A = sim.G, sim.A
    clean = 0; flights = 0; pending = set(); sim.last_rows = []
    def start(groups):
        sim.reset_groups(groups)
        slots = torch.as_tensor([g * A + k for g in groups for k in range(A)], device=sim.dev)
        sim._ctx = sim.compute_context(); sim.reset_reward_state(slots)
        for g in groups:
            if not bool(sim.group_done[g]):
                pending.add(g)
    start(list(range(G))); ret = 0.0
    while pending:
        obs = sim.observe()
        with torch.no_grad():
            idx = trainer.model.logits(obs).argmax(1)
        ret += float(sim.step(trainer.model.to_competition_action(idx, act_cfg))[0].sum())
        fin = [g for g in sim.finished_groups().tolist() if g in pending]
        for g in fin:
            for r in sim.group_metrics(g):
                flights += 1; sim.last_rows.append(r)
                clean += int(bool(r["reached"]) and r["intrusion_events"] == 0 and r["restricted_area_events"] == 0 and r["sector_exit_events"] == 0)
            pending.discard(g)
        if fin:
            start(fin)
    sim.last_return = ret / max(flights, 1)                  # mean training reward per flight
    return 100.0 * clean / max(flights, 1), clean, flights


def hard_update(trainer, B, margin):
    """Large-margin actor step on labelled transitions: the teacher's argmin must win by `margin` logits."""
    obs, _, _, _, _, table, has_label = trainer.buf.sample(B)
    if not bool(has_label.any()):
        return {}
    obs = {k: v[has_label] for k, v in obs.items()}; y = table[has_label].argmin(1)
    lg = trainer.model.logits(obs)
    oh = torch.nn.functional.one_hot(y, lg.shape[1]).float()
    loss = ((lg + margin * (1 - oh)).max(1).values - lg.gather(1, y[:, None])[:, 0]).mean()
    trainer.opt_pi.zero_grad(set_to_none=True); loss.backward(); trainer.opt_pi.step()
    return {"kl": float(loss.detach())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True); p.add_argument("--init", required=True)
    p.add_argument("--groups", type=int, default=205, help="parallel episodes (x10 aircraft)")
    p.add_argument("--total-steps", type=int, default=4_000_000, help="aircraft-decisions")
    p.add_argument("--eval-every", type=int, default=500_000)
    p.add_argument("--kl-tau", type=float, default=0.3); p.add_argument("--kl-weight", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--buffer", type=int, default=1_000_000)
    p.add_argument("--batch-size", type=int, default=4096); p.add_argument("--updates-per-step", type=int, default=4)
    p.add_argument("--label-every", type=int, default=2); p.add_argument("--warmup-steps", type=int, default=20_000)
    p.add_argument("--target-entropy-frac", type=float, default=None)
    p.add_argument("--alpha0", type=float, default=0.05, help="initial SAC entropy weight (the trainer starts at 1.0)")
    p.add_argument("--distill-steps", type=int, default=0, help="first steps: actor learns only the teacher KL (no RL term)")
    p.add_argument("--p-teacher", type=float, default=0.0, help="probability that the teacher flies a decision (state coverage)")
    p.add_argument("--hard-margin", type=float, default=0.0,
                   help="> 0: in the distillation phase train the actor with a large-margin loss on the teacher's argmin "
                        "(DAgger with hard labels) instead of the soft KL target")
    p.add_argument("--assign-final", action="store_true", help="use runs/ma_diag/portfolio_final_assign.csv (99.45%%)")
    p.add_argument("--assign", default="runs/portfolio/ma/portfolio_time_first_assign.csv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--teacher-override", type=json.loads, default={},
                   help='FastPlannerMA kwargs applied to every portfolio setting, e.g. {"commit_bonus": 0.1} (flight-time '
                        'teacher); settings without goal_time keep the distance goal term')
    p.add_argument("--pool-extra", default=None, help="pickle of extra multi-agent scenarios (mine_hard_scenarios_ma.py: runs/mine/ma_hard.pkl)")
    p.add_argument("--extra-assign", default="runs/mine/ma_hard_assign.csv", help="teacher setting per extra scenario (row k = k-th scenario of --pool-extra)")
    p.add_argument("--extra-caches", default="runs/cache/mine/planner_grids_ma_hard",
                   help="prefix of the extra scenarios' caches: <prefix>_old.pt, _i02.pt and _cw2.pt (merged with the seed-42 caches at load time)")
    p.add_argument("--plan-teacher", default=None, help="JSON of per-episode plan sets (build_plan_teacher.py): PlanTeacher replaces the portfolio")
    p.add_argument("--plan-tracks", default=None, help="check_plan_teacher.py --save-tracks npz: label a group by its plan only while on the planned tracks")
    p.add_argument("--plan-gate", type=float, default=1.0, help="NM from the planned track within which the plan labels")
    p.add_argument("--ref-model", default=None, help="frozen network that labels the episodes without a plan (default: --init)")
    p.add_argument("--seed42-weight", type=int, default=1, help="entries of each seed-42 scenario in the pool (balances it against --pool-extra)")
    p.add_argument("--ctde", action="store_true", help="central critics over all aircraft (atc_agent/ctde.py); the actor stays decentralised")
    p.add_argument("--team", type=float, default=0.25, help="--ctde: weight of the other aircraft's mean reward")
    p.add_argument("--critic-warmup", action="store_true", help="without --ctde: during --distill-steps train only the critics")
    p.add_argument("--pool-seed", type=int, nargs="*", default=[], help="--plan-teacher: add the 1000 scenarios of each of these training seeds to the pool")
    p.add_argument("--eval-episodes", type=int, default=1000, help="seed-42 episodes per replica evaluation")
    p.add_argument("--pool-cache", default="../atc_v2/runs/cache/planner_grids_ma{}_cw2.pt", help="--pool-seed: their route-feature fields, {} = seed")
    p.add_argument("--reward", type=json.loads, default={}, help='RewardConfig fields to change, e.g. {"w_margin": 0.5}')
    p.add_argument("--demos", default=None, help="--ctde: npz of recorded decisions kept by a large-margin loss in every actor update")
    p.add_argument("--demo-weight", type=float, default=20.0); p.add_argument("--demo-margin", type=float, default=0.5)
    p.add_argument("--greedy-frac", type=float, default=0.0, help="share of the groups flown by the argmax action (the states evaluation reaches)")
    p.add_argument("--heldout-seed", type=int, default=None, help="training seed outside --pool-seed, scored in the replica at every evaluation")
    p.add_argument("--min-exact", type=float, default=0.999, help="--demos: stop when fewer recorded decisions are reproduced")
    p.add_argument("--ref-42", default=None, help="second frozen anchor network for the seed-42 episodes")
    a = p.parse_args()
    assert not set(a.pool_seed) & {42, 7, 2024, 880013, 1042, 2042, 3042, 5042, 7042, 9042, 314159, 271828, 161803, 141421}, "evaluation seed"
    assert a.heldout_seed not in a.pool_seed and a.heldout_seed not in {42, 7, 2024, 880013, 314159, 271828, 161803, 141421}, "held-out seed"
    assert not a.demos or a.ctde, "--demos needs --ctde"
    assert not a.pool_seed or a.plan_teacher, "--pool-seed needs --plan-teacher"
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = torch.device("cuda")
    run_dir = Path("runs") / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.run_name}"; run_dir.mkdir(parents=True)
    (run_dir / "args.json").write_text(json.dumps(vars(a), indent=1))
    print(f"[student-ma] run dir {run_dir}", flush=True)

    from atc_agent.policy import _dataclass_from
    ck0 = torch.load(a.init, map_location="cpu")
    obs_cfg = _dataclass_from(ObsConfig, ck0["meta"]["obs"]); act_cfg = _dataclass_from(ActionConfig, ck0["meta"]["action"]); rew_cfg = RewardConfig(**a.reward)
    print(f"  observation: route features {'on' if obs_cfg.path_fan else 'off'}", flush=True)
    sc = materialize_ma(1000, 42)
    extra = pickle.load(open(a.pool_extra, "rb")) if a.pool_extra else []
    if a.pool_seed:
        extra = [s for q in a.pool_seed for s in materialize_ma(1000, q)]
    train_pool = list(sc) * max(1, a.seed42_weight) + list(extra)
    if extra:
        print(f"  training pool: {len(sc)} seed-42 episodes x{a.seed42_weight} + {len(extra)} extra = {len(train_pool)} entries", flush=True)
    sim = FastSimMA(a.groups, device="cuda", pool=train_pool, obs_cfg=obs_cfg, action_cfg=act_cfg, reward_cfg=rew_cfg, seed=a.seed)
    A = sim.A; N = sim.N
    if a.plan_teacher:                       # joint-plan teacher (MILP plan sets flown clean on BlueSky) + frozen reference
        from atc_agent.pathfield import ma_cache_for
        from atc_agent.plan_teacher import PlanTeacher
        if obs_cfg.path_fan:
            pc = ma_cache_for(obs_cfg)
            full = torch.load(pc)
            if a.pool_seed:
                from mine_hard_scenarios_ma import concat_caches
                full = concat_caches([full] + [torch.load(a.pool_cache.format(q), map_location="cpu") for q in a.pool_seed + ([a.heldout_seed] if a.heldout_seed else [])])
            path_cache = {k: (v.to(dev) if torch.is_tensor(v) and k != "ctg" else v) for k, v in full.items() if k != "static"}   # ctg stays on the CPU
            print(f"  route-feature field: {pc}", flush=True)
            sim.attach_path_field(path_cache)
        plans = json.load(open(a.plan_teacher))
        fp = PlanTeacher(sim, plans, sc, a.ref_model or a.init, tau=a.kl_tau, gate_nm=a.plan_gate,
                         tracks=np.load(a.plan_tracks) if a.plan_tracks else None, ref2_path=a.ref_42)
        print(f"  plan teacher on {len(plans)} episodes, reference network {a.ref_model or a.init} elsewhere", flush=True)
    else:
        # portfolio teacher: assignment by scenario, expanded to the planner's per-aircraft code (scenario * A + aircraft)
        asg = pd.read_csv("runs/portfolio/ma/portfolio_final_assign.csv" if a.assign_final else a.assign, index_col=0).iloc[:, 0]
        names = list(CONFIGS)
        def load_cache(path, tag):
            c = torch.load(path)
            if extra:                                                      # seed-42 grids + the mined episodes' grids
                from mine_hard_scenarios_ma import concat_caches
                c = concat_caches([c, torch.load(f"{a.extra_caches}_{tag}.pt")])
            return c
        TAGS = {OLD: "old", NEW: "i02"}
        base = {path: load_cache(path, TAGS[path]) for path in {CONFIGS[n]["cache"] for n in names}}
        cache_ids = base[OLD]["ids"]; id_to_k = {sid: k for k, sid in enumerate(cache_ids)}
        per_scen = np.zeros(len(cache_ids), dtype=np.int64)
        for ep, name in asg.items():
            per_scen[id_to_k[scenario_id(sc[int(ep)])]] = names.index(name)
        if extra:
            ea = pd.read_csv(a.extra_assign, index_col=0)
            assert len(ea) == len(extra), "extra assignment does not match the extra scenarios"
            for k, name in enumerate(ea["setting"]):
                per_scen[id_to_k[scenario_id(extra[k])]] = names.index(name)
        assign = np.repeat(per_scen, A)
        caches = {}
        for path in base:                                                  # load each cache once, on the GPU, shared
            caches[path] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in base[path].items()}
        path_cache = None
        if obs_cfg.path_fan:
            from atc_agent.pathfield import ma_cache_for
            pc = ma_cache_for(obs_cfg)
            path_cache = caches[pc] if pc in caches else {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in load_cache(pc, "cw2").items() if k != "static"}
            print(f"  route-feature field: {pc}", flush=True)
            sim.attach_path_field(path_cache)
        planners = [FastPlannerMA(sim, caches[CONFIGS[n]["cache"]], **{**{k: v for k, v in CONFIGS[n].items() if k != "cache"}, **a.teacher_override})
                    for n in names]
        if a.teacher_override:
            print(f"  teacher override on every setting: {a.teacher_override}", flush=True)
        fp = PortfolioPlanner(planners, assign)
        print(f"  portfolio teacher: {dict(zip(names, np.bincount(per_scen, minlength=len(names)).tolist()))} scenarios per setting", flush=True)

    sim.reset_groups(list(range(a.groups)))
    allslots = torch.arange(N, device=dev)
    sim._ctx = sim.compute_context(); sim.reset_reward_state(allslots); fp.reset_envs(allslots)
    space = ObservationBuilder(obs_cfg).space()
    kw = {"residual": ck0["meta"].get("residual", 0)} | ({} if a.target_entropy_frac is None else {"target_entropy_frac": a.target_entropy_frac})
    if a.ctde:
        from atc_agent.ctde import CTDETrainer
        trainer = CTDETrainer(sim, fp, space, dev, team=a.team, lr=a.lr, kl_tau=a.kl_tau, buffer_size=a.buffer, **kw)
    else:
        trainer = DiscreteSACTrainer(sim, fp, space, dev, lr=a.lr, kl_tau=a.kl_tau, buffer_size=a.buffer, **kw)
    gstate = lambda: torch.stack([sim.x, sim.y, sim.hdg, sim.cas], 1)         # read by the central critics only
    ck = torch.load(a.init, map_location=dev); trainer.model.load_state_dict(ck["model"]); trainer.q_targ.load_state_dict(torch.nn.ModuleList([trainer.model.q1, trainer.model.q2]).state_dict()); meta = ck["meta"]
    with torch.no_grad():
        trainer.log_alpha.fill_(float(np.log(a.alpha0)))
    print(f"  init from {a.init}", flush=True)

    if a.demos:
        from finetune_demonstrations import stats as demo_stats
        trainer.load_demo_set(a.demos, a.demo_weight, a.demo_margin)
    heldout = materialize_ma(1000, a.heldout_seed) if a.heldout_seed else []
    greedy = torch.arange(N, device=dev) // A < a.greedy_frac * a.groups

    def check(step):
        out = {"step": step, "replica42": pct, "return42": sim_eval.last_return}
        if a.demos:
            out["exact"], out["worst"], trainer.demo_hard = demo_stats(trainer.model, trainer.demo, trainer.demo_act, margin=a.demo_margin)
        if heldout:
            out["heldout"] = replica_score_ma(sim_eval, trainer, heldout, act_cfg)[0]; out["heldout_return"] = sim_eval.last_return
            out["heldout_time"] = float(np.mean([r["flight_time"] for r in sim_eval.last_rows]))
        with open(run_dir / "checks.jsonl", "a") as fh:
            fh.write(json.dumps(out) + "\n")
        print("  [check] " + "  ".join(f"{k} {v:.7g}" for k, v in out.items()), flush=True)
        return out.get("exact", 1.0)

    sim_eval = FastSimMA(100, device="cuda", obs_cfg=obs_cfg, action_cfg=act_cfg, reward_cfg=rew_cfg)
    if obs_cfg.path_fan:
        sim_eval.attach_path_field(path_cache)
    pct, c, f = replica_score_ma(sim_eval, trainer, sc[: a.eval_episodes], act_cfg)
    rows = sim_eval.last_rows; ev = sum(r["intrusion_events"] + r["restricted_area_events"] + r["sector_exit_events"] for r in rows)
    print(f"  [replica MA seed42] start: clean {pct:.2f}% ({c}/{f}); violation events {ev:.0f}; "
          f"mean flight time {np.mean([r['flight_time'] for r in rows]):.1f} s", flush=True)
    best = {"clean_pct": pct, "path": a.init}; check(0)

    log = run_dir / "log.csv"
    with open(log, "w", newline="") as fh:
        csv.writer(fh).writerow(["step", "kl", "q", "alpha", "ent", "agree", "fps", "replica_clean_pct"])
    obs = sim.observe(); _, table = fp.act(); table = table.reshape(N, -1); fresh = True
    step = 0; it = 0; t0 = time.time(); next_eval = a.eval_every; stats = {}
    while step < a.total_steps:
        idx = trainer.act(obs, table, p_teacher=a.p_teacher)
        if a.greedy_frac:
            with torch.no_grad():
                idx = torch.where(greedy, trainer.model.logits(obs).argmax(1), idx)
        st0 = gstate()
        rew, term, trunc, alive = sim.step(trainer.model.to_competition_action(idx, act_cfg))
        nobs = sim.observe()
        m = alive.nonzero(as_tuple=True)[0]
        if a.ctde:
            trainer.buf.add(obs, nobs, state=st0, next_state=gstate(), act=idx, rew=rew, done=term.float(), table=table, alive=alive,
                            label=alive & fresh)
        elif m.numel():
            trainer.buf.add({k: v[m] for k, v in obs.items()}, {k: v[m] for k, v in nobs.items()}, idx[m], rew[m],
                            term[m].float(), table[m], has_label=fresh)
        step += int(m.numel()); it += 1
        fin = sim.finished_groups().tolist()
        if fin:
            sim.reset_groups(fin)
            slots = torch.as_tensor([g * A + k for g in fin for k in range(A)], device=dev)
            sim._ctx = sim.compute_context(); sim.reset_reward_state(slots); fp.reset_envs(slots)
        obs = sim.observe()
        fresh = (it % a.label_every == 0)
        if fresh:
            _, table = fp.act(); table = table.reshape(N, -1)
        if trainer.buf.n >= (a.warmup_steps // A if a.ctde else a.warmup_steps):
            for _ in range(a.updates_per_step):
                if a.hard_margin > 0 and step < a.distill_steps:
                    stats = hard_update(trainer, a.batch_size, a.hard_margin)
                elif a.critic_warmup and not a.ctde:
                    stats = trainer.update(a.batch_size, a.kl_weight, actor=step >= a.distill_steps)
                else:
                    stats = trainer.update(a.batch_size, a.kl_weight, rl=step >= a.distill_steps)
        if it % 20 == 0:
            with torch.no_grad():
                al = sim.alive
                agree = float((trainer.model.logits(obs).argmax(1)[al] == table.argmin(1)[al]).float().mean()) if bool(al.any()) else float("nan")
            fps = step / (time.time() - t0)
            print(f"  [sac {step:>10,}] fps {fps:5.0f}  kl {stats.get('kl', float('nan')):.3f}  q {stats.get('q', float('nan')):.2f}"
                  f"  alpha {stats.get('alpha', float('nan')):.3f}  ent {stats.get('ent', float('nan')):.2f}  agree {agree:.2f}"
                  + (f"  plan-labelled {fp.n_plan_slots / max(int(al.sum()), 1):.2f}" if hasattr(fp, "n_plan_slots") else ""), flush=True)
            with open(log, "a", newline="") as fh:
                csv.writer(fh).writerow([step, stats.get("kl"), stats.get("q"), stats.get("alpha"), stats.get("ent"), round(agree, 3), round(fps), None])
        if step >= next_eval:
            next_eval += a.eval_every
            stem = run_dir / f"step_{step:08d}.pt"; trainer.save(stem, meta)
            pct, c, f = replica_score_ma(sim_eval, trainer, sc[: a.eval_episodes], act_cfg)
            rows = sim_eval.last_rows; ev = sum(r["intrusion_events"] + r["restricted_area_events"] + r["sector_exit_events"] for r in rows)
            print(f"  [replica MA seed42] step {step:,}: clean {pct:.2f}% ({c}/{f}); violation events {ev:.0f}; "
                  f"mean flight time {np.mean([r['flight_time'] for r in rows]):.1f} s", flush=True)
            with open(log, "a", newline="") as fh:
                csv.writer(fh).writerow([step, None, None, None, None, None, None, round(pct, 3)])
            if pct > best["clean_pct"]:
                best = {"clean_pct": pct, "path": str(stem)}; (run_dir / "best.json").write_text(json.dumps(best))
                print(f"  new best {best}", flush=True)
            if check(step) < a.min_exact:
                print("  stopped: recorded decisions lost", flush=True); break
            obs = sim.observe(); _, table = fp.act(); table = table.reshape(N, -1); fresh = True
    print(f"[student-ma] done. best {best}", flush=True)


if __name__ == "__main__":
    main()
