"""Train the candidate-scoring student against the GPU planner in FastSim.

    python scripts/train_student.py --run-name student_v1 --n-envs 2048 --total-steps 20000000 \
        --dagger-steps 2000000 --eval-every 500000

Phase 1 (DAgger, first --dagger-steps env-steps): actions are a mix of the student's samples and the
planner's choice (teacher share 1 -> 0), the actor is trained on the KL to the planner's soft targets
only, and the critics are warmed up on the same data. Phase 2: discrete SAC with the KL anchor
annealed from --kl0 to --kl1. Selection on BlueSky: 500 official seed-42 scenarios every --eval-every
steps (6 workers; keep total BlueSky workers <= 12 on this machine); a replica score on all 1000
seed-42 scenarios is logged at the same time for trend.
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time
from dataclasses import asdict
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch

from atc_agent.config import ActionConfig, ObsConfig, ReplayConfig, RewardConfig
from atc_agent.evaluation import evaluate, materialize, save_result, summarize
from atc_agent.fastplanner import FastPlanner
from atc_agent.fastsim import FastSim
from atc_agent.observation import ObservationBuilder
from atc_agent.student import DiscreteSACTrainer, StudentPolicy


def replica_score(sim_eval, fp_eval, trainer, scenarios, doomed):
    n = len(scenarios)
    sim_eval.set_scenarios(scenarios); sim_eval.reset_envs(list(range(n)))
    sim_eval._ctx = sim_eval.compute_context(); sim_eval.reset_reward_state(torch.arange(n, device=sim_eval.dev))
    done = torch.zeros(n, dtype=torch.bool, device=sim_eval.dev)
    while not bool(done.all()):
        obs = sim_eval.observe()
        idx = trainer.act(obs, deterministic=True)
        a = trainer.model.to_competition_action(idx, sim_eval.ac)
        _, te, tr = sim_eval.step(a); done |= (te | tr)
    clean = (sim_eval.reached & (sim_eval.m_intr_ev == 0) & (sim_eval.m_rest_ev == 0) & (sim_eval.m_sec_ev == 0))
    return int(clean.sum()), int(sim_eval.reached.sum()), int((sim_eval.m_intr_ev > 0).sum()), int((sim_eval.m_rest_ev > 0).sum()), int((sim_eval.m_sec_ev > 0).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--n-envs", type=int, default=2048)
    p.add_argument("--total-steps", type=int, default=20_000_000)
    p.add_argument("--dagger-steps", type=int, default=2_000_000)
    p.add_argument("--eval-every", type=int, default=500_000)
    p.add_argument("--eval-episodes", type=int, default=500)
    p.add_argument("--eval-workers", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--updates-per-step", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--kl0", type=float, default=5.0)
    p.add_argument("--kl1", type=float, default=0.5)
    p.add_argument("--kl-tau", type=float, default=1.0, help="teacher soft-target temperature in cost units")
    p.add_argument("--buffer", type=int, default=1_000_000)
    p.add_argument("--warmup-steps", type=int, default=50_000)
    p.add_argument("--label-every", type=int, default=1, help="compute planner tables every k-th vector step (acting uses the latest table)")
    p.add_argument("--planner-horizon", type=float, default=120.0, help="GPU planner horizon in seconds (teacher v5 = 120; 160 scored 887/1000)")
    p.add_argument("--goal-time", action="store_true", help="label with the time-based goal term (FastPlanner goal_time=True); portfolio configs may override with a \"goal_time\" key")
    p.add_argument("--w-goal", type=float, default=2.0, help="FastPlanner goal weight; portfolio configs may override with a \"w_goal\" key")
    p.add_argument("--commit-bonus", type=float, default=0.4,
                   help="FastPlanner bonus for keeping the previous decision (portfolio key \"commit_bonus\"). 0.4 outweighs the"
                        " cost of flying 15 deg off the goal, so the teacher holds offsets; 0.1 with --goal-time --w-goal 4 flies"
                        " its clean flights 142 s faster in the replica")
    p.add_argument("--pool-prob", type=float, default=1.0, help="share of episodes from the training pool; the rest are fresh generated scenarios (needs --ckpt-teacher with one checkpoint)")
    p.add_argument("--critic-warmup", action="store_true", help="first --dagger-steps: the start network acts and only the critics learn")
    p.add_argument("--pool-extra", default=None, help="pickle of extra (multi-seed) scenarios added to the training pool")
    p.add_argument("--replica-gate", type=int, default=None, help="run the BlueSky evaluation only when the replica score is within this many of the best replica score so far")
    p.add_argument("--replica-beat", action="store_true", help="run the BlueSky evaluation only when the replica score beats the best replica score so far")
    p.add_argument("--replica-best", type=int, default=-1, help="best replica score already known (so a restart does not re-evaluate)")
    p.add_argument("--portfolio", default=None, help='JSON list of planner configs, e.g. [{"horizon":160,"cache":"..."},{"horizon":300,"cache":"..."}]')
    p.add_argument("--portfolio-assign", default=None, help=".npy int array: official scenario index -> portfolio config")
    p.add_argument("--cpu-configs", default=None, help="JSON list of LatticePlanner kwargs for CPU labels")
    p.add_argument("--cpu-assign", default=None, help=".npy int array: official scenario index -> CPU config id, -1 = GPU label")
    p.add_argument("--cpu-workers", type=int, default=8)
    p.add_argument("--keep-doomed", action="store_true", help="keep the doomed official scenarios in the training pool")
    p.add_argument("--alpha0", type=float, default=None, help="initial SAC entropy weight (default: the trainer's 1.0); 0.05 when fine-tuning a trained student")
    p.add_argument("--target-entropy-frac", type=float, default=0.3, help="target entropy as a fraction of log(63)")
    p.add_argument("--demos", default=None, help="npz of recorded clean BlueSky flights (Route 2)")
    p.add_argument("--demo-weight", type=float, default=1.0); p.add_argument("--demo-margin", type=float, default=0.5); p.add_argument("--demo-batch", type=int, default=1024)
    p.add_argument("--eval-device", default=None, help="device for the BlueSky evaluation policy (cpu = same arithmetic as the recording)")
    p.add_argument("--ckpt-teacher", default=None, help="JSON {\"ckpts\": [...], \"assign\": \"path.npy\"}: per-scenario checkpoint teacher (self-distillation)")
    p.add_argument("--collect", choices=["sample", "eps"], default="sample", help="data collection: sample the policy, or argmax with eps-random actions")
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--seed42-weight", type=int, default=1, help="how many times each seed-42 scenario is entered in the pool (balances it against --pool-extra)")
    p.add_argument("--cache", default="runs/cache/planner_grids_seed42.pt")
    p.add_argument("--init", default=None, help="student checkpoint to start from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device)
    run_dir = Path("runs") / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.run_name}"; run_dir.mkdir(parents=True)
    obs_cfg, act_cfg, rew_cfg = ObsConfig(), ActionConfig(), RewardConfig()
    env_config = {"obs": asdict(obs_cfg), "action": asdict(act_cfg), "reward": asdict(rew_cfg)}
    (run_dir / "env_config.json").write_text(json.dumps(env_config, indent=1))
    (run_dir / "args.json").write_text(json.dumps(vars(a), indent=1))
    print(f"[student] run dir {run_dir}", flush=True)

    pool_sc, man = materialize(1000, 42, 10, 5)
    doomed = np.asarray(man["doomed"], bool)
    train_pool = list(pool_sc) * max(1, a.seed42_weight)
    if a.pool_extra:
        import pickle
        extra = pickle.load(open(a.pool_extra, "rb"))
        train_pool += list(extra)
        print(f"  training pool: {len(pool_sc)} seed-42 scenarios x{a.seed42_weight} + {len(extra)} extra = {len(train_pool)} entries", flush=True)
    sim = FastSim(a.n_envs, obs_cfg=obs_cfg, action_cfg=act_cfg, reward_cfg=rew_cfg,
                  replay_cfg=ReplayConfig(enabled=False, skip_doomed=True), device=a.device, seed=a.seed,
                  pool=train_pool, pool_prob=a.pool_prob, pool_keep_doomed=a.keep_doomed)
    sim.reset_envs(list(range(a.n_envs))); sim._ctx = sim.compute_context(); sim.reset_reward_state(torch.arange(a.n_envs, device=dev))
    if a.ckpt_teacher:
        from atc_agent.ckpt_teacher import CheckpointTeacher
        from atc_agent.evaluation import scenario_id as _sid
        ct = json.loads(a.ckpt_teacher)
        fp = CheckpointTeacher(sim, ct["ckpts"], np.load(ct["assign"]), [_sid(x) for x in pool_sc], tau=a.kl_tau, device=a.device)
        print(f"  checkpoint teacher: {len(ct['ckpts'])} checkpoints; scenarios per checkpoint {np.bincount(np.load(ct['assign']), minlength=len(ct['ckpts'])).tolist()}", flush=True)
    elif a.portfolio:
        from atc_agent.portfolio import PortfolioPlanner
        cfgs = json.loads(a.portfolio)
        grids = {}                                                      # one GPU copy per cache file, shared by its configs
        for c in cfgs:
            if c["cache"] not in grids:
                grids[c["cache"]] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in torch.load(c["cache"]).items()}
        planners = [FastPlanner(sim, grids[c["cache"]], horizon_s=float(c["horizon"]), env_chunk=int(c.get("chunk", 128)),
                                goal_time=bool(c.get("goal_time", a.goal_time)), w_goal=float(c.get("w_goal", a.w_goal)),
                                commit_bonus=float(c.get("commit_bonus", a.commit_bonus))) for c in cfgs]
        assign = np.load(a.portfolio_assign)
        fp = PortfolioPlanner(planners, assign)
        print(f"  portfolio teacher: {[(c['horizon'], Path(c['cache']).name) for c in cfgs]}; scenarios per config {np.bincount(assign, minlength=len(cfgs)).tolist()}", flush=True)
    else:
        fp = FastPlanner(sim, a.cache, horizon_s=a.planner_horizon, goal_time=a.goal_time, w_goal=a.w_goal, commit_bonus=a.commit_bonus)
    cpu_lab = None
    if a.cpu_configs:
        from atc_agent.cpu_labeler import CpuLabeler
        from atc_agent.fastsim import TAS_OVER_CAS
        cpu_cfgs = json.loads(a.cpu_configs); cpu_assign = np.load(a.cpu_assign)
        cpu_lab = CpuLabeler(cpu_cfgs, workers=a.cpu_workers)
        print(f"  CPU labels for {int((cpu_assign >= 0).sum())} official scenarios: {np.nonzero(cpu_assign >= 0)[0].tolist()}", flush=True)

    def apply_cpu_labels(table):
        if cpu_lab is None:
            return table
        sidx = (fp.p0 if hasattr(fp, "p0") else fp)._scenario_indices().detach().cpu().numpy()
        rows = np.nonzero(cpu_assign[np.clip(sidx, 0, None)] >= 0)[0]
        if rows.size == 0:
            return table
        gb, _ = sim._goal_bearing_dist(); tas = sim.cas * TAS_OVER_CAS
        jobs = []; by_T = {}
        for r in rows:
            cfg = int(cpu_assign[sidx[r]]); T = cpu_lab.T[cfg]; dt = cpu_lab.dt[cfg]
            if (T, dt) not in by_T:
                by_T[(T, dt)] = sim.intruder_tracks(T, dt).detach().cpu().numpy()
            tr = by_T[(T, dt)][r][sim.intr_mask[r].detach().cpu().numpy()]
            jobs.append((int(sidx[r]), cfg, float(sim.x[r]), float(sim.y[r]), float(sim.hdg[r]), float(tas[r]),
                         float(sim.goal[r, 0]), float(sim.goal[r, 1]), float(gb[r]), tr))
        tabs = cpu_lab.label(jobs)
        t = table.clone()
        for r, tb in zip(rows, tabs):
            t[int(r)] = torch.as_tensor(np.asarray(tb, dtype=np.float32).reshape(-1), device=t.device)
        return t

    sim_eval = FastSim(1000, obs_cfg=obs_cfg, action_cfg=act_cfg, reward_cfg=rew_cfg,
                       replay_cfg=ReplayConfig(enabled=False, skip_doomed=False), device=a.device)
    space = ObservationBuilder(obs_cfg).space()
    ck = torch.load(a.init, map_location=dev) if a.init else None
    residual = ck["meta"].get("residual", 0) if ck else 0
    trainer = DiscreteSACTrainer(sim, fp, space, dev, lr=a.lr, kl_tau=a.kl_tau, buffer_size=a.buffer, target_entropy_frac=a.target_entropy_frac, residual=residual)
    meta = {"obs": env_config["obs"], "action": env_config["action"], "offsets": fp.offsets.cpu().numpy().tolist(),
            "speeds": list(fp.speeds), "hidden": 256} | ({"residual": residual} if residual else {})
    if a.init:
        trainer.model.load_state_dict(ck["model"]); trainer.q_targ.load_state_dict(torch.nn.ModuleList([trainer.model.q1, trainer.model.q2]).state_dict()); print(f"  init from {a.init}", flush=True)
    if a.alpha0 is not None:
        with torch.no_grad():
            trainer.log_alpha.fill_(float(np.log(a.alpha0)))
    if a.demos:
        trainer.load_demos(a.demos, weight=a.demo_weight, margin=a.demo_margin, batch=a.demo_batch)
        acc, worst = trainer.demo_accuracy()
        print(f"  demonstrations: {trainer.demo_n:,} recorded decisions; initial exact-match {acc:.4%}, worst margin {worst:.3f}", flush=True)
    n_params = sum(p_.numel() for p_ in trainer.model.actor.parameters())
    print(f"  student actor params {n_params:,}; candidates {trainer.nA}; teacher size {fp.P}", flush=True)

    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["step", "phase", "p_teacher", "kl_weight", "kl", "q", "alpha", "ent", "ep_ret", "ep_len",
                                 "fps", "replica_clean", "bluesky_clean", "bluesky_eval_n", "teacher_agree"])
    ep_ret = torch.zeros(a.n_envs, device=dev); ep_len = torch.zeros(a.n_envs, device=dev)
    ret_hist, len_hist = [], []
    best = {"clean": -1, "path": None}
    step = 0; t0 = time.time(); next_eval = a.eval_every; it = 0
    obs = sim.observe(); table = apply_cpu_labels(fp.cost_table().reshape(a.n_envs, -1)); fresh = True
    stats = {}
    while step < a.total_steps:
        dagger = step < a.dagger_steps
        p_teacher = max(0.0, 1.0 - step / max(a.dagger_steps, 1)) if dagger and not a.critic_warmup else 0.0
        kl_w = a.kl0 if dagger else a.kl0 + (a.kl1 - a.kl0) * min(1.0, (step - a.dagger_steps) / max(a.total_steps - a.dagger_steps, 1))
        if a.collect == "eps":
            idx = trainer.act(obs, table, p_teacher=p_teacher, deterministic=True)
            rnd = torch.rand(idx.shape[0], device=idx.device) < a.eps
            idx = torch.where(rnd, torch.randint(0, trainer.nA, idx.shape, device=idx.device), idx)
        else:
            idx = trainer.act(obs, table, p_teacher=p_teacher)
        act = trainer.model.to_competition_action(idx, act_cfg)
        rew, term, trunc = sim.step(act)
        done = term | trunc
        nobs = sim.observe()
        trainer.buf.add(obs, nobs, idx, rew, term.float(), table, has_label=fresh)
        ep_ret += rew; ep_len += 1
        if bool(done.any()):
            d = torch.nonzero(done).flatten()
            ret_hist += ep_ret[d].tolist(); len_hist += ep_len[d].tolist(); ep_ret[d] = 0; ep_len[d] = 0
            sim.reset_envs(d.tolist()); sim._ctx = sim.compute_context(); sim.reset_reward_state(d); fp.reset_envs(d)
        obs = sim.observe()
        step += a.n_envs; it += 1
        fresh = (it % a.label_every == 0)
        if fresh:
            act_t, table = fp.act(); table = apply_cpu_labels(table.reshape(a.n_envs, -1))
        if trainer.buf.n >= a.warmup_steps:
            for _ in range(a.updates_per_step):
                stats = trainer.update(a.batch_size, kl_w, rl=not dagger or a.critic_warmup, actor=not (dagger and a.critic_warmup))
        if it % 20 == 0:
            with torch.no_grad():
                agree = float((trainer.model.logits(obs).argmax(1) == table.argmin(1)).float().mean())
            fps = step / (time.time() - t0)
            print(f"  [{'dagger' if dagger else 'sac'} {step:>10,}] fps {fps:5.0f}  kl {stats.get('kl', float('nan')):.3f}  q {stats.get('q', float('nan')):.2f}"
                  f"  alpha {stats.get('alpha', float('nan')):.3f}  ent {stats.get('ent', float('nan')):.2f}  ret {np.mean(ret_hist[-500:]) if ret_hist else float('nan'):.1f}"
                  f"  agree {agree:.2f}  p_t {p_teacher:.2f}  kl_w {kl_w:.2f}", flush=True)
            with open(log_path, "a", newline="") as fh:
                csv.writer(fh).writerow([step, "dagger" if dagger else "sac", round(p_teacher, 3), round(kl_w, 3), stats.get("kl"), stats.get("q"),
                                         stats.get("alpha"), stats.get("ent"), np.mean(ret_hist[-500:]) if ret_hist else None,
                                         np.mean(len_hist[-500:]) if len_hist else None, round(fps), None, None, None, round(agree, 3)])
        if step >= next_eval:
            next_eval += a.eval_every
            stem = run_dir / f"step_{step:08d}.pt"; trainer.save(stem, meta)
            if trainer.demo is not None:
                acc, worst = trainer.demo_accuracy()
                print(f"  [demos] exact-match {acc:.4%} of {trainer.demo_n:,} recorded decisions, worst margin {worst:.3f}", flush=True)
            rc = replica_score(sim_eval, None, trainer, pool_sc, doomed)
            print(f"  [replica seed42/1000] clean {rc[0]}  reached {rc[1]}  intr {rc[2]}  rest {rc[3]}  sect {rc[4]}", flush=True)
            prev_rc = max(best.get("replica", -1), a.replica_best)
            best_rc = max(prev_rc, rc[0]); best["replica"] = best_rc
            skip = (a.replica_beat and rc[0] <= prev_rc) or (a.replica_gate is not None and rc[0] < best_rc - a.replica_gate)
            if skip:
                print(f"  [bluesky] skipped: replica {rc[0]} does not beat the best replica {prev_rc}", flush=True)
                with open(log_path, "a", newline="") as fh:
                    csv.writer(fh).writerow([step, "eval", None, None, None, None, None, None, None, None, None, rc[0], None, 0, None])
                obs = sim.observe(); table = fp.cost_table().reshape(a.n_envs, -1); fresh = True
                continue
            pol = StudentPolicy(str(stem), device=a.eval_device or a.device)
            df, man_e = evaluate(pol, a.eval_episodes, 42, n_workers=a.eval_workers, mode="official", verbose=False)
            s = summarize(df, man_e); save_result(run_dir / "eval" / f"step_{step:08d}", df, man_e, s)
            print(f"  [bluesky seed42/{a.eval_episodes}] clean {s['clean']} (ceiling {s['ceiling']})  comp {s['completion']:.3f}"
                  f"  intr {s['intrusion_episodes']}  rest {s['restricted_episodes']}  sect {s['sector_episodes']}", flush=True)
            with open(log_path, "a", newline="") as fh:
                csv.writer(fh).writerow([step, "eval", None, None, None, None, None, None, None, None, None, rc[0], s["clean"], a.eval_episodes, None])
            if s["clean"] > best["clean"]:
                best = {"clean": s["clean"], "path": str(stem), "replica": best.get("replica", -1)}; (run_dir / "best.json").write_text(json.dumps(best))
                print(f"  new best {best}", flush=True)
            # training sims continue from their current state; the eval sim is separate
            obs = sim.observe(); table = fp.cost_table().reshape(a.n_envs, -1); fresh = True
    print(f"[student] done. best {best}", flush=True)


if __name__ == "__main__":
    main()
