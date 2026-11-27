"""Fit recorded flights into a network while preserving a reference network everywhere else (single agent; --ma multi-agent).

loss = large margin on the recorded decisions (--demos) + --kl * KL(reference || network) on states from fresh
training scenarios. The preservation states are collected in FastSim, half of the environments flown by the network
being trained (DAgger: the states it would actually reach) and half by the reference; the reference labels all of them.
Learning-without-forgetting style distillation plus replay; one network, no gate or lookup at inference.

    python scripts/distill_preserve.py --ref models/reference/student_sa_base.pt --init models/reference/student_sa_base.pt \
        --demos runs/sa_round2/demos.npz --out runs/sa_mix/P.pt
"""
import argparse, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch, torch.nn.functional as F
from atc_agent.config import ReplayConfig
from atc_agent.fastsim import FastSim
from atc_agent.observation import ObservationBuilder
from atc_agent.student import Student, StudentPolicy
from finetune_demonstrations import stats

EVAL_SEEDS = {42, 7, 2024, 1042, 2042, 3042, 5042, 7042, 9042, 314159, 271828, 161803, 141421}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True); p.add_argument("--init", required=True)
    p.add_argument("--demos", required=True); p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=60000); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--kl", type=float, default=1.0); p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=4096); p.add_argument("--n-envs", type=int, default=1024)
    p.add_argument("--updates-per-step", type=int, default=8); p.add_argument("--buffer", type=int, default=600_000)
    p.add_argument("--residual", type=int, default=0, help="hidden size of an add-on network summed to the frozen --init (0: train --init itself)")
    p.add_argument("--seed", type=int, default=600001, help="scenario generator seed (training only)")
    p.add_argument("--ma", type=int, nargs="*", default=[], help="multi agent: training seeds, 1000 fresh preservation scenarios each")
    p.add_argument("--ma-cache", default="runs/cache/planner_grids_ma{}_cw2.pt", help="--ma: their route-feature fields, {} = seed")
    p.add_argument("--rotate", type=int, default=150, help="--ma with several seeds: next seed's scenarios every this many collected steps")
    a = p.parse_args()
    assert not {a.seed, *a.ma} & EVAL_SEEDS, "evaluation seeds must not be used for training"
    torch.manual_seed(a.seed); dev = torch.device("cuda")
    ref = StudentPolicy(a.ref, device="cuda"); pol = StudentPolicy(a.init, device="cuda"); m = pol.model
    assert ref.obs_cfg == pol.obs_cfg, "reference and network observe different features"
    ck = torch.load(a.init, map_location="cuda")
    meta = dict(ck["meta"])
    if a.residual:
        base = m; meta["residual"] = a.residual
        m = Student(ObservationBuilder(pol.obs_cfg).space(), meta["offsets"], meta["speeds"], meta.get("hidden", 256), a.residual).to(dev)
        m.actor.base.load_state_dict(base.actor.state_dict()); m.q1.load_state_dict(base.q1.state_dict()); m.q2.load_state_dict(base.q2.state_dict())
    z = np.load(a.demos); dobs = {k[4:]: torch.as_tensor(z[k], device=dev) for k in z.files if k.startswith("obs_")}
    dact = torch.as_tensor(z["act"], device=dev); N = len(dact)
    if a.ma:
        from atc_agent.fastsim_ma import FastSimMA
        from evaluate_ma import materialize_ma
        pools = [(materialize_ma(1000, s), {k: v for k, v in torch.load(a.ma_cache.format(s), map_location="cpu").items() if k != "static"}) for s in a.ma]
        sim = FastSimMA(a.n_envs // 10, pool=pools[0][0], obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg, device="cuda", seed=a.seed); a.n_envs = sim.N

        def use_pool(i):
            """Fly the i-th seed's scenarios; only its field is on the GPU, the buffer holds several seeds."""
            sim.ma_pool, c = pools[i]; sim.scen_group = [None] * sim.G; sim.path_ctg = None
            sim.attach_path_field(dict(c)); sim.reset_groups(list(range(sim.G)))
        use_pool(0)
    else:
        sim = FastSim(a.n_envs, obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg,
                      replay_cfg=ReplayConfig(enabled=False, skip_doomed=True), device="cuda", seed=a.seed)
        sim.reset_envs(list(range(a.n_envs)))
    sim._ctx = sim.compute_context(); sim.reset_reward_state(torch.arange(a.n_envs, device=dev))
    obs = sim.observe()
    buf = {k: torch.zeros((a.buffer, *v.shape[1:]), dtype=torch.float32, device=dev) for k, v in obs.items()}
    n = ptr = n_col = 0; own = torch.arange(a.n_envs, device=dev) // (10 if a.ma else 1) % 2 == 0

    def collect():
        global obs, n, ptr, n_col
        n_col += 1
        if a.ma and len(a.ma) > 1 and n_col % a.rotate == 0:
            use_pool(n_col // a.rotate % len(a.ma)); sim._ctx = sim.compute_context(); sim.reset_reward_state(torch.arange(a.n_envs, device=dev)); obs = sim.observe()
        live = sim.alive.nonzero()[:, 0] if a.ma else torch.arange(a.n_envs, device=dev)
        idx = (ptr + torch.arange(len(live), device=dev)) % a.buffer
        for k in buf:
            buf[k][idx] = obs[k][live].float()
        ptr = (ptr + len(live)) % a.buffer; n = min(n + len(live), a.buffer)
        with torch.no_grad():
            act = torch.where(own, m.logits(obs).argmax(1), ref.model.logits(obs).argmax(1))
        _, te, tr = sim.step(m.to_competition_action(act, pol.action_cfg))[:3]
        d = torch.nonzero(sim.group_done.repeat_interleave(10) if a.ma else te | tr).flatten()
        if len(d):
            sim.reset_envs(d.tolist()); sim._ctx = sim.compute_context(); sim.reset_reward_state(d)
        obs = sim.observe()

    t0 = time.time()
    while n < 40_000:
        collect()
    opt = torch.optim.Adam([q for q in m.actor.parameters() if q.requires_grad], lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.02)
    acc, worst, hard = stats(m, dobs, dact, margin=a.margin); best = (-1.0, 0.0)
    print(f"start: demos exact {acc:.5f}, {N:,} decisions; {n:,} preservation states ({time.time() - t0:.0f}s)", flush=True)
    for it in range(1, a.steps + 1):
        if it % a.updates_per_step == 0:
            collect()
        i = torch.randint(0, N, (a.batch,), device=dev)
        if hard.numel():
            i[: a.batch // 2] = hard[torch.randint(0, hard.numel(), (a.batch // 2,), device=dev)]
        j = torch.randint(0, n, (a.batch,), device=dev); ro = {k: v[j] for k, v in buf.items()}
        lg = m.logits({k: v[i] for k, v in dobs.items()}); y = dact[i]; oh = F.one_hot(y, lg.shape[1]).float()
        lm = ((lg + a.margin * (1 - oh)).max(1).values - lg.gather(1, y[:, None])[:, 0]).mean()
        with torch.no_grad():
            lr_ = F.log_softmax(ref.model.logits(ro), 1)
        lp = F.log_softmax(m.logits(ro), 1)
        kl = (lr_.exp() * (lr_ - lp)).sum(1).mean()
        loss = lm + a.kl * kl
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 1000 == 0:
            acc, worst, hard = stats(m, dobs, dact, margin=a.margin)
            agree = float((lr_.argmax(1) == lp.argmax(1)).float().mean())
            print(f"step {it}: margin {lm.item():.4f} kl {kl.item():.4f} demos exact {acc:.5f} worst {worst:+.2f} "
                  f"preserve agree {agree:.3f}  {n:,} states  {time.time() - t0:.0f}s", flush=True)
            if it > a.steps // 2 and (acc, agree) > best:
                best = (acc, agree); torch.save({"model": m.state_dict(), "meta": meta}, a.out)
    torch.save({"model": m.state_dict(), "meta": meta}, a.out.replace(".pt", "_last.pt"))
    print(f"done: best demos exact {best[0]:.5f}, preserve agree {best[1]:.3f}; saved {a.out}", flush=True)
