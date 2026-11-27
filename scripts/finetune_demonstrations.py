"""Large-margin demonstration fine-tuning of an RL-trained student on recorded BlueSky trajectories.

A supervised stage (no RL update): the actor logits are trained with a DQfD-inspired large-margin loss so that
the recorded candidate wins by at least --margin on every recorded decision, with half of each batch mined from
the decisions still below the margin. It is applied after RL training, so it is fine-tuning, not pre-training.

    python scripts/finetune_demonstrations.py --init runs/student_v11_4M.pt --out runs/student_v12_mem.pt
"""
import argparse, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch, torch.nn.functional as F
from atc_agent.student import StudentPolicy


def stats(m, obs, act, chunk=8192, margin=None):
    """Exact-match rate, worst margin, and (if margin is given) the indices still below that margin."""
    with torch.no_grad():
        hit = 0; worst = 1e9; n = len(act); hard = []
        for c in range(0, n, chunk):
            lg = m.logits({k: v[c:c + chunk] for k, v in obs.items()}); a = act[c:c + chunk]
            top = lg.gather(1, a[:, None])[:, 0]; oth = lg.masked_fill(F.one_hot(a, lg.shape[1]).bool(), -1e9).max(1).values
            g = top - oth; hit += int((g > 0).sum()); worst = min(worst, float(g.min()))
            if margin is not None:
                hard.append(torch.nonzero(g < margin).flatten() + c)
    if margin is not None:
        return hit / n, worst, (torch.cat(hard) if hard else torch.empty(0, dtype=torch.long))
    return hit / n, worst


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True); p.add_argument("--demos", default="runs/demos/seed42_clean.npz"); p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--margin", type=float, default=0.5); p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=60000); p.add_argument("--check-every", type=int, default=1000)
    p.add_argument("--target-margin", type=float, default=0.1, help="stop once every recorded decision wins by at least this")
    p.add_argument("--save-last", action="store_true", help="save the final state instead of the best exact-match one (self-imitation sets: "
                   "the start network already matches its own greedy flights, so exact-match rarely beats the start)")
    a = p.parse_args()
    pol = StudentPolicy(a.init, device="cuda"); m = pol.model; ck = torch.load(a.init, map_location="cuda")
    z = np.load(a.demos); keys = [k[4:] for k in z.files if k.startswith("obs_")]
    obs = {k: torch.as_tensor(z["obs_" + k], device="cuda") for k in keys}; act = torch.as_tensor(z["act"], device="cuda"); N = len(act)
    acc, worst = stats(m, obs, act); print(f"start: exact-match {acc:.5f}, worst margin {worst:+.3f}, {N:,} decisions", flush=True)
    opt = torch.optim.Adam(m.actor.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.max_steps, eta_min=a.lr * 0.05)
    t0 = time.time(); best = (acc, worst)
    _, _, hard = stats(m, obs, act, margin=a.margin)
    for it in range(1, a.max_steps + 1):
        # hard-example mining: half of each batch from the decisions still below the margin
        if hard.numel():
            j = hard[torch.randint(0, hard.numel(), (a.batch // 2,), device="cuda")]
            i = torch.cat([torch.randint(0, N, (a.batch - a.batch // 2,), device="cuda"), j])
        else:
            i = torch.randint(0, N, (a.batch,), device="cuda")
        lg = m.logits({k: v[i] for k, v in obs.items()}); y = act[i]
        oh = F.one_hot(y, lg.shape[1]).float()
        loss = ((lg + a.margin * (1 - oh)).max(1).values - lg.gather(1, y[:, None])[:, 0]).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % a.check_every == 0:
            acc, worst, hard = stats(m, obs, act, margin=a.margin)
            print(f"step {it}: loss {loss.item():.4f}  exact-match {acc:.5f}  worst margin {worst:+.3f}  below-margin {hard.numel()}  {time.time() - t0:.0f}s", flush=True)
            if (acc, worst) > best and not a.save_last:
                best = (acc, worst); torch.save({"model": m.state_dict(), "meta": ck["meta"]}, a.out)
            if acc == 1.0 and worst >= a.target_margin:
                print(f"reached 100% with worst margin {worst:+.3f}; saved {a.out}", flush=True); break
    if a.save_last:
        torch.save({"model": m.state_dict(), "meta": ck["meta"]}, a.out)
        print(f"done: final exact-match {acc:.5f}, worst margin {worst:+.3f}; saved the last state to {a.out}", flush=True)
    else:
        print(f"done: best exact-match {best[0]:.5f}, worst margin {best[1]:+.3f}; saved {a.out}", flush=True)
