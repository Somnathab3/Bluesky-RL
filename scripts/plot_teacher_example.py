"""Paper figure: one real teacher decision, simplified to one representative plan per first heading.

    python scripts/plot_teacher_example.py --out docs/figures/teacher_example.pdf

The SA base network flies official seed-42 episode --index for --step decisions; at that state the lattice
planner (H = 160 s, 4 s samples, as in the paper) scores all 1281 plans x 3 speeds. The figure keeps the speed of the
best plan and shows, next to the chosen two-segment plan, the eight one-segment plans that hold a single heading
(30 deg apart) for the whole horizon, on a map: plans that break the 0.2 NM buffer are red and dashed, safe ones grey,
the chosen one green. The per-plan cost is recomputed term by term and asserted to equal the planner's own cost table.
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly, Circle
from matplotlib.lines import Line2D

from atc_agent.config import ReplayConfig
from atc_agent.evaluation import materialize
from atc_agent.forecast import predict_intruder_tracks
from atc_agent.geometry import latlon_to_nm
from atc_agent.planner import LatticePlanner
from atc_agent.student import StudentPolicy

CAPTURE_NM = 5.0 / 1.852
GREEN, RED, GREY = "#00a03c", "#d62728", "#7f7f7f"
SHOW = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0, 120.0)


def plan_terms(pl, hz, ctx, tracks, s):
    """Per-plan tracks and the four cost terms of LatticePlanner.plan at speed s (no carried plan)."""
    pl._ensure_field(hz, (ctx.goal_x, ctx.goal_y))
    abs_t = (ctx.goal_bearing + pl.offsets) % 360.0
    xs, ys, dl = pl._rollout(ctx.x, ctx.y, ctx.hdg, ctx.tas, abs_t[pl.plans[:, 0]], abs_t[pl.plans[:, 2]], pl.seg_b,
                             pl._speed_ms(s))
    P = xs.shape[0]; fx, fy = xs.ravel(), ys.ravel()
    c_obs = pl.grid.obstacle(fx, fy).reshape(P, pl.T); c_sec = pl.grid.sector(fx, fy).reshape(P, pl.T)
    d = np.hypot(xs[:, None, :] - tracks[None, :, :, 0], ys[:, None, :] - tracks[None, :, :, 1])
    c_traf = d.min(axis=1) - hz.intrusion_distance_nm if tracks.shape[0] else np.full((P, pl.T), np.inf)
    safety = np.zeros(P); margin = np.zeros(P); unsafe = np.zeros(P, bool); near = pl._near_mask
    for c in (c_obs, c_sec, c_traf):
        viol = c < pl.clear_floor_nm; unsafe |= viol.any(axis=1)
        safety += pl.w_violation * (viol[:, near].any(axis=1) + pl.far_weight * viol[:, ~near].any(axis=1)
                                    + (viol * pl.time_weight).sum(axis=1) / pl.time_weight.sum())
        cm = c[:, near] if pl.margin_near_only else c
        tw = pl.time_weight[near] if pl.margin_near_only else pl.time_weight
        margin += pl.w_margin * np.exp(-np.clip(cm.min(axis=1), 0.0, None) / pl.sigma)
        margin += 0.5 * pl.w_margin * (np.exp(-np.clip(cm, 0.0, None) / pl.sigma) * tw).sum(axis=1) / tw.sum()
    ctg = pl.field(fx, fy).reshape(P, pl.T); reach = ctg <= pl.reach_nm; anyr = reach.any(axis=1)
    tr = np.where(anyr, reach.argmax(axis=1), pl.T - 1)
    goal = pl.w_goal * np.where(anyr, dl[np.arange(P), tr], dl[:, -1] + ctg[:, -1]) / 10.0
    speed = np.full(P, -pl.w_speed * s)
    return dict(xs=xs, ys=ys, safety=safety, margin=margin, goal=goal, speed=speed, unsafe=unsafe,
                cost=safety + margin + goal + speed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=4); p.add_argument("--step", type=int, default=32)
    p.add_argument("--ckpt", default="models/reference/student_sa_base.pt"); p.add_argument("--zoom", type=float, default=16.0)
    p.add_argument("--out", default="docs/figures/teacher_example.pdf")
    a = p.parse_args()
    pol = StudentPolicy(a.ckpt, device="cpu")
    sc, _ = materialize(a.index + 1, 42, 10, 5)
    env = pol.make_env(replay_cfg=ReplayConfig(enabled=False, skip_doomed=False)); u = env.unwrapped
    u._fixed_scenario = sc[a.index]; obs, _ = env.reset()
    for _ in range(a.step):
        obs, _, term, trunc, _ = env.step(pol.act(obs)); assert not (term or trunc)
    ctx = u._ctx; hz = u._hazards(); c = u.scenario.center
    pl = LatticePlanner(u.obs_cfg, u.action_cfg, horizon_s=160.0, dt_s=4.0)
    tracks = predict_intruder_tracks(ctx.intr_x, ctx.intr_y, ctx.intr_hdg, ctx.intr_gs, ctx.intr_routes, pl.T, pl.dt)
    _, _, info = pl.plan(hz, ctx.x, ctx.y, ctx.hdg, ctx.tas, (ctx.goal_x, ctx.goal_y), ctx.goal_bearing, tracks)
    table = info["table"]; ka, sa = np.unravel_index(int(np.argmin(table)), table.shape); s = pl.speeds[sa]
    t = plan_terms(pl, hz, ctx, tracks, s)
    mine = np.array([t["cost"][pl.plans[:, 0] == k].min() for k in range(len(pl.offsets))])
    assert np.allclose(mine, table[:, sa]), "decomposition does not reproduce the planner's cost table"
    single = {o: int(np.flatnonzero((pl.plans[:, 1] == -1) & (pl.plans[:, 0] == int(np.argmin(np.abs(pl.offsets - o)))))[0])
              for o in SHOW}                                             # hold one heading for the whole horizon
    jbest = int(np.argmin(t["cost"])); ai, ti, bi = pl.plans[jbest]
    best_lbl = (f"{pl.offsets[ai]:+.0f}°→{pl.offsets[bi]:+.0f}°" if ti >= 0 else f"{pl.offsets[ai]:+.0f}°")
    assert np.isclose(t["cost"][jbest], table.min())
    rep = {f"{o:+.0f}°": j for o, j in single.items()}; rep[best_lbl] = jbest
    shown = list(rep); best_o = best_lbl

    plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(3.45, 3.05), facecolor="white")
    ax = fig.add_axes([0.10, 0.16, 0.88, 0.82]); ax.set_aspect("equal")
    sh = lambda X, Y: (np.asarray(Y) - ctx.y, np.asarray(X) - ctx.x)          # env x is north, y is east
    for ob in u.scenario.obstacles:
        v = np.asarray(ob.vertices, float)
        ax.add_patch(MplPoly(np.c_[sh(*latlon_to_nm(c, v[:, 0], v[:, 1]))], closed=True, fc="#f6d5d5", ec="#c0392b", lw=0.6))
    for i in range(tracks.shape[0]):
        ix, iy = sh(ctx.intr_x[i], ctx.intr_y[i]); tx, ty = sh(tracks[i, :, 0], tracks[i, :, 1])
        ax.plot(tx, ty, color="#c27c00", lw=0.7, ls=":")
        ax.add_patch(Circle((ix, iy), 5.0, fc="#ffd27f", ec="#c27c00", alpha=0.35, lw=0.5))
        ax.plot(ix, iy, "^", ms=3.5, color="#8a5200")
    for o, j in rep.items():
        x, y = sh(t["xs"][j], t["ys"][j]); best = o == best_o
        col = GREEN if best else (RED if t["unsafe"][j] else GREY)
        ax.plot(x, y, color=col, lw=1.8 if best else 0.8, ls="-" if (best or not t["unsafe"][j]) else (0, (3, 1.5)),
                zorder=6 if best else 4)
        if not best:                                     # heading label just beyond the plan's end, away from the aircraft
            r = np.hypot(x[-1], y[-1]) or 1.0
            ax.text(x[-1] + 1.3 * x[-1] / r, y[-1] + 1.3 * y[-1] / r, o, fontsize=5.5, color=col, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.3), zorder=8)
    xb, yb = sh(t["xs"][rep[best_o]], t["ys"][rep[best_o]])
    m = len(xb) // 2
    ax.text(xb[m], yb[m] + 1.2, "chosen", fontsize=6, color=GREEN, fontweight="bold", ha="center", va="bottom",
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.3), zorder=8)
    h = np.radians(ctx.goal_bearing)
    ax.annotate("", xy=(5 * np.sin(h), 5 * np.cos(h)), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8), zorder=7)
    ax.text(6.6 * np.sin(h), 6.6 * np.cos(h), "to goal", fontsize=5.5, ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.3), zorder=8)
    ax.plot(0, 0, "o", ms=3.5, color="k", zorder=9)
    Z = a.zoom; ax.set_xlim(-Z - 1, Z + 1); ax.set_ylim(-Z + 3, Z)
    ax.set_xlabel("east (NM)", labelpad=1); ax.set_ylabel("north (NM)", labelpad=1); ax.tick_params(length=2, pad=1)
    leg = [Line2D([], [], color=GREEN, lw=1.8, label="chosen plan"),
           Line2D([], [], color=GREY, lw=0.8, label="safe plan"),
           Line2D([], [], color=RED, lw=0.8, ls=(0, (3, 1.5)), label="breaks 0.2 NM buffer"),
           Line2D([], [], color="#c27c00", lw=0.7, ls=":", marker="^", ms=3, label="intruder, forecast"),
           Circle((0, 0), 1, fc="#ffd27f", ec="#c27c00", alpha=0.5, label="5 NM separation"),
           MplPoly([[0, 0]], fc="#f6d5d5", ec="#c0392b", label="restricted area"),
           Line2D([], [], color="k", marker="o", ls="none", ms=3.5, label="aircraft")]
    for hnd in leg:
        hnd.set_label(hnd.get_label().replace("\n", " "))
    lax = fig.add_axes([0.0, 0.0, 1.0, 0.08]); lax.axis("off")
    lax.legend(handles=leg, loc="center", ncol=4, frameon=False, fontsize=5.6, handlelength=1.4, columnspacing=0.8,
               labelspacing=0.5, borderaxespad=0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor="white"); fig.savefig(str(Path(a.out).with_suffix(".png")), dpi=220, facecolor="white")
    print(f"saved {a.out}; chosen {best_o}, tau {pl.taus[ti] if ti >= 0 else pl.H:.0f} s, speed {s:+.0f}; costs:",
          {o: round(float(t['cost'][rep[o]]), 1) for o in shown}, "unsafe:", [o for o in shown if t["unsafe"][rep[o]]])


if __name__ == "__main__":
    main()
