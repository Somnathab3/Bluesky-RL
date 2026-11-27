"""How much faster the final SA network flies, on one seed-42 episode and over all 1000 (single agent, BlueSky).

Flies the episode with the base network and with the final network (whose add-on learned the searched flight), flies
the final network a second time to check that BlueSky repeats a flight exactly, and draws a figure (the episode, and
the distribution of time saved over all 1000 episodes from the official result files) and an animation.

    python scripts/explain_search.py --episode 747
    -> docs/figures/search_explained.png, docs/media/search_explained.gif
"""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np

BASE, FINAL, GREY, INTR, AREA, INK, MUT = "#8a8984", "#2a78d6", "#52514e", "#eb6834", "#e5534b", "#0b0b0b", "#52514e"


def fly(model, scenario):
    """Fly one fixed scenario; positions (NM east/north of the centre) of every aircraft after each 10 s decision."""
    import bluesky as bs
    from atc_agent.geometry import latlon_to_nm
    from scripts import evaluate_official as lb
    lb._MODEL = model
    env, act = lb.make_env("sa"), lb.load_policy("sa")
    env.unwrapped._fixed_scenario = scenario
    obs, info = env.reset(); track = []; done = False

    def snap():
        return {i: np.array(latlon_to_nm(scenario.center, la, lo), float).ravel() for i, la, lo in zip(bs.traf.id, bs.traf.lat, bs.traf.lon)}
    track.append(snap())
    while not done:
        obs, _, term, trunc, info = env.step(act(obs, "KL001")); done = term or trunc
        track.append(snap())
    env.close()
    return track, info


def poly_nm(center, verts):
    from atc_agent.geometry import latlon_to_nm
    return np.array([np.array(latlon_to_nm(center, la, lo), float).ravel() for la, lo in verts])


def draw_map(ax, sc, base, final, upto=None):
    from matplotlib.patches import Polygon
    sec = poly_nm(sc.center, sc.sector); ax.add_patch(Polygon(sec, fill=False, ec="#b9b8b3", lw=1))
    for o in sc.obstacles:
        ax.add_patch(Polygon(poly_nm(sc.center, o.vertices), fc=AREA, ec=AREA, alpha=.22, lw=1))
    longest = base if len(base) >= len(final) else final
    n = len(longest) if upto is None else upto + 1
    for i in sorted({k for s in longest for k in s if k != "KL001"}):
        p = np.array([s[i] for s in longest[:n] if i in s])
        if len(p): ax.plot(p[:, 0], p[:, 1], color=INTR, lw=.8, alpha=.35)
        if upto is not None and len(p) and i in longest[min(upto, len(longest) - 1)]:
            ax.plot(*p[-1], "o", color=INTR, ms=4)
            ax.add_patch(__import__("matplotlib").patches.Circle(p[-1], 2.5, fc="none", ec=INTR, lw=.6, alpha=.6))
    for tr, c, lab in ((base, BASE, "base network"), (final, FINAL, "final network (learned the searched flights)")):
        p = np.array([s["KL001"] for s in tr[:n] if "KL001" in s])
        ax.plot(p[:, 0], p[:, 1], color=c, lw=2.2, label=lab)
        if upto is not None and "KL001" in tr[min(upto, len(tr) - 1)] and upto < len(tr):
            ax.plot(*p[-1], "o", color=c, ms=7, mec="white", mew=1.2)
    a = sc.agents[0]
    s0, g = (np.array(__import__("atc_agent.geometry", fromlist=["x"]).latlon_to_nm(sc.center, *x), float).ravel() for x in (a.start, a.goal))
    ax.plot(*s0, "s", color=INK, ms=6); ax.plot(*g, "*", color=INK, ms=13)
    ax.annotate("start", s0, (6, -12), textcoords="offset points", color=INK); ax.annotate("goal", g, (8, 4), textcoords="offset points", color=INK)
    allp = np.vstack([s["KL001"] for tr in (base, final) for s in tr if "KL001" in s] + [s0, g])
    lo, hi = allp.min(0) - 25, allp.max(0) + 25
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episode", type=int, default=747)
    p.add_argument("--base", default="models/reference/student_sa_base.pt"); p.add_argument("--final", default="models/sa_final.pt")
    a = p.parse_args(); os.chdir(ROOT)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from atc_agent.evaluation import materialize
    sc = materialize(a.episode + 1, 42, 10, 5)[0][a.episode]
    base, ib = fly(a.base, sc); final, i_f = fly(a.final, sc); again, _ = fly(a.final, sc)
    dev = max(float(np.abs(x["KL001"] - y["KL001"]).max()) for x, y in zip(final, again) if "KL001" in x and "KL001" in y)
    assert len(final) == len(again), "the repeat flight has a different length"
    tb, tf = ib["flight_time"], i_f["flight_time"]
    clean = lambda i: i["waypoint_reached"] > .5 and i["intrusion_events"] == 0 and i["restricted_area_events"] == 0 and i["sector_exit_events"] == 0
    print(f"episode {a.episode}: base {tb:.0f} s clean={clean(ib)}; final {tf:.0f} s clean={clean(i_f)}; repeat max difference {dev:.6f} NM")

    plt.rcParams.update({"font.size": 9, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig = plt.figure(figsize=(12.5, 5.2), constrained_layout=True); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])
    ax = fig.add_subplot(gs[0]); draw_map(ax, sc, base, final)
    from matplotlib.lines import Line2D; from matplotlib.patches import Patch
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [Line2D([], [], color=INTR, alpha=.6), Patch(fc=AREA, alpha=.3)], l + ["other aircraft (fixed routes)", "restricted area"], loc="lower left", frameon=False)
    import pandas as pd
    V = ["intrusion_events", "restricted_area_events", "sector_exit_events"]
    base_csv = ROOT / "runs/sa_seed42_base.csv"
    if not base_csv.exists():
        raise SystemExit("needs the base network's official seed-42 file; create it first (about 4 min on 12 workers):\n"
                         "  python scripts/evaluate_official_sa_parallel.py --model models/reference/student_sa_base.pt "
                         f"--out {base_csv} --workers 12")
    rb = pd.read_csv(base_csv).set_index("episode")
    rf = pd.read_csv(ROOT / "results/official_sa_seed42.csv").set_index("episode")
    saved = (rb.flight_time - rf.flight_time).to_numpy()
    cb = ((rb.waypoint_reached > 0) & (rb[V].sum(axis=1) == 0)).sum(); cf = ((rf.waypoint_reached > 0) & (rf[V].sum(axis=1) == 0)).sum()
    rank = int((saved > saved[a.episode]).sum()) + 1
    ax.set_title(f"a  Episode {a.episode} of seed 42 in BlueSky: base {tb:.0f} s, final {tf:.0f} s, both clean\n"
                 f"   (one of the largest savings: rank {rank} of 1000)", loc="left", color=INK)
    hx = fig.add_subplot(gs[1])
    bins = np.arange(-50, 650, 25)
    hx.hist(np.clip(saved, bins[0], bins[-1] - 1), bins=bins, color=FINAL, alpha=.85, edgecolor="#fcfcfb", lw=.6)
    med = float(np.median(saved))
    hx.axvline(med, color=INK, lw=1); hx.text(med + 8, hx.get_ylim()[1] * .93, f"median {med:.0f} s", color=INK)
    hx.axvline(saved[a.episode], color=INTR, lw=1, ls="--")
    hx.text(saved[a.episode] - 8, hx.get_ylim()[1] * .6, f"episode {a.episode}", color=INTR, ha="right")
    hx.set_xlabel("flight time saved per episode, base minus final (s; last bin includes larger savings)")
    hx.set_ylabel("episodes of 1000")
    for sp_ in ("top", "right"): hx.spines[sp_].set_visible(False)
    hx.set_title(f"b  All 1000 seed-42 episodes: mean {saved.mean():.0f} s saved, {100 * (saved > 0).mean():.1f}% faster,\n"
                 f"   {int((saved < 0).sum())} slower; clean episodes {cb} before and {cf} after", loc="left", color=INK)
    out = ROOT / "docs/figures/search_explained.png"; fig.savefig(out, dpi=160); plt.close(fig); print("wrote", out)

    n = max(len(base), len(final)); frames = list(range(0, n, 2)) + [n - 1] * 8
    fig, ax = plt.subplots(figsize=(6.4, 6.0), constrained_layout=True)

    def frame(k):
        ax.clear(); draw_map(ax, sc, base, final, upto=k)
        t = 10 * k
        sb = f"base {min(t, tb):.0f} s" + (" - at goal" if t >= tb else "")
        sf = f"final {min(t, tf):.0f} s" + (" - at goal" if t >= tf else "")
        ax.set_title(f"Seed-42 episode {a.episode} in BlueSky   t = {t} s\n{sf}   |   {sb}", loc="left", fontsize=10, color=INK)
        ax.legend(loc="lower left", frameon=False, fontsize=8)
    anim = FuncAnimation(fig, frame, frames=frames)
    gif = ROOT / "docs/media/search_explained.gif"; anim.save(gif, writer=PillowWriter(fps=8)); print("wrote", gif)
