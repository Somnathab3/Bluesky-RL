"""Paper figure: the final SA and MA networks on seed 42 (training) against the five unseen seeds, per safety objective.

    python scripts/plot_final_results.py     # -> docs/figures/final_results.pdf/.png

Bars: seed 42 (official result files) and the mean over the five unseen seeds (results/unseen_seeds/*_final_*);
whiskers on the unseen bar: lowest and highest of the five seeds. All values per flight, over all flights.
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EV = ["intrusion_events", "restricted_area_events", "sector_exit_events"]
SEED42, UNSEEN = "#2a78d6", "#eb6834"          # validated pair (dataviz validate_palette.js, light mode)
METRICS = [("not_clean", "Not clean (%)"), ("intrusion_time", "Intrusion time (s)"),
           ("time_in_restricted_area", "Area time (s)"), ("time_outside_sector", "Outside sector (s)")]


def per_flight(d):
    clean = (d.waypoint_reached > 0.5) & (d[EV].sum(axis=1) == 0)
    return {"not_clean": 100 * (1 - clean.mean()), "goal_missed": 100 * (1 - (d.waypoint_reached > 0.5).mean()),
            "intrusion_time": d.intrusion_time.mean(), "time_in_restricted_area": d.time_in_restricted_area.mean(),
            "time_outside_sector": d.time_outside_sector.mean(), "flight_time": d.flight_time.mean()}


def unseen(kind):
    per = [per_flight(pd.read_csv(f)) for f in sorted(glob.glob(str(ROOT / f"results/unseen_seeds/{kind}_final_seed*.csv")))]
    assert len(per) == 5
    allf = per_flight(pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / f"results/unseen_seeds/{kind}_final_seed*.csv")))]))
    return allf, {k: min(p[k] for p in per) for k in allf}, {k: max(p[k] for p in per) for k in allf}


if __name__ == "__main__":
    s42 = {"SA": per_flight(pd.read_csv(ROOT / "results/official_sa_seed42.csv")),
           "MA": per_flight(pd.read_csv(ROOT / "results/official_ma_seed42.csv"))}
    un = {"SA": unseen("sa"), "MA": unseen("ma")}
    for k in ("SA", "MA"):
        print(k, "seed42", {m: round(v, 3) for m, v in s42[k].items()})
        print(k, "unseen", {m: round(v, 3) for m, v in un[k][0].items()})
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "sans-serif"})
    # radar: one panel per track; each axis scaled to that track's largest value (unseen maximum included), so both
    # panels fill their area; the light band spans the lowest to highest unseen seed
    ang = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False) + np.pi / 4
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.85), subplot_kw={"polar": True}, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.01, wspace=0.12)
    close = lambda v: np.append(v, v[0])
    for ax, k in zip(axs, ("SA", "MA")):
        top = {key: max(un[k][2][key], s42[k][key]) or 1.0 for key, _ in METRICS}
        r42 = np.array([s42[k][key] / top[key] for key, _ in METRICS])
        rm, rlo, rhi = (np.array([un[k][j][key] / top[key] for key, _ in METRICS]) for j in (0, 1, 2))
        A = close(ang)
        from matplotlib.path import Path as MPath
        from matplotlib.patches import PathPatch
        ring = lambda r: list(zip(A, close(r)))                      # band = highest-seed polygon minus lowest-seed one
        verts = ring(rhi) + ring(rlo)[::-1]
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(A) - 2) + [MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes + codes), facecolor=UNSEEN, alpha=0.18, lw=0))
        ax.plot(A, close(rm), color=UNSEEN, lw=1.4, marker="o", ms=3)
        ax.plot(A, close(r42), color=SEED42, lw=1.4, marker="o", ms=3)
        fmt = lambda v: f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        names = ["Not clean (%)", "Intrusion\ntime (s)", "Area time (s)", "Outside\nsector (s)"]
        ax.set_xticks(ang)
        ax.set_xticklabels([f"{n}\n{fmt(s42[k][key])} / {fmt(un[k][0][key])}" for n, (key, _) in zip(names, METRICS)],
                           fontsize=5.6, linespacing=0.95)
        ax.tick_params(axis="x", pad=6)
        ax.set_ylim(0, 1.1); ax.set_yticks([0.5, 1.0]); ax.set_yticklabels([])
        ax.grid(color="#e4e3df", lw=0.4); ax.spines["polar"].set_color("#c9c8c3"); ax.spines["polar"].set_linewidth(0.4)
        ax.set_title(k, fontsize=7.5, fontweight="bold", pad=6)
    h = [plt.Line2D([], [], color=SEED42, lw=1.2, marker="o", ms=2.5), plt.Line2D([], [], color=UNSEEN, lw=1.2, marker="o", ms=2.5)]
    fig.legend(h, ["Seed 42 (training)", "Unseen seeds (mean; band: range of 5)"],
               loc="outside lower center", ncol=2, frameon=False, fontsize=6)
    out = ROOT / "docs/figures/final_results.pdf"
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=220); print("wrote", out)
