"""Paper figure: the three behaviours of scripts/measure_behaviour.py, curriculum-RL entry against the final networks.

    python scripts/plot_behaviour.py            # reads results/behaviour/*.csv -> docs/figures/behaviour.pdf/.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("legacy_sa", "Curric.\nRL", "#8a8984"), ("sa", "Final\nSA", "#2a78d6"), ("ma", "Final\nMA", "#1b9e77")]


def summary(df):
    lead = np.array([float(x) for s in df.lead_s.dropna().astype(str) for x in s.split(";") if x != ""])
    los = np.array([int(float(x)) for s in df.los.dropna().astype(str) for x in s.split(";") if x != ""])
    return {"osc_pct": 100 * df.osc_s.sum() / (10 * df.decisions.sum()),
            "swing": float(np.nanmedian(df.swing_deg)) if df.swing_deg.notna().any() else np.nan,
            "stall_pct": 100 * (df.stall_s >= 60).mean(),
            "late_pct": 100 * (lead < 30).mean() if len(lead) else np.nan,
            "los_pct": 100 * los.mean() if len(los) else np.nan,
            "conflicts_per_flight": len(lead) / len(df), "flights": len(df)}


def per_episode(df):
    """Per-episode sums, so whole episodes (all ten MA aircraft together) can be resampled."""
    n_los = df.los.fillna("").astype(str).map(lambda s: sum(int(float(x)) for x in s.split(";") if x != ""))
    return pd.DataFrame({"osc_s": df.osc_s, "dec_s": 10 * df.decisions, "stalled": (df.stall_s >= 60).astype(int),
                         "flights": 1, "conf": df.conflicts, "los": n_los, "episode": df.episode}).groupby("episode").sum()


def paired_change(a, b, reps=2000, seed=0):
    """Final SA (b) minus curriculum RL (a) on the same episodes: change and 95% paired bootstrap interval."""
    A, B = per_episode(a), per_episode(b); assert (A.index == B.index).all()
    rate = {"osc_pct": lambda X, i: 100 * X.osc_s.values[i].sum() / X.dec_s.values[i].sum(),
            "stall_pct": lambda X, i: 100 * X.stalled.values[i].sum() / X.flights.values[i].sum(),
            "los_pct": lambda X, i: 100 * X.los.values[i].sum() / max(X.conf.values[i].sum(), 1)}
    rng = np.random.default_rng(seed); n = len(A); allidx = np.arange(n)
    draws = [rng.integers(0, n, n) for _ in range(reps)]
    out = {}
    for k, f in rate.items():
        d = np.array([f(B, i) - f(A, i) for i in draws])
        out[k] = (f(B, allidx) - f(A, allidx), *np.percentile(d, [2.5, 97.5]))
    return out


if __name__ == "__main__":
    S = {k: summary(pd.read_csv(ROOT / f"results/behaviour/{k}.csv")) for k, _, _ in RUNS}
    for k, v in S.items():
        print(k, {a: round(b, 2) for a, b in v.items()})
    ch = paired_change(pd.read_csv(ROOT / "results/behaviour/legacy_sa.csv"), pd.read_csv(ROOT / "results/behaviour/sa.csv"))
    print("final SA minus curriculum RL, same 200 episodes, 95% paired bootstrap:")
    for k, (d, lo, hi) in ch.items():
        print(f"  {k:<10} {d:+6.2f} pts  [{lo:+.2f}, {hi:+.2f}]" + ("  (includes 0)" if lo <= 0 <= hi else ""))
    panels = [("osc_pct", "(a) Zig-zagging\n(% of flight time)", None),
              ("stall_pct", "(b) Low progress near\nareas (% of flights)", None),
              ("los_pct", "(c) Predicted conflicts\nending in LoS (%)", None)]
    plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(3.45, 1.35), constrained_layout=True)
    for ax, (key, title, note) in zip(axs, panels):
        vals = [S[k][key] for k, _, _ in RUNS]
        ax.bar(range(3), vals, color=[c for _, _, c in RUNS], width=0.62)
        top = max(v for v in vals if np.isfinite(v)) or 1
        for i, (k, _, _) in enumerate(RUNS):
            ax.text(i, vals[i] + 0.03 * top, f"{vals[i]:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0b0b0b")
            if note:
                ax.text(i, -0.30 * top, note(S[k]), ha="center", va="top", fontsize=4.8, color="#52514e")
        ax.set_ylim(0, 1.22 * top); ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l, _ in RUNS], fontsize=5.5)
        ax.set_title(title, fontsize=6.3, loc="left", pad=2); ax.tick_params(length=2, pad=1, labelsize=5.5)
        ax.yaxis.grid(True, color="#e4e3df", lw=0.4); ax.set_axisbelow(True)
    out = ROOT / "docs/figures/behaviour.pdf"
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=220); print("wrote", out)
