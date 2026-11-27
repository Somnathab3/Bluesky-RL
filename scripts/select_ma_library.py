"""Flight library for multi-agent matching: per seed-42 episode, the best recorded BlueSky run of all ten aircraft.

A run replaces the reference flights of an episode only if, aircraft by aircraft, it reaches the goal and has no more
intrusion, restricted-area or sector-exit events or seconds than the reference; among those the one with fewest events, then
fewest seconds in them, then the lowest mean flight time wins, and it must be better than the reference. Recordings are record_ma_bluesky.py stems
(<stem>_flights.csv, <stem>_w*.npz). --out writes one demonstration file covering all 1000 episodes.

    python scripts/select_ma_library.py --ref dft12d=runs/ctde/rec_dft12d --stems c1=runs/ctde/rec_1 ... --out runs/ctde/lib.npz
"""
import argparse, glob, os
import numpy as np, pandas as pd

EV = ["intrusion_events", "restricted_area_events", "sector_exit_events"]
SEC = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]     # the ranking's second safety view


def load(stem):
    d = pd.read_csv(f"{stem}_flights.csv"); d["flight"] = d.flight.astype(int)
    return d.set_index("flight").sort_index()


def choose(ref, runs):
    """ref: flights indexed by episode * 10 + aircraft; runs: {name: flights}. -> Series episode -> name ('' = reference)."""
    base = ref.groupby("episode"); best = {e: ("", (float(g[EV].values.sum()), float(g[SEC].values.sum()), float(g.flight_time.mean()))) for e, g in base}
    for name, d in runs.items():
        r = ref.loc[d.index]
        ok = ((d.waypoint_reached >= r.waypoint_reached) & (d[EV].values <= r[EV].values).all(1)
              & (d[SEC].values <= r[SEC].values + 1e-6).all(1)).groupby(d.episode).all()
        n = d.groupby("episode").size()
        for e, g in d.groupby("episode"):
            k = (float(g[EV].values.sum()), float(g[SEC].values.sum()), float(g.flight_time.mean()))
            if ok[e] and n[e] == 10 and k < best[e][1]:
                best[e] = (name, k)
    return pd.Series({e: v[0] for e, v in best.items()}).sort_index()


def demo():
    f = lambda t, ev=0, ok=1, sec=0: pd.DataFrame(dict(episode=0, waypoint_reached=ok, flight_time=t, intrusion_events=0, sector_exit_events=0,
                                                restricted_area_events=[ev] + [0] * 9, intrusion_time=0, time_outside_sector=0,
                                                time_in_restricted_area=[sec] + [0] * 9), index=range(10))
    r = f(900.0, 1)
    assert choose(r, dict(a=f(800.0, 2)))[0] == "" and choose(r, dict(a=f(800.0, 1)))[0] == "a"
    assert choose(r, dict(a=f(950.0, 0), b=f(700.0, 1)))[0] == "a" and choose(r, dict(a=f(800.0, 1, 0)))[0] == ""
    assert choose(r, dict(a=f(800.0, 1, sec=5)))[0] == ""             # same events, more seconds: not accepted
    swap = f(800.0); swap.loc[3, "restricted_area_events"] = 1          # same total, worse aircraft: not accepted
    assert choose(r, dict(a=swap))[0] == ""


if __name__ == "__main__":
    demo()
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True); p.add_argument("--stems", nargs="*", default=[]); p.add_argument("--out", default=None)
    p.add_argument("--rest", default=None, help="CSV of episodes still flown by the reference")
    a = p.parse_args()
    rn, rs = a.ref.split("=", 1); ref = load(rs); assert len(ref) == 10_000
    stems = dict(s.split("=", 1) for s in a.stems); runs = {n: load(s) for n, s in stems.items()}
    src = choose(ref, runs); print(src.replace("", rn).value_counts().to_string())
    lib = pd.concat([(runs[n] if n else ref)[lambda d: d.episode.isin(src.index[src == n])] for n in src.unique()])
    cl = (lib.waypoint_reached > .5) & (lib[EV].sum(axis=1) == 0)
    print(f"library: {len(lib)} flights, clean {cl.sum()}, events {lib[EV].sum().to_dict()}, seconds per flight {lib[SEC].mean().round(3).to_dict()}, mean time {lib.flight_time.mean():.2f} s "
          f"(reference {ref.flight_time.mean():.2f} s, {ref.restricted_area_events.sum():.0f} restricted)")
    if a.rest:
        pd.DataFrame(dict(episode=src.index[src == ""])).to_csv(a.rest, index=False)
    if a.out:
        parts = {}
        for n in src.unique():
            want = src.index[src == n].values
            for f in sorted(glob.glob(f"{stems[n] if n else rs}_w*.npz")):
                z = np.load(f); keep = np.isin(z["flight"] // 10, want)
                for k in z.files:
                    parts.setdefault(k, []).append(z[k][keep])
        pack = {k: np.concatenate(v) for k, v in parts.items()}
        assert len(np.unique(pack["flight"] // 10)) == 1000
        np.savez(a.out, **pack); print(f"saved {a.out}: {len(pack['act']):,} decisions, {os.path.getsize(a.out) / 1e9:.1f} GB")
