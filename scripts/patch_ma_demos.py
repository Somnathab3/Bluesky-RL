"""Replace single flights of a seed-42 multi-agent demonstration file with clean BlueSky recordings.

The base file (merge_ma_demos.py) holds every decision of all 10 000 seed-42 flights, including the network's own
failed flights. Each --use item names a recording (record_ma_bluesky.py or ma_route_record.py stem, optionally
#job for a multi-job route recording) and the flights to take from it; each must be clean there on BlueSky. Every
decision of those flights in the base is dropped and the recorded ones put in their place.

    python scripts/patch_ma_demos.py --base runs/demos/ma_bs_best3.npz \
        --use runs/demos/ma_r3_s112:1474,2553 runs/demos/ma_route_final#0:7853 --out runs/demos/ma_bs_best4.npz
"""
import argparse, glob, json
import numpy as np, pandas as pd


def clean(fl):
    return (fl.waypoint_reached > 0.5) & (fl.intrusion_events == 0) & (fl.restricted_area_events == 0) & (fl.sector_exit_events == 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--base", required=True); p.add_argument("--out", required=True)
    p.add_argument("--use", nargs="+", required=True, help="stem[#job]:flight,flight,... or stem[#job]:eEPISODE for all ten flights")
    p.add_argument("--impossible", default=None, help="JSON of 'episode,aircraft' keys that may be taken unclean (whole-episode swaps)")
    a = p.parse_args()
    impossible = set(json.load(open(a.impossible))) if a.impossible else set()
    base = np.load(a.base); keys = [k for k in base.files if k.startswith("obs_")] + ["act"]
    taken, parts = set(), {k: [] for k in keys + ["scenario"]}
    for item in a.use:
        src, flights = item.rsplit(":", 1)
        flights = [int(flights[1:]) * 10 + k for k in range(10)] if flights.startswith("e") else [int(x) for x in flights.split(",")]
        stem, job = (src.split("#") + [None])[:2]; job = None if job is None else int(job)
        fl = pd.read_csv(f"{stem}_flights.csv")
        if job is not None:
            fl = fl[fl.job == job]
        for f in flights:
            row = fl[fl.flight == f]
            assert len(row) == 1, f"{src}: flight {f} recorded {len(row)} times (name the job)"
            assert bool(clean(row).iloc[0]) or f"{f // 10},{f % 10}" in impossible, f"{src}: flight {f} is not clean"
            assert f not in taken, f"flight {f} given twice"
            taken.add(f)
        n = 0
        for shard in sorted(glob.glob(f"{stem}_w*.npz")):
            z = np.load(shard); keep = np.isin(z["flight"], flights)
            if job is not None:
                keep &= z["job"] == job
            for k in keys:
                parts[k].append(z[k][keep])
            parts["scenario"].append(z["flight"][keep]); n += int(keep.sum())
        print(f"{src}: flights {flights}, {n} decisions")
    drop = np.isin(base["scenario"], list(taken))
    pack = {k: np.concatenate([base[k][~drop]] + parts[k]) for k in keys}
    pack["scenario"] = np.concatenate([base["scenario"][~drop]] + parts["scenario"])
    assert len(np.unique(pack["scenario"])) == len(np.unique(base["scenario"])), "flight set changed"
    np.savez(a.out, **pack)
    print(f"saved {a.out}: replaced {len(taken)} flights ({int(drop.sum())} -> {sum(len(x) for x in parts['act'])} decisions), "
          f"{len(pack['act']):,} decisions in all")
