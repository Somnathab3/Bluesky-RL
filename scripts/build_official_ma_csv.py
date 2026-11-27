"""Rebuild the official multi-agent CSV (python -m scripts.evaluate_competition --env ma) from a parallel
evaluation of the same model (scripts/evaluate_ma.py), without the 2-3 hour sequential rerun.

The two runs fly identical BlueSky episodes (verified on the 99.05% model: all 9 metrics identical on 10 000
flights). The official file differs only in layout: the scenario fingerprint column, rows in each episode in the
order the aircraft finished, and the official writer's number formatting. This script reproduces that layout and,
with --check, compares the result byte for byte with an official file.

    python scripts/build_official_ma_csv.py --parallel results/ma_seed42_student_ma_9937.csv --out results/official_ma_seed42_rebuilt.csv
"""
import argparse, csv, dataclasses, hashlib, io, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

from scripts.evaluate_official import METRIC_KEYS, _round
from evaluate_ma import materialize_ma

INT_KEYS = ("waypoint_reached", "intrusion_events", "restricted_area_events", "sector_exit_events")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--parallel", required=True); p.add_argument("--out", required=True)
    p.add_argument("--check", default=None, help="an official CSV to compare byte for byte")
    a = p.parse_args()
    sc = materialize_ma(1000, 42)
    H = [hashlib.sha256(json.dumps(_round(dataclasses.asdict(s)), sort_keys=True, default=float).encode()).hexdigest()[:16] for s in sc]
    d = pd.read_csv(a.parallel, float_precision="round_trip")   # exact floats, as written
    d["k"] = d.agent_id.str[4:].astype(int)
    d = d.sort_values(["episode", "flight_time", "k"], kind="stable")
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=["episode", "agent_id", "scenario_hash"] + METRIC_KEYS, extrasaction="ignore", lineterminator="\r\n")
    w.writeheader()
    for r in d.itertuples(index=False):
        row = {"episode": int(r.episode), "agent_id": r.agent_id, "scenario_hash": H[int(r.episode)]}
        for k in METRIC_KEYS:
            v = getattr(r, k)
            row[k] = int(v) if k in INT_KEYS else float(v)
        w.writerow(row)
    data = buf.getvalue().encode()
    open(a.out, "wb").write(data)
    print(f"wrote {a.out}: {len(d)} rows")
    if a.check:
        ref = open(a.check, "rb").read()
        print("byte-identical to", a.check, ":", ref == data, f"({len(ref)} vs {len(data)} bytes)")
        if ref != data:
            rl, dl = ref.decode().splitlines(), data.decode().splitlines()
            bad = [i for i, (x, y) in enumerate(zip(rl, dl)) if x != y]
            print(f"  differing lines: {len(bad)} of {len(rl)}; first: {bad[:3]}")
            for i in bad[:3]:
                print("   official:", rl[i]); print("   rebuilt: ", dl[i])
