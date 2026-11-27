"""Greedy BlueSky search for one seed-42 multi-agent episode with every feasible flight clean in a single run.

The episode is flown by --model, with some aircraft steered (a start specification: route variants, reference
tracks or candidate-action sequences, as in ma_route_record.py). After each run, every feasible flight that is not
clean is tried with each of its clean action sequences found in earlier recordings (open-loop replay of the
candidate indices it flew there); all trials of one round go to BlueSky in one ma_route_record.py call, and the trial
with the most clean feasible flights becomes the new start. Stops when the episode is fully clean, when no trial
improves it, or after --rounds rounds. Every trial is a recording (<out>_r<round>_w0.npz / _flights.csv), so the
best run can be patched into the demonstrations with patch_ma_demos.py.

    python scripts/ma_episode_search.py --episode 458 --start runs/unsolved_ma/start_458.json --out runs/demos/ma_ep458
"""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def clean(t):
    return (t.waypoint_reached > 0.5) & (t.intrusion_events == 0) & (t.restricted_area_events == 0) & (t.sector_exit_events == 0)


def sources(flight, exclude=()):
    """Clean recorded action sequences of one flight: [(label, actions)], de-duplicated."""
    out, seen = [], set()
    for csv in sorted(glob.glob(str(ROOT / "runs" / "demos" / "ma_*_flights.csv"))):
        stem = csv[: -len("_flights.csv")]
        if any(x in stem for x in exclude):
            continue
        t = pd.read_csv(csv); t = t[t.flight == flight]
        if t.empty:
            continue
        jobs = t.job.tolist() if "job" in t else [None] * len(t)
        if None in jobs and len(t) > 1:
            continue                                              # several runs in one shard without job ids
        for (_, row), job in zip(t.iterrows(), jobs):
            if not bool(clean(row.to_frame().T).iloc[0]):
                continue
            acts = []
            for sh in sorted(glob.glob(f"{stem}_w*.npz")):
                z = np.load(sh); keep = z["flight"] == flight
                if job is not None:
                    if "job" not in z.files:
                        keep[:] = False
                    else:
                        keep &= z["job"] == job
                acts += z["act"][keep].tolist()
            key = tuple(acts)
            if acts and key not in seen:
                seen.add(key); out.append((f"{Path(stem).name}#{job}" if job is not None else Path(stem).name, acts))
    for base in ("ma_bs_best3.npz", "ma_bs_best5.npz"):            # the merged demonstration files
        z = np.load(ROOT / "runs" / "demos" / base); acts = z["act"][z["scenario"] == flight].tolist(); key = tuple(acts)
        if acts and key not in seen:
            seen.add(key); out.append((base, acts))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--episode", type=int, required=True)
    p.add_argument("--model", default="models/ma_final.pt"); p.add_argument("--start", required=True, help="JSON steer dict")
    p.add_argument("--rounds", type=int, default=6); p.add_argument("--max-trials", type=int, default=24)
    p.add_argument("--out", required=True)
    p.add_argument("--turn-k", type=float, default=None, help="passed to ma_route_record.py for track steering")
    a = p.parse_args()
    imp = set(json.load(open(ROOT / "scripts" / "data" / "ma_flagged_flights.json")))
    e = a.episode; feas = [k for k in range(10) if f"{e},{k}" not in imp]
    steer = json.load(open(a.start)); pools, best = {}, None
    py = sys.executable
    for rnd in range(a.rounds + 1):
        if rnd == 0:
            trials = [("start", steer)]
        else:
            bad = [k for k in feas if not cur_clean[k]]
            trials = []
            for k in bad:
                if k not in pools:
                    pools[k] = sources(e * 10 + k, exclude=[f"ma_ep{e}_"])
                for label, acts in pools[k]:
                    if len(trials) < a.max_trials:
                        trials.append((f"KL{k + 1:02d}<{label}", {**steer, str(k): dict(actions=acts)}))
            if not trials:
                print(f"round {rnd}: no untried sources for {['KL%02d' % (k + 1) for k in bad]}; stop", flush=True); break
        jobs = [dict(episode=e, steer=st) for _, st in trials]
        jf = f"{a.out}_r{rnd}_jobs.json"; json.dump(jobs, open(jf, "w"))
        subprocess.run([py, str(ROOT / "scripts" / "ma_route_record.py"), "--model", a.model, "--jobs", jf,
                        "--impossible", str(ROOT / "scripts" / "data" / "ma_flagged_flights.json"), "--out", f"{a.out}_r{rnd}"]
                       + (["--turn-k", str(a.turn_k)] if a.turn_k else []),
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t = pd.read_csv(f"{a.out}_r{rnd}_flights.csv"); t["k"] = t.flight % 10; t["c"] = clean(t)
        scores = []
        for j, (label, st) in enumerate(trials):
            d = t[t.job == j].set_index("k").c
            scores.append((sum(bool(d.get(k, False)) for k in feas), j))
        sc, j = max(scores)
        d = t[t.job == j].set_index("k").c
        print(f"round {rnd}: {len(trials)} trials, best {sc}/{len(feas)} ({trials[j][0]}), not clean "
              f"{['KL%02d' % (k + 1) for k in feas if not bool(d.get(k, False))]}", flush=True)
        if best is None or sc > best[0]:
            best = (sc, f"{a.out}_r{rnd}#{j}", trials[j][1])
        if rnd > 0 and sc <= cur_score:
            print("no improvement; stop", flush=True); break
        steer, cur_score = trials[j][1], sc
        cur_clean = {k: bool(d.get(k, False)) for k in feas}
        for k in [k for k in feas if not cur_clean[k]]:          # sources already tried this round are not retried
            tried = {tuple(trials[i][1].get(str(k), {}).get("actions", [])) for i in range(len(trials))}
            if k in pools:
                pools[k] = [(l, s) for l, s in pools[k] if tuple(s) not in tried]
        if sc == len(feas):
            break
    print(f"BEST episode {e}: {best[0]}/{len(feas)} feasible clean in {best[1]}", flush=True)
    json.dump(dict(episode=e, clean=best[0], feasible=len(feas), run=best[1], steer=best[2]), open(f"{a.out}_best.json", "w"))
