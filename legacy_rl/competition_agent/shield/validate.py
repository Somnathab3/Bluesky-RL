"""Replay-validate the projector against recorded control steps.

    python -m competition_agent.shield.validate [parquet ...]

Predicts each step's end-of-step heading and CAS from the previous step's
state plus the action actually taken, and reports the error distribution.
Terminal steps are excluded: competition_env.py:251 breaks out of the
action_frequency loop the moment the waypoint is captured, so the last step of
a successful episode is shorter than 10 s and is not a dynamics error.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from competition_agent.shield.projector import (
    project_step, speed_target_symmetric, speed_target_asymmetric)

DEFAULT = ["artifacts/final/results/single_agent/dev1000_A_seed3042.parquet"]


def _infer_mapping(d):
    """Pick the speed mapping from the recorded requested_speed_ms range."""
    lo, hi = d['requested_speed_ms'].min(), d['requested_speed_ms'].max()
    if lo < 130.0:
        return speed_target_asymmetric, 'asymmetric [100,163]'
    return speed_target_symmetric, 'symmetric [135,165]'


def validate(path: str) -> dict:
    d = pd.read_parquet(path).sort_values(["episode", "step"]).reset_index(drop=True)
    g = d.groupby("episode")
    d["hdg_prev"] = g["heading_deg"].shift(1)
    d["cas_prev"] = g["achieved_cas_ms"].shift(1)
    d["tas_prev"] = g["achieved_tas_ms"].shift(1)
    d["is_last"] = d["step"] == g["step"].transform("max")

    w = d.dropna(subset=["hdg_prev", "cas_prev", "tas_prev"])
    w = w[~w["is_last"]]
    speed_target, mapping_name = _infer_mapping(d)

    pred_h = np.empty(len(w))
    pred_c = np.empty(len(w))
    for i, r in enumerate(w.itertuples(index=False)):
        h, c, _ = project_step(r.hdg_prev, r.cas_prev, r.tas_prev,
                               r.action_heading, r.action_speed, dt_s=1.0, n=10,
                               speed_target=speed_target)
        pred_h[i], pred_c[i] = h[-1], c[-1]

    herr = np.abs(((pred_h - w["heading_deg"].to_numpy()) + 180.0) % 360.0 - 180.0)
    cerr = np.abs(pred_c - w["achieved_cas_ms"].to_numpy())
    cmd = np.abs(w["action_heading"].to_numpy() * 45.0)
    tas = w["tas_prev"].to_numpy()
    sat = cmd > (2729.0 / tas)

    return {
        "file": Path(path).name, "n": len(w), "mapping": mapping_name,
        "hdg_mean": herr.mean(), "hdg_p99": np.quantile(herr, 0.99), "hdg_max": herr.max(),
        "hdg_lin_p99": np.quantile(herr[~sat], 0.99), "hdg_sat_p99": np.quantile(herr[sat], 0.99),
        "sat_frac": sat.mean(),
        "cas_mean": cerr.mean(), "cas_p99": np.quantile(cerr, 0.99), "cas_max": cerr.max(),
    }


def main(argv):
    paths = argv[1:] or DEFAULT
    for p in paths:
        r = validate(p)
        print(f"\n{r['file']}  ({r['n']} non-terminal steps, "
              f"{100*r['sat_frac']:.1f}% turn-saturated, {r['mapping']})")
        print(f"  heading err  mean={r['hdg_mean']:.4f}  p99={r['hdg_p99']:.4f}  max={r['hdg_max']:.4f} deg")
        print(f"     unsaturated p99={r['hdg_lin_p99']:.6f}   saturated p99={r['hdg_sat_p99']:.4f} deg")
        print(f"  CAS err      mean={r['cas_mean']:.4f}  p99={r['cas_p99']:.4f}  max={r['cas_max']:.4f} m/s")


if __name__ == "__main__":
    main(sys.argv)
