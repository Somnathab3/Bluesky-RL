"""CPU planner labels for replica states: the BlueSky-scored LatticePlanner, run in worker processes on the
few official scenarios that only it (not the GPU port) flies clean. Returns the same (K, S) cost table the GPU
planner gives, so the student's KL target is unchanged in form.
"""
from __future__ import annotations

import os
from multiprocessing import get_context

import numpy as np

_STATE = {}


def _init(configs):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import torch; torch.set_num_threads(1)
    from atc_agent.evaluation import materialize
    sc, _ = materialize(1000, 42, 10, 5)
    _STATE["sc"] = sc; _STATE["hz"] = {}; _STATE["pl"] = {}; _STATE["cfg"] = configs


def _hz(i):
    from atc_agent.geometry import HazardField, Polygon2D
    if i not in _STATE["hz"]:
        s = _STATE["sc"][i]; c = np.asarray(s.center, float)
        _STATE["hz"][i] = HazardField(c, [Polygon2D.from_latlon(c, o.vertices) for o in s.obstacles], Polygon2D.from_latlon(c, s.sector), 5.0)
    return _STATE["hz"][i]


def _planner(cfg_id, i):
    from atc_agent.planner import LatticePlanner
    key = (cfg_id, i)
    if key not in _STATE["pl"]:
        _STATE["pl"][key] = LatticePlanner(**_STATE["cfg"][cfg_id])
    return _STATE["pl"][key]


def _label(job):
    i, cfg_id, x, y, hdg, tas, gx, gy, gb, tracks = job
    pl = _planner(cfg_id, i)
    pl.prev_plan = None                      # stateless labels: the student's own history, not the teacher's
    _, _, info = pl.plan(_hz(i), x, y, hdg, tas, (gx, gy), gb, tracks)
    return info["table"]


class CpuLabeler:
    def __init__(self, configs, workers=8):
        """configs: list of LatticePlanner kwargs dicts (cfg_id = position)."""
        self.configs = configs
        self.pool = get_context("spawn").Pool(workers, initializer=_init, initargs=(configs,))
        self.T = {k: int(round(c.get("horizon_s", 120.0) / c.get("dt_s", 2.0))) for k, c in enumerate(configs)}
        self.dt = {k: float(c.get("dt_s", 2.0)) for k in range(len(configs)) for c in [configs[k]]}

    def label(self, jobs):
        return self.pool.map(_label, jobs, chunksize=1) if jobs else []

    def close(self):
        self.pool.close(); self.pool.join()
