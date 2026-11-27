"""Widen a student checkpoint to take the 45 route features (ObsConfig.path_fan) without changing its behaviour.
An already widened checkpoint is copied unchanged, so --clear-weight alone switches its route field to the
clearance-weighted one.

The route features are appended last to the context input of every feature extractor (actor, q1, q2); the new
input columns of the first context layer start at zero, so the widened network computes exactly what the old
one did until training moves those weights.

    python scripts/widen_for_path.py --init runs/student_ma_1M_9697.pt --out runs/student_ma_path_init.pt
"""
import argparse, os, sys
from dataclasses import asdict, replace
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from atc_agent.config import ObsConfig
from atc_agent.observation import ObservationBuilder
from atc_agent.policy import _dataclass_from
from atc_agent.student import Student

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--init", required=True); p.add_argument("--out", required=True)
    p.add_argument("--clear-weight", type=float, default=None, help="set ObsConfig.path_clear_weight (route-field clearance weighting)")
    a = p.parse_args()
    ck = torch.load(a.init, map_location="cpu"); meta = dict(ck["meta"])
    obs_cfg = replace(_dataclass_from(ObsConfig, meta["obs"]), path_fan=True)
    if a.clear_weight is not None:
        obs_cfg = replace(obs_cfg, path_clear_weight=a.clear_weight)
    meta["obs"] = asdict(obs_cfg)
    new = Student(ObservationBuilder(obs_cfg).space(), meta["offsets"], meta["speeds"], meta.get("hidden", 256))
    sd = new.state_dict(); old = ck["model"]; widened = []
    for k, v in old.items():
        if sd[k].shape == v.shape:
            sd[k] = v
        else:                                      # the first context layer: keep the old columns, zero the new ones
            assert k.endswith("ext.ctx.0.weight") and sd[k].shape[0] == v.shape[0], k
            w = torch.zeros_like(sd[k]); w[:, : v.shape[1]] = v; sd[k] = w; widened.append(k)
    new.load_state_dict(sd)
    torch.save({"model": new.state_dict(), "meta": meta}, a.out)
    print(f"widened {widened}; saved {a.out}")
