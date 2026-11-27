"""Inference-time hazard inflation: show the policy every hazard as closer than it is.

A pure observation transform between the environment and the actor (v1 used
the same idea and gained ~100 clean episodes per 1000). Margins are in NM and
subtracted from every clearance-type feature in the v2 observation; nothing
in the environment, the scoring or the action mapping changes. Zero margins
are the identity.
"""

from __future__ import annotations

import numpy as np

from .config import ObsConfig


def inflate(obs: dict, cfg: ObsConfig, obstacle_nm: float = 0.0, traffic_nm: float = 0.0, sector_nm: float = 0.0,
            cone_nm: float = 0.0):
    """cone_nm widens the protected radius R -> R + cone_nm inside the collision-cone feature
    (margin = angle - asin(R / d)), which scales with proximity unlike the distance offsets."""
    if obstacle_nm == 0.0 and traffic_nm == 0.0 and sector_nm == 0.0 and cone_nm == 0.0:
        return obs
    out = {k: np.array(v, copy=True) for k, v in obs.items()}
    W = len(cfg.fan_windows_s)
    cn = cfg.clear_norm_nm
    batched = out["fan"].ndim == 3

    def sub(a, margin_norm, lo=-1.0, hi=3.0):
        return np.clip(a - margin_norm, lo, hi)

    fan = out["fan"]
    fan[..., 0:W] = sub(fan[..., 0:W], obstacle_nm / cn)
    fan[..., W:2 * W] = sub(fan[..., W:2 * W], sector_nm / cn)
    fan[..., 2 * W:3 * W] = sub(fan[..., 2 * W:3 * W], traffic_nm / cn)
    own = out["own"]
    own[..., 11] = sub(own[..., 11], obstacle_nm / cn)
    own[..., 12] = sub(own[..., 12], sector_nm / cn)
    own[..., 13] = sub(own[..., 13], traffic_nm / cn)
    ob = out["obstacle"]
    mask = out["obstacle_mask"][..., None] > 0.5
    ob[..., 4] = np.where(mask[..., 0], np.clip(ob[..., 4] - obstacle_nm / 20.0, -3, 3), ob[..., 4])
    ob[..., 7] = np.where(mask[..., 0], np.clip(ob[..., 7] - obstacle_nm / 20.0, -3, 3), ob[..., 7])
    ob[..., 3] = np.where(mask[..., 0], ob[..., 3] + obstacle_nm / 20.0, ob[..., 3])            # radius grows, as in v1
    sec = out["sector"]
    sec[..., 1] = np.clip(sec[..., 1] - sector_nm / 30.0, -3, 3)
    sec[..., 4] = np.clip(sec[..., 4] - sector_nm / 30.0, -3, 3)
    tr = out["traffic"]
    tmask = out["traffic_mask"] > 0.5
    tr[..., 6] = np.where(tmask, np.clip(tr[..., 6] - traffic_nm / 10.0, 0, 3), tr[..., 6])   # DCPA
    if cone_nm > 0.0:
        d_nm = np.maximum(tr[..., 4] * cfg.range_norm_nm, 1e-3)                               # range (NM)
        half_old = np.arcsin(np.clip(5.0 / d_nm, 0.0, 1.0))
        half_new = np.arcsin(np.clip((5.0 + cone_nm) / d_nm, 0.0, 1.0))
        tr[..., 8] = np.where(tmask, tr[..., 8] - (half_new - half_old) / np.pi, tr[..., 8])
    if "mpc_fan" in out:
        Wr = len(cfg.rich_windows_s)
        mf = out["mpc_fan"]
        mf[..., 0:Wr] = sub(mf[..., 0:Wr], obstacle_nm / cn)
        mf[..., Wr:2 * Wr] = sub(mf[..., Wr:2 * Wr], sector_nm / cn)
        mf[..., 2 * Wr:3 * Wr] = sub(mf[..., 2 * Wr:3 * Wr], traffic_nm / cn)
    return out
