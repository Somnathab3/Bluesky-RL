"""Continuous risk features around the 5 NM protected-zone threshold.

These are physics/observation-layer features, not reward terms: they turn
TCPA/DCPA into a bounded, differentiable-in-spirit signal that's non-zero
*before* an official loss of separation happens, per AGENTS.md section 18.
How a reward function weights or combines them is a Phase 4 decision, not
this module's concern.

    risk_distance = sigmoid((safe_distance - DCPA) / sigma_distance)
    risk_time     = sigmoid((lookahead     - TCPA) / sigma_time)
    risk_pair     = risk_distance * risk_time * approaching_mask

Defaults: safe_distance = 5 NM (the official intrusion threshold, in
whatever distance unit the caller's DCPA is already in -- this module does
not do unit conversion), lookahead = 240 s (project owner's original brief
suggested 180-300 s; 240 s is the midpoint, override per experiment).
"""

import numpy as np

DEFAULT_SAFE_DISTANCE = 5.0     # NM -- matches the official intrusion threshold
DEFAULT_LOOKAHEAD_S = 240.0
DEFAULT_SIGMA_DISTANCE = 2.0    # NM -- risk reaches ~0.5 within ~2NM of the threshold
DEFAULT_SIGMA_TIME = 30.0       # s


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def zone_clearance(range_now, protected_radius=DEFAULT_SAFE_DISTANCE):
    """Signed distance to the protected-zone boundary: positive outside,
    negative when already penetrating (same unit as range_now)."""
    return np.asarray(range_now, dtype=float) - protected_radius


def risk_distance(dcpa, safe_distance=DEFAULT_SAFE_DISTANCE, sigma_distance=DEFAULT_SIGMA_DISTANCE):
    """0 (safe, DCPA >> safe_distance) -> 1 (DCPA well inside safe_distance)."""
    return _sigmoid((safe_distance - np.asarray(dcpa, dtype=float)) / sigma_distance)


def risk_time(tcpa, lookahead=DEFAULT_LOOKAHEAD_S, sigma_time=DEFAULT_SIGMA_TIME):
    """0 (far in the future / not converging) -> 1 (converging imminently)."""
    return _sigmoid((lookahead - np.asarray(tcpa, dtype=float)) / sigma_time)


def pairwise_risk(dcpa, tcpa, approaching_mask=None,
                   safe_distance=DEFAULT_SAFE_DISTANCE, lookahead=DEFAULT_LOOKAHEAD_S,
                   sigma_distance=DEFAULT_SIGMA_DISTANCE, sigma_time=DEFAULT_SIGMA_TIME):
    """Combined continuous pre-conflict risk in [0, 1] (before masking).
    `approaching_mask` should be 0/1 (or bool) per pair, e.g. from a real
    "is TCPA finite and not clamped to the horizon" check upstream -- this
    function does not compute that itself, it only applies it.
    """
    rd = risk_distance(dcpa, safe_distance, sigma_distance)
    rt = risk_time(tcpa, lookahead, sigma_time)
    risk = rd * rt
    if approaching_mask is not None:
        risk = risk * np.asarray(approaching_mask, dtype=float)
    return risk
