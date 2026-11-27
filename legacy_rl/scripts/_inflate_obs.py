"""Re-export of the shipped hazard-margin transform.

The implementation moved into competition_agent/inference/hazard_margin.py when
the shipped inference path gained the ability to apply it. This shim keeps the
analysis scripts working and guarantees they exercise the same code the entry
runs, rather than a copy that can drift.
"""
from competition_agent.inference.hazard_margin import (  # noqa: F401
    AFFECTED_KEYS,
    CLEARANCE_NORM_M,
    DCPA_NORM_M,
    NM2M,
    NORM_CLIP,
    RADIUS_NORM,
    SECTOR_CLEARANCE_NORM_M,
    inflate,
)
