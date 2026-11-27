"""Final competition entry: TQC + frozen structured observation + minimal
reward + bounded absolute heading/speed action mapping.

Single-agent:  o -> pi_theta(o) -> (heading, speed)
Multi-agent:   one shared TQC actor, queried independently per aircraft on that
               aircraft's own local observation (decentralized execution,
               parameter sharing, no centralized information at inference).

Public entry points:
    python -m competition_entry.evaluate --env sa
    python -m competition_entry.evaluate --env ma
    python -m competition_entry.train
"""

from competition_entry.config import (
    CSV_KEYS,
    DEV_SEEDS,
    MDP,
    OFFICIAL,
    OFFICIAL_METRIC_KEYS,
    OFFICIAL_SEED,
    SeedProtectionError,
    assert_seed_allowed,
)
from competition_entry.env import make_ma_env, make_sa_env
from competition_entry.policy import load_final_policy

__all__ = [
    "CSV_KEYS", "DEV_SEEDS", "MDP", "OFFICIAL", "OFFICIAL_METRIC_KEYS",
    "OFFICIAL_SEED", "SeedProtectionError", "assert_seed_allowed",
    "make_sa_env", "make_ma_env", "load_final_policy",
]
