"""Canonical inference path for the final single-agent and multi-agent
competition policies.

``registry.py``    -- resolves configs/final_models.json to real, verified paths.
``policy_loader.py`` -- one authoritative SB3 + VecNormalize loading routine.
``env_factory.py``   -- one authoritative environment construction routine.

scripts/evaluate_competition.py, scripts/run_inference.py and
scripts/record_competition_gifs.py all import from this package instead of
each re-implementing model loading and environment construction.
"""

from competition_agent.inference.env_factory import build_ma_env, build_sa_env
from competition_agent.inference.policy_loader import PolicyBundle, load_policy_bundle
from competition_agent.inference.registry import ModelNotFoundError, load_registry, resolve_entry

__all__ = [
    "build_ma_env",
    "build_sa_env",
    "PolicyBundle",
    "load_policy_bundle",
    "ModelNotFoundError",
    "load_registry",
    "resolve_entry",
]
