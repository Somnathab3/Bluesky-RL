"""Training on a FIXED, pre-materialised scenario pool.

Normally every training episode is generated fresh from the curriculum's
scenario generator, so the policy never sees the same geometry twice. This
wrapper instead cycles a finite list of scenarios, which makes a run measure
how well the policy can FIT those particular scenarios rather than how well it
generalises to the distribution they were drawn from.

WHY THIS EXISTS
---------------
Pointed at a development seed it measures how much fitting a fixed
1000-scenario set buys, which separates fit from generalisation.

Seed 42 is the official evaluation stream. Training on it is allowed, but a score
on it then measures fit to those 1000 scenarios, so results on unseen seeds
should be reported alongside. This legacy pipeline kept seed 42 for final
checks: the caller has to pass `allow_official_seed=True`, the pool seed is
written into provenance, and the constructor prints a notice.
"""
from __future__ import annotations

import numpy as np


class FixedPoolScenarioMixin:
    """Draw each episode from a fixed list instead of generating a new one.

    Mixed into an env class ahead of the curriculum env so that `reset` picks
    the next scenario from the pool. Each worker gets its own RNG stream, so
    eight parallel envs cover the pool independently rather than marching
    through it in lockstep.
    """

    def __init__(self, *args, scenario_pool=None, pool_seed=0, **kwargs):
        self._scenario_pool = list(scenario_pool or [])
        self._pool_rng = np.random.default_rng(pool_seed)
        super().__init__(*args, **kwargs)

    def reset(self, seed=None, options=None):
        if self._scenario_pool:
            idx = int(self._pool_rng.integers(len(self._scenario_pool)))
            self._fixed_scenario = self._scenario_pool[idx]
        return super().reset(seed=seed, options=options)


def materialize_pool(n_episodes: int, seed: int, allow_official_seed: bool = False):
    """The scenario list to train on, with the official seed gated explicitly."""
    from competition_entry.config import OFFICIAL_SEED, assert_seed_allowed
    from competition_entry.evaluate_parallel import materialize

    if int(seed) == OFFICIAL_SEED:
        if not allow_official_seed:
            assert_seed_allowed(seed, "train")      # raises, with the reason
        print("=" * 70)
        print("  NOTE: training on seed 42, the official evaluation stream.")
        print("  Scores on seed 42 then measure fit to its 1000 scenarios;")
        print("  report unseen seeds alongside them.")
        print("=" * 70, flush=True)
    else:
        assert_seed_allowed(seed, "train")

    scenarios, manifest = materialize(n_episodes=n_episodes, seed=seed)
    print(f"  fixed training pool: {len(scenarios)} scenarios, seed {seed}, "
          f"manifest {manifest['scenario_manifest_sha256'][:8]}", flush=True)
    return scenarios, manifest
