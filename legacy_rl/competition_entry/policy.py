"""Loading the frozen final TQC policy.

Delegates to competition_agent/inference/, which owns the single authoritative
"construct spaces -> VecNormalize.load -> training=False, norm_reward=False ->
algorithm.load" routine. Failures are loud: a missing checkpoint, a missing
VecNormalize, or an algorithm/observation mismatch raises instead of silently
degrading to a zero-action policy.
"""

from __future__ import annotations

import numpy as np

from competition_agent.inference.hazard_margin import NM2M, inflate
from competition_agent.inference.policy_loader import PolicyBundle, load_policy_bundle
from competition_agent.inference.registry import ModelNotFoundError, resolve_entry


class ObservationSpaceMismatch(ValueError):
    """The loaded checkpoint does not accept the env's observation space."""


class MarginBundle:
    """A PolicyBundle that inflates hazards in the observation before acting.

    Weights, environment, scenario stream and scoring are all untouched; only
    what the actor is told about clearance changes. Delegation rather than
    subclassing, because assert_policy_matches_env inspects the wrapped model
    and must see it unchanged.
    """

    def __init__(self, bundle: PolicyBundle, margins: dict):
        self._bundle = bundle
        self._margins = margins

    def __getattr__(self, name):
        return getattr(self._bundle, name)

    def act(self, observation, deterministic: bool = True):
        return self._bundle.act(inflate(observation, **self._margins),
                                deterministic)

    def act_batch(self, batched_observation, deterministic: bool = True):
        n = len(next(iter(batched_observation.values())))
        rows = [inflate({k: v[i] for k, v in batched_observation.items()},
                        **self._margins) for i in range(n)]
        stacked = {k: np.stack([r[k] for r in rows]) for k in batched_observation}
        return self._bundle.act_batch(stacked, deterministic)


def _margins_from(entry: dict) -> dict | None:
    """Read `inference_margins` from a registry entry, in nautical miles.

    Absent, or all-zero, means the actor is used unmodified. A malformed block
    raises rather than being skipped: silently shipping the un-inflated policy
    when the registry says otherwise would be a scoring error nobody would see.
    """
    block = entry.get("inference_margins")
    if block is None:
        return None
    try:
        # distance margins, declared in NM and applied in metres
        m = {f"{k}_m": float(block.get(f"{k}_nm", 0.0)) * NM2M
             for k in ("obs", "traffic", "sector")}
        # the angular margin is a radius in NM, not a distance offset, and the
        # temporal one is seconds; both are passed through in their own units
        m["cone_nm"] = float(block.get("cone_nm", 0.0))
        m["tpz_s"] = float(block.get("tpz_s", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"inference_margins in the registry is malformed: {block!r}") from exc
    if any(v < 0 for v in m.values()):
        raise ValueError(f"inference_margins must be non-negative: {block!r}")
    return m if any(m.values()) else None


def load_final_policy(kind: str = "sa", device: str = "auto",
                      apply_margins: bool = True) -> PolicyBundle:
    """Load the frozen final policy for track 'sa' or 'ma'.

    Both tracks resolve to the *same* TQC checkpoint: the multi-agent entry is
    that single-agent actor deployed decentralized with parameter sharing.

    If the registry entry carries `inference_margins`, the actor is wrapped so
    that hazards are presented larger than they are. That is an inference-time
    transform, not a different checkpoint.

    `apply_margins=False` returns the bare actor. Analysis tooling that applies
    its own margins MUST pass it -- otherwise the registry's margin and the
    script's margin both apply and the run is silently inflated twice.
    """
    entry = resolve_entry(kind)
    bundle = load_policy_bundle(entry, device=device)
    if not apply_margins:
        return bundle
    margins = _margins_from(entry)
    return bundle if margins is None else MarginBundle(bundle, margins)


def assert_policy_matches_env(bundle: PolicyBundle, observation_space) -> None:
    """Fail loudly on any observation-space mismatch between policy and env."""
    policy_space = bundle.model.observation_space
    policy_keys = set(policy_space.spaces)
    env_keys = set(observation_space.spaces)
    if policy_keys != env_keys:
        raise ObservationSpaceMismatch(
            "policy/env observation keys differ.\n"
            f"  only in policy: {sorted(policy_keys - env_keys)}\n"
            f"  only in env   : {sorted(env_keys - policy_keys)}"
        )
    for key in sorted(policy_keys):
        p_shape = tuple(policy_space.spaces[key].shape)
        e_shape = tuple(observation_space.spaces[key].shape)
        if p_shape != e_shape:
            raise ObservationSpaceMismatch(
                f"observation shape mismatch for {key!r}: policy {p_shape} vs env {e_shape}"
            )


def flat_observation_dim(observation_space) -> int:
    """Flattened size of a Dict observation space (the '241' in the docs)."""
    return int(sum(int(np.prod(space.shape)) for space in observation_space.spaces.values()))
