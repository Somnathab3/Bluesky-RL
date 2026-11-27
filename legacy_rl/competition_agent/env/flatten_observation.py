"""Deterministic lossless Dict-to-Box observation adapter."""

from typing import Any

import numpy as np
from gymnasium import ObservationWrapper, spaces


class FixedDictFlattenObservation(ObservationWrapper):
    """Flatten a Dict in its observation-space key order without changing values."""

    def __init__(self, env):
        super().__init__(env)
        if not isinstance(env.observation_space, spaces.Dict):
            raise TypeError("FixedDictFlattenObservation requires a Dict observation space")
        self.flatten_keys = tuple(env.observation_space.spaces.keys())
        self.dict_observation_space = env.observation_space
        self.observation_space = spaces.flatten_space(self.dict_observation_space)

    def observation(self, observation: dict[str, Any]) -> np.ndarray:
        return np.asarray(
            spaces.flatten(self.dict_observation_space, observation), dtype=np.float32)


def flatten_dict_observation(observation_space: spaces.Dict, observation: dict[str, Any]) -> np.ndarray:
    """Use the same fixed ordering as the training wrapper during raw evaluation."""
    return np.asarray(spaces.flatten(observation_space, observation), dtype=np.float32)
