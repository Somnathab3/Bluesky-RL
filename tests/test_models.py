"""The two shipped networks are the ones the documentation and the result files describe."""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"models/sa_final.pt": 356, "models/ma_final.pt": 401}      # observation sizes (SA, MA with 45 route features)


@pytest.mark.parametrize("rel", MODELS)
def test_hash_matches_documentation(rel):
    recorded = json.loads((ROOT / "docs" / "ENVIRONMENT.json").read_text())["models"][rel]
    assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == recorded


@pytest.mark.parametrize("rel,n_inputs", MODELS.items())
def test_loads_and_acts_on_63_candidates(rel, n_inputs):
    from atc_agent.observation import ObservationBuilder
    from atc_agent.student import StudentPolicy
    import torch
    pol = StudentPolicy(str(ROOT / rel), device="cpu")
    space = ObservationBuilder(pol.obs_cfg).space()
    assert sum(int(np.prod(v.shape)) for v in space.spaces.values()) == n_inputs
    obs = {k: torch.zeros((1,) + v.shape) for k, v in space.spaces.items()}
    with torch.no_grad():
        logits = pol.model.logits(obs)
    assert logits.shape == (1, 63)
