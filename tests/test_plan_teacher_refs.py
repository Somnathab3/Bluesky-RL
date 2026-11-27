import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import atc_agent.plan_teacher as pt


def test_second_reference_labels_only_its_scenarios(monkeypatch):
    class Net:
        def __init__(self, k): self.k = k
        def logits(self, obs): return torch.eye(6)[self.k].repeat(40, 1) * 9.0
    monkeypatch.setattr(pt, "scenario_id", lambda s: s)
    t = pt.PlanTeacher.__new__(pt.PlanTeacher)
    t.sim = type("S", (), dict(N=40, A=10, scen_group=["a", "b", None, "a"], observe=lambda self: None))()
    t.dev, t.tau, t.K, t.S, t.ref, t.ref2, t.ref2_ids = torch.device("cpu"), 1.0, 2, 3, Net(1), Net(4), {"a"}
    t._plan_actions = lambda: ([], [])
    best = t.cost_table().reshape(40, -1).argmin(1).reshape(4, 10)
    assert (best[[0, 3]] == 4).all() and (best[[1, 2]] == 1).all()
