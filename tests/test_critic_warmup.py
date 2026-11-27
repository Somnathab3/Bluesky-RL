import sys, types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from atc_agent.config import ObsConfig
from atc_agent.observation import ObservationBuilder
from atc_agent.student import DiscreteSACTrainer


def test_critic_warmup_keeps_the_policy():
    torch.manual_seed(0); sp = ObservationBuilder(ObsConfig()).space(); B = 8
    pl = types.SimpleNamespace(offsets=torch.linspace(-150, 150, 21), speeds=(-1.0, 0.0, 1.0))
    t = DiscreteSACTrainer(None, pl, sp, "cpu", buffer_size=64)
    o = {k: torch.rand(B, *s.shape) for k, s in sp.spaces.items()}
    t.buf.add(o, o, torch.randint(0, 63, (B,)), torch.rand(B), torch.zeros(B), torch.rand(B, 63))
    act, q = [[p.clone() for p in m.parameters()] for m in (t.model.actor, t.model.q1)]; tg = [p.clone() for p in t.q_targ.parameters()]
    moved = lambda old, m: any(not torch.equal(x, y) for x, y in zip(old, m.parameters()))
    t.update(8, 1.0, actor=False)
    assert not moved(act, t.model.actor) and moved(q, t.model.q1) and moved(tg, t.q_targ)
    t.update(8, 1.0)
    assert moved(act, t.model.actor)
