import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from atc_agent.config import ObsConfig
from atc_agent.ctde import CentralCritic, JointBuffer
from atc_agent.observation import ObservationBuilder


def test_central_critic_sees_others_only():
    torch.manual_seed(0); sp = ObservationBuilder(ObsConfig()).space(); B, A = 2, 10
    c = CentralCritic(sp, 63).eval(); o = {k: torch.rand(B * A, *s.shape) for k, s in sp.spaces.items()}
    st = torch.rand(B, A, 4) * 50; a = torch.randint(0, 63, (B, A)); al = torch.ones(B, A, dtype=torch.bool); al[:, 9] = False
    q = c(o, st, a, al); assert q.shape == (B, A, 63) and torch.isfinite(q).all()
    a2 = a.clone(); a2[:, 0] = (a2[:, 0] + 7) % 63; q2 = c(o, st, a2, al)
    assert torch.equal(q[:, 0], q2[:, 0]) and not torch.allclose(q[:, 1], q2[:, 1])   # own action ignored, others' seen
    a3 = a.clone(); a3[:, 9] = (a3[:, 9] + 7) % 63; s3 = st.clone(); s3[:, 9] += 5
    assert torch.equal(q[:, :9], c(o, s3, a3, al)[:, :9])                             # a parked aircraft is invisible
    alone = torch.zeros(B, A, dtype=torch.bool); alone[:, 0] = True
    assert torch.isfinite(c(o, st, a, alone)).all()


def test_joint_buffer_keeps_groups_together():
    sp = ObservationBuilder(ObsConfig()).space(); b = JointBuffer(sp, 10, 63, 4, "cpu"); N = 30
    o = {k: torch.zeros(N, *s.shape) for k, s in sp.spaces.items()}; al = torch.ones(N, dtype=torch.bool); al[10:20] = False
    b.add(o, o, state=torch.zeros(N, 4), next_state=torch.zeros(N, 4), act=torch.arange(N), rew=torch.zeros(N), done=torch.zeros(N),
          table=torch.zeros(N, 63), alive=al, label=al)
    assert b.n == 2 and b.f["act"][0].tolist() == list(range(10)) and b.f["act"][1].tolist() == list(range(20, 30))
