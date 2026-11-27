# Model card

| File | Track | SHA-256 | Seed 42 (official, BlueSky) | Five unseen seeds (mean) |
|---|---|---|---|---|
| `sa_final.pt` | single agent, **submitted** | `872135a7d09bb493cf5e4ced4e09f04399a23b7196c61c9c1b1160ee02c42b70` | 892/1000 clean, goal 100%, 909.0 s | 839.2/1000 |
| `ma_final.pt` | multi agent, **submitted** | `d1de5c2a01d9c61f07902067e5c2e4b5492304db5e1d16b2a18beea1689d2c5f` | 9955/10 000 clean, goal 100%, 886.9 s | 96.17% |
| `reference/student_sa_base.pt` | SA base network (before the add-on) | `8cd69386c3e3223b1e7250e85a7d44ed1818ff36246a503a5dfd8549fd068678` | 892/1000 clean, 997.2 s | 837.6/1000 |
| `reference/student_ma_base.pt` | MA base network (before the add-on) | `0ae85a7202eba6733b57d709bc48ffc4e5db8885f3b7d5e43173c927afdf5558` | 9955/10 000 clean, 945.9 s | 96.86% |

`tests/test_models.py` checks these hashes against `docs/ENVIRONMENT.json`.

## What the networks do
- **Input.** What the aircraft can observe now: its own state and goal, up to 10 other aircraft with their predicted
  positions, the restricted areas, the sector boundary, and a "clearance fan" (free distance along 11 headings).
  SA: 356 numbers. MA: 401 numbers (the same plus 45 route features from a shortest-path map around the areas).
  Nothing identifies the scenario or the seed.
- **Output.** A score for each of 63 commands: 21 headings relative to the goal direction (−150° to +150° in 15°
  steps) times 3 speeds. The command with the highest score is flown for the next 10 s.
- **Architecture.** Attention over the other aircraft and the areas, then a 256-unit network. The submitted files
  also contain an add-on network (512 units for SA, 1024 for MA) whose output is added to the frozen base. Each file
  is self-contained: load it alone.
- **Runtime.** CPU, float32, about 2 ms per decision. No planner, search or stored flight is used; the clearance forecast and (MA) route field are computed from the current scenario.

## Loading
```python
from atc_agent.student import StudentPolicy
pol = StudentPolicy("models/ma_final.pt", device="cpu")
action = pol.act(observation)          # observation from the environment wrapper, see scripts/evaluate_official.py
```

## Training data
- Seed-42 scenarios (the official evaluation stream; using it for training is allowed by the organisers) and
  scenarios from other generator seeds: mined training scenarios, and for the add-ons fresh scenarios on which a KL penalty
  discourages changes from the base network (it does not guarantee unchanged behaviour; SA generator seeds 600003/600004; MA seeds 200001–200011 except 200003,
  which was held out for checks).
- Labels came from a lattice planner, from earlier networks' own flights, and from offline search on BlueSky. See the
  [report](../docs/paper/report.pdf) and [docs/REPRODUCE.md](../docs/REPRODUCE.md).

## Intended use and limits
- Built for the BlueSky-Gym competition environment and scoring. Not a certified or operational ATC tool.
- **Seed-42 results are above what the networks reach on new scenarios**, because the best seed-42 flights were
  found by search and taught to the networks. Use the unseen-seed numbers to judge general performance.
- The five unseen seeds (510511, 662607, 299792, 602214, 137035) were used only for reporting, never for training or
  selection.
