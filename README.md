<a id="readme-top"></a>

<div align="center">

<h1>Planner-Guided Reinforcement Learning for Conflict Resolution in BlueSky</h1>

<p>Single-agent and multi-agent policies for the BlueSky-Gym AI4REALNET air traffic control competition</p>

<p>
<a href="docs/paper/report.pdf"><strong>Report (4 pages)</strong></a> ·
<a href="notebooks/run_models.ipynb">Notebook</a> ·
<a href="models/MODEL_CARD.md">Model card</a> ·
<a href="docs/REPRODUCE.md">Reproduce</a>
</p>

<table>
<tr>
<td align="center"><img src="docs/media/sa_reel.gif" width="400" alt="The final single-agent network flying one aircraft among scripted traffic on five scenarios"></td>
<td align="center"><img src="docs/media/ma_reel.gif" width="400" alt="The final multi-agent network flying ten aircraft on five scenarios"></td>
</tr>
<tr>
<td align="center"><sub><b>Single agent</b> (<code>models/sa_final.pt</code>): one aircraft among 10 scripted intruders; 5 of 5 flights clean.</sub></td>
<td align="center"><sub><b>Multi agent</b> (<code>models/ma_final.pt</code>): ten aircraft, one shared network; 48 of 50 flights clean.</sub></td>
</tr>
</table>
<sub>Flown in BlueSky by the submitted networks: SA seeds 1–5, MA seeds 1–4 and 6 (seed 5 has one intrusion between two aircraft, so it was left out; the reels show clean episodes). Top: seed and episode; bottom left: running violation count.</sub>

</div>

<details>
<summary><b>Table of contents</b></summary>

1. [About the project](#about-the-project)
2. [Results](#results)
3. [Getting started](#getting-started)
4. [Usage](#usage)
5. [How it works](#how-it-works)
6. [Comparison with pure reinforcement learning](#comparison-with-pure-reinforcement-learning)
7. [Generalisation to unseen seeds](#generalisation-to-unseen-seeds)
8. [Run time and hardware](#run-time-and-hardware)
9. [Repository structure](#repository-structure)
10. [Limitations](#limitations)
11. [License](#license)
12. [Citation](#citation)
13. [Acknowledgements](#acknowledgements)

</details>

## About the project

This repository contains two neural-network policies for the BlueSky-Gym competition: one for the single-agent (SA)
track and one for the multi-agent (MA) track. Every 10 s each network chooses one of 63 commands (21 heading offsets
from the goal bearing × 3 speeds) for its aircraft.

At evaluation the network chooses every command. No online trajectory optimiser or stored-flight lookup is used. Each
decision computes a clearance forecast (11 target headings projected with turn dynamics); for MA a Dijkstra route field
around the restricted areas is also built once per aircraft. Both come from the current scenario only.

The networks were trained in stages:
1. imitation of an offline lattice planner;
2. reinforcement learning (discrete soft actor-critic with a KL anchor to the planner);
3. supervised refinement on recorded BlueSky flights;
4. a residual network on the frozen policy that learns selected, faster recorded flights found by offline search.

The [report](docs/paper/report.pdf) describes the method and results in four pages.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Results

Official protocol: the first 1000 episodes of seed 42, run in BlueSky. A flight is **clean** if it reaches its goal
without a loss of separation (5 NM), a restricted-area entry or a sector exit.

| Metric (per flight) | Single agent | Multi agent |
|---|---:|---:|
| **Clean flights** | **892 of 1000 (89.2%)** | **9955 of 10 000 (99.55%)** |
| Goal reached | 100% | 100% |
| Intrusion events / time | 0.116 / 4.35 s | 0 / 0 s |
| Restricted-area events / time | 0.003 / 0.26 s | 0.0056 / 0.43 s |
| Sector exits | 0 | 0 |
| Mean flight time | 909.0 s | 886.9 s |
| Mean reward per episode (our training reward, not scored) | 24.85 | 276.54 (27.65 per aircraft) |

- **Per-flight files:** [results/official_sa_seed42.csv](results/official_sa_seed42.csv) and
  [results/official_ma_seed42.csv](results/official_ma_seed42.csv), in the official format with a scenario
  fingerprint on every row. The official sequential command reproduces both files exactly. `total_reward` is our
  Table II training reward (in MA per aircraft, the other nine as traffic); it is not a competition metric.
- **Non-clean flights:** of the 108 non-clean SA episodes, 96 are geometrically constrained (mostly an intruder within
  5 NM at spawn). Of the 45 non-clean MA flights, 44 spawn in, or must capture their goal in, a restricted area; one
  was not resolved by search. All of them remain in the metrics.
- **Seed 42 was used for training and selection** (the organisers allow this). On five held-out seeds the networks
  fly 83.9% (SA) and 96.17% (MA) of flights clean; see [Generalisation](#generalisation-to-unseen-seeds).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting started

### Prerequisites
- Python 3.11
- A CPU is enough for evaluation; training used an NVIDIA GPU (CUDA 12.8).

### Installation
```bash
git clone https://github.com/Somnathab3/Bluesky-RL.git
cd Bluesky-RL
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128   # locked CUDA build
# CPU only: pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu, then install the lock without its torch line
python -m pytest -q                  # 24 tests, about 15 s
```

### Docker (no local Python setup)
The image runs the submitted networks on CPU with the locked package versions. Pull the published image
(`docker pull ghcr.io/somnathab3/bluesky-rl:latest`, then use that name instead of `bluesky-rl`) or build it:
```bash
docker build -t bluesky-rl .                                  # about 3.4 GB, a few minutes
docker run --rm bluesky-rl                                    # list the commands
docker run --rm bluesky-rl test                               # test suite
docker run --rm bluesky-rl check                              # fly 5 SA and 2 MA official episodes, compare with the submitted files
docker run --rm -v "$PWD/out:/out" bluesky-rl sa              # official SA evaluation (1000 episodes) -> out/official_sa_seed42.csv
docker run --rm -v "$PWD/out:/out" bluesky-rl ma              # official MA evaluation (1000 episodes) -> out/official_ma_seed42.csv
docker run --rm -v "$PWD/out:/out" bluesky-rl gifs            # the two reels above -> out/
```
Add `--episodes N` to `sa` or `ma` for a shorter run. The image was checked on Linux (Docker 29): the tests pass and
`check` flies the official episodes identically to the submitted files.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

**Official evaluation** (writes the per-flight CSV in the official format):
```bash
python -m scripts.evaluate_competition --env sa      # about 30 min on one CPU core
python -m scripts.evaluate_competition --env ma      # about 2–3 h on one CPU core
python scripts/evaluate_official_sa_parallel.py --workers 16 --out results/check_sa.csv \
    --check results/official_sa_seed42.csv           # parallel: 201 s, checked byte for byte
```

**Any seed.** `--seed N` runs the same protocol on another scenario stream (default 42, the official one), and
`scripts/evaluate_seeds.py` flies it on several seeds in parallel workers, with the same flights as the sequential
runner:
```bash
python -m scripts.evaluate_competition --env ma --seed 510511 --episodes 1000
python scripts/evaluate_seeds.py --env ma --seeds 510511 662607 --episodes 1000 --workers 16 --out results/seeds
```
[notebooks/evaluate_seeds.ipynb](notebooks/evaluate_seeds.ipynb) does this for the seeds, episode count and networks
set in its first cell, checks the model hashes and the protocol, and computes every table from its own runs (official
metrics per seed and pooled, failure types, optional GIFs). Setup: [RUN_EVALUATION.md](RUN_EVALUATION.md).

CSVs written on another machine can differ from the submitted files in line endings and in the last digit of
`total_reward` (our training reward, not a competition metric); the official metrics are identical.

**Notebook.** [notebooks/run_models.ipynb](notebooks/run_models.ipynb) loads both networks, flies official episodes,
compares them with the submitted files, records the GIFs and flies a scenario you define in code (sector, restricted
areas, start and goal per aircraft, in NM). It is saved with its outputs.

**Scenario Studio.** Draw a scenario with the mouse and watch a network fly it:
```bash
python scripts/scenario_studio.py                              # multi-agent network; open http://localhost:8000
python scripts/scenario_studio.py --model models/sa_final.pt   # single-agent network
```
Drag restricted areas and aircraft onto the map, drag any corner, area, start or goal to change the scenario, choose
the network and press **Fly it**. One aircraft flies the single-agent environment among ten scripted intruders,
as in the competition; two or more fly the multi-agent one. Every run is saved as JSON in `runs/studio/`.
The replay shows each aircraft with its 2.5 NM ring, red from the moment it has a violation, and the page warns when
the scenario is outside the range the networks were trained on.

**Online, without installing anything:** [huggingface.co/spaces/somnathab3/atc-scenario-studio](https://huggingface.co/spaces/somnathab3/atc-scenario-studio)
(CPU; a ten-aircraft run takes about 15 s). Usage and test commands: [space/README.md](space/README.md).

**In a Codespace:** on GitHub, **Code → Codespaces → Create codespace on main**. The
codespace installs the packages (about 5 minutes the first time), starts the studio and opens it. To share it, make
port 8000 public (Ports tab → right-click → Port visibility → Public, or
`gh codespace ports visibility 8000:public -c <codespace-name>`); the link works while the codespace runs.

**Load a network in your own code:**
```python
from atc_agent.student import StudentPolicy
policy = StudentPolicy("models/ma_final.pt", device="cpu")
action = policy.act(observation)     # observation from the environment wrapper, see scripts/evaluate_official.py
```

| File | Content | Size |
|---|---|---|
| [models/sa_final.pt](models/sa_final.pt) | submitted SA network (base network and residual in one file) | 8.3 MB |
| [models/ma_final.pt](models/ma_final.pt) | submitted MA network (base network and residual in one file) | 12.2 MB |
| [models/reference/](models/reference) | the two base networks without the residual | 5.4 MB each |
| [models/MODEL_CARD.md](models/MODEL_CARD.md) | architecture, inputs, training data, file hashes | |

**Build the report** (TeX Live or MiKTeX; outputs `docs/paper/report.pdf`):
```bash
cd docs/paper && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## How it works

![Development sequence of the single-agent and multi-agent networks](docs/figures/pipeline.png)

1. **Pure reinforcement learning first.** A TQC agent with continuous heading and speed actions, trained on a
   fixed-step curriculum that introduced restricted areas and then traffic, reached its goal in 99.2% of SA episodes,
   but only 580 of 1000 were clean (760 after additional curriculum stages and run-time safety margins). This branch
   is kept in [legacy_rl/](legacy_rl); none of its networks is reused.
2. **A search planner as teacher.** For each of the 63 first commands, a lattice planner searches 1281 heading
   schedules per speed against a traffic forecast and keeps the lowest cost. It is used only during training.
3. **Imitation, then RL.** A new network, from random weights, imitates the planner (DAgger-style), then trains with
   discrete SAC while a KL term keeps it close to the planner's preferences (880 clean), followed by self-distillation
   (883).
4. **Refinement on recorded flights.** BlueSky is deterministic, so a clean flight can be recorded and imitated
   exactly (892). This alone cost other seeds (773 clean on seed 7); SAC and refinement on 1648 mined hard scenarios
   of other seeds restored them (833).
5. **Multi agent** starts from the 880 SA network: imitation of a multi-aircraft planner, a route field (shortest path
   around the restricted areas), and refinement on searched flights (99.55%).
6. **Faster flights.** The base network is frozen and a residual network learns faster flights found by offline
   search and, for MA, by multi-agent SAC checkpoints. A KL penalty on other seeds discourages changes elsewhere,
   but does not guarantee them (see [Generalisation](#generalisation-to-unseen-seeds)).

**Effect of the residual on flight time (SA, seed 42).** Panel a shows one episode with one of the largest savings;
panel b shows all 1000 episodes: the median saving is 48 s, the clean episodes are unchanged.

![Episode 747 and the distribution of flight time saved over all 1000 seed-42 episodes](docs/figures/search_explained.png)

How the offline search finds a faster flight:
1. BlueSky is deterministic: the same scenario and the same commands give the same flight, to 0.000 NM.
2. Beam search tries all 63 commands every 10 s in an exact re-implementation of BlueSky's motion, drops branches
   too close to traffic, areas or the sector edge, and keeps the best 2000–4000 partial flights.
3. A searched flight is flown in BlueSky and kept only if goal, events and seconds in violation are all no worse.
4. The residual network learns the recorded commands (99.98% of 91 356 decisions). At evaluation no search runs.

Regenerate the figure and its animation ([docs/media/search_explained.gif](docs/media/search_explained.gif)) with
`python scripts/explain_search.py --episode 747`. Animations of the planner and of the network learning from it:
[planner](docs/media/planner_explained.gif), [network](docs/media/student_explained.gif).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Comparison with pure reinforcement learning

Reinforcement learning alone on the same official seed-42 episodes (BlueSky):

| Policy | Training | SA clean (of 1000) | MA clean |
|---|---|---:|---:|
| CrossQ | RL from scratch, curriculum | 68 | – |
| PPO | same | 346 | – |
| TD3 | same | 471 | – |
| SAC | same | 493 | – |
| TQC | same | 580 | 75.14% (same network on 10 aircraft) |
| TQC, first entry | 2 more curriculum stages, run-time safety margins | 760 | 88.96% (same network on 10 aircraft) |
| MAPPO, multi-agent TQC | multi-agent fine-tuning of TQC | – | lost separation: closest approach 0.19 / 0.28 NM (development runs) |
| CTDE SAC | multi-agent RL from our SA network | – | 98.02% |
| **This work** | imitation, RL, refinement, residual | **892** | **99.55%** |

Per-algorithm numbers: [legacy_rl/results/rl_algorithms_seed42.csv](legacy_rl/results/rl_algorithms_seed42.csv); MA files for the
TQC networks: [75.14%](legacy_rl/results/official_ma_seed42_7514.csv), [88.96%](legacy_rl/results/official_ma_seed42_8896.csv).
CrossQ, PPO, TD3 and SAC were flown on 10 aircraft only in a development check (100 scenarios of seed 1042, not seed 42),
where 45% (CrossQ) to 98% (PPO, SAC, TD3) of the aircraft reached their goal; their official MA clean rate was not
measured.
The 760 entry runs from this repository ([legacy_rl/README.md](legacy_rl/README.md)) and reproduces its original
flights exactly.

**How the flying differs** (seed 42: 200 SA episodes per policy and 100 MA scenarios with 1000 flights;
[scripts/measure_behaviour.py](scripts/measure_behaviour.py), data in [results/behaviour/](results/behaviour)):

![Zig-zagging, low progress near areas and predicted conflicts ending in a loss of separation](docs/figures/behaviour.png)

| | Curriculum RL (760) | Final SA | Final MA |
|---|---:|---:|---:|
| Predicted conflicts ending in a loss of separation (diagnostic) | 15.3% | 0.4% | 0% |
| Time zig-zagging (≥ 3 alternating turns of ≥ 10°) | 20.5% | 19.7% | 12.9% |
| Flights with low progress near an area (≥ 60 s in total) | 15.0% | 12.0% | 8.0% |

Final SA minus curriculum RL, paired bootstrap over the same 200 episodes: conflicts lost −14.9 points
[−25.6, −3.5]. The changes in zig-zagging (−0.8 [−3.8, +2.0]) and low progress near areas (−3.0 [−8.0, +2.0])
include zero. Definitions: a predicted conflict is a straight-line closest approach under 5 NM within 120 s; states are
sampled every 10 s, so this is a diagnostic, not the official metric (every loss of separation it finds matches an
official intrusion). Low progress counts seconds within 5 NM of an area while gaining under 1 NM on the goal over the
previous 60 s; they need not be continuous.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Generalisation to unseen seeds

The final networks on five seeds that were not used for training or selection (1000 episodes each, BlueSky):

| Metric | SA seed 42 | SA unseen | MA seed 42 | MA unseen |
|---|---:|---:|---:|---:|
| Clean flights | 89.20% | 83.92% | 99.55% | 96.17% |
| Episodes with every aircraft clean | 89.2% | 83.9% | 96.8% | 79.0% |
| Goal reached | 100% | 98.64% | 100% | 99.77% |
| Mean flight time | 909.0 s | 1089.5 s | 886.9 s | 962.8 s |
| Intrusion time per flight | 4.35 s | 6.24 s | 0 s | 0.76 s |
| Time in restricted area per flight | 0.26 s | 1.20 s | 0.43 s | 2.02 s |
| Time outside sector per flight | 0 s | 0.11 s | 0 s | 0.46 s |
| Mean reward per episode (not scored) | 24.85 | 24.31 | 276.54 | 271.71 |

Per seed:

| Seed | SA clean (of 1000) | MA clean | SA reward / episode | MA reward / episode |
|---|---:|---:|---:|---:|
| 510511 | 829 | 96.63% | 23.96 | 275.95 |
| 662607 | 842 | 95.53% | 24.19 | 265.49 |
| 299792 | 845 | 96.34% | 24.40 | 274.63 |
| 602214 | 848 | 96.36% | 24.60 | 272.65 |
| 137035 | 832 | 95.97% | 24.38 | 269.79 |
| **Mean** | **839.2** | **96.17%** | **24.31** | **271.70** |

- **Change from the frozen base network** (paired bootstrap over scenarios, 95% intervals; report Section IV):
  SA +0.16 points [−0.16, +0.52] and −1.3 s [−4.3, +1.8], both small with intervals spanning zero; MA −0.70 points
  [−0.90, −0.49] and −1.6 s [−2.7, −0.4].
  The base networks fly 837.6 (SA) and 96.86% (MA) on these seeds.
- **Where the MA gap to seed 42 comes from:** mostly avoidable intrusions and restricted-area entries; geometrically
  constrained flights explain only a small part.

Per-seed files of the final networks: [results/unseen_seeds/](results/unseen_seeds).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Run time and hardware

All runs used an AMD Ryzen 7 8700F CPU (8 cores, 16 threads), 32 GB RAM and an NVIDIA GeForce RTX 5060 Ti GPU
(16 GB), with PyTorch 2.11 and CUDA 12.8.

| | SA | MA |
|---|---:|---:|
| Network, per decision (one CPU thread) | 2.4 ms | 1.7 ms per aircraft |
| 1000 official episodes, BlueSky, 16 CPU workers | 201 s | 878 s |
| 1000 episodes, GPU replica of BlueSky (approximate) | 59 s | – |
| Training speed, GPU replica | 700–2200 decisions/s | about 300 decisions/s |

Most inference time is BlueSky's physics and our clearance forecast, not the network
([scripts/profile_inference.py](scripts/profile_inference.py)). The network runs faster on the CPU than on the GPU,
because a single observation is too small to benefit from the GPU.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Repository structure

```
models/          submitted networks, base networks, model card
notebooks/       run_models.ipynb: load, fly, check and animate the networks, fly your own scenario
results/         the final networks' results: official seed 42 and the five unseen seeds
atc_agent/       observation and action wrapper, GPU replica of BlueSky, planner, networks and losses
scripts/         evaluation, figures and the training pipeline (index in scripts/README.md)
legacy_rl/       the first, RL-only entry: code, checkpoints and results
bluesky_gym/  bluesky_zoo/  core/   the competition environment, unchanged
docs/            report, REPRODUCE.md, ENVIRONMENT.json (versions, model hashes), figures, animations
tests/           environment, models, losses and every reported number
Dockerfile, docker/   container build, its commands and the reproducibility check
.devcontainer/   GitHub Codespaces: installs everything and starts the Scenario Studio
space/           Hugging Face Space build of the Scenario Studio (Docker)
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Limitations

- **Seed 42 is a development benchmark.** The faster MA flights were searched against its traffic; on unseen seeds
  the time gain is small and the clean rate is 0.7 points lower than the base network's.
- **Engineered inputs.** The clearance forecast and the route field are hand-designed features.
- **Role of the reward.** The faster flights came from search and imitation; the training reward barely rewards
  speed. The separate contributions of reward and planner were not measured. The reward's potential term uses
  γ = 0.995 while SAC discounts at 0.99, so policy invariance of the shaping is not claimed.
- **RL after refinement.** CTDE SAC continued from the refined MA network reduced its seed-42 performance (−188 clean
  flights); altered closed-loop behaviour is a possible explanation, not an established cause.
- **Training is heavy to reproduce.** It needs planner caches and recorded flights (about 50 GB, not included);
  [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the commands that regenerate them. Evaluation is exactly reproducible.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

Distributed under the MIT License; see [LICENSE](LICENSE). The competition environment (`bluesky_gym/`,
`bluesky_zoo/`, `core/`) is TU Delft's, under its MIT License; the BlueSky simulator is installed from PyPI.

## Citation

```bibtex
@misc{panigrahi2026bluesky,
  author       = {Somnath Panigrahi},
  title        = {From Curriculum Reinforcement Learning to Planner-Guided Policies for Conflict Resolution in {BlueSky}},
  year         = {2026},
  howpublished = {\url{https://github.com/Somnathab3/Bluesky-RL}}
}
```

## Acknowledgements

- [BlueSky](https://github.com/TUDelft-CNS-ATM/bluesky), the open air traffic simulator of TU Delft
- [BlueSky-Gym](https://github.com/TUDelft-CNS-ATM/bluesky-gym) and the AI4REALNET competition organisers
- README layout based on [Best-README-Template](https://github.com/othneildrew/Best-README-Template)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
