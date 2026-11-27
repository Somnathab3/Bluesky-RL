# Legacy: the first, RL-only entry

Our first entry (August to October 2026) used reinforcement learning alone. It is kept here to show what pure RL
reached on this task, and it runs from this repository. The newer networks in [../models](../models) do **not**
descend from it.

## What is here

| Path | What it is |
|---|---|
| `artifacts/final/models/single_agent/tqc_c4_100k.zip` (+ `_vecnorm.pkl`) | **The 760 entry.** TQC (Stable-Baselines3 contrib), curriculum stages C0 → C2 → C3 → C4, checkpoint at 100k steps of C4 |
| `artifacts/final/models/single_agent/tqc_v1_c2.zip` (+ `_vecnorm.pkl`) | TQC after stage C2: 580/1000 clean without margins |
| `artifacts/final/models/*/metadata.json`, `configs/final_models.json` | how each checkpoint was selected, hashes, settings |
| `competition_agent/` | the RL code: environment wrappers, safety-margin reward, curriculum, run-time margins, and the multi-agent trainers (MAPPO, multi-agent TQC in `multiagent/`) |
| `competition_entry/` | evaluation and the policy loader of the old entry |
| `scripts/eval/official_parallel.py` | runs the official SA episodes on several workers |
| `scripts/eval/eval_official_ma_inflated.py` | the official MA run of the same network on 10 aircraft |
| `results/official_sa_seed42_760.csv` | the 760 entry's 1000 flights (sector margin 6 NM) |
| `results/official_sa_seed42_745_no_sector_margin.csv` | the same network without the sector margin: 745 |
| `results/official_ma_seed42_8896.csv` | MA: the same network on all 10 aircraft, 88.96% clean |
| `results/official_ma_seed42_7514.csv` | MA: the TQC 580 network (`tqc_v1_c2`) on all 10 aircraft, no run-time margins, 75.14% clean |
| `results/rl_algorithms_seed42.csv` | CrossQ 68, PPO 346, TD3 471, SAC 493, TQC with an extra hard stage 562, TQC 580 (clean of 1000) |

## How it worked
- **RL from scratch** with a safety-margin reward: +100 at the goal, −50 per loss of separation, −35 per area entry,
  −30 per sector exit, plus progress and an anticipatory safety term. Curriculum: no traffic → areas → 4 intruders →
  10 intruders → harder scenarios.
- **Run-time margins.** The network sees the hazards bigger than they are (areas +2 NM, traffic +1 NM, a 2 NM cone
  ahead, sector 6 NM). This raised the clean count from 655 (C4 network alone) to 760.
- **Multi agent.** The same network flies each of the 10 aircraft. RL fine-tuning for ten aircraft (MAPPO,
  multi-agent TQC) made separation worse, so it was not used.

## Run it
From the repository root:
```bash
cd legacy_rl
python scripts/eval/official_parallel.py --kind sa --sector-nm 6.0 --workers 6 --out results/check_sa.csv
```
This reproduces `results/official_sa_seed42_760.csv` flight for flight (checked on the first 20 episodes: all
identical). Add `--episodes 20` for a quick check.

## Results on seed 42 (BlueSky, 1000 episodes)

| | SA | MA |
|---|---:|---:|
| Clean | 760 (76.0%) | 88.96% |
| Goal reached | 98.7% | 98.39% |
| Intrusion events per flight | 0.169 | 0.0016 |
| Restricted-area events per flight | 0.082 | 0.052 |
| Sector exits per flight | 0.099 | 0.087 |
| Mean flight time | 1221.7 s | 1139.2 s |
