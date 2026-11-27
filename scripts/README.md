# Scripts

Run from the repository root, as modules (`python -m scripts.<name> --help`) or as files. Scripts marked GPU use
FastSim, our PyTorch replica of BlueSky, for training; every reported number comes from BlueSky itself.

## Evaluate the submitted networks (BlueSky)

| Script | What it does |
|---|---|
| `evaluate_competition.py` | Official protocol: the first 1000 episodes of seed 42, sequential; defaults to the submitted networks |
| `evaluate_official.py` | the competition's evaluation harness with our network plugged in (used by the line above) |
| `evaluate_official_sa_parallel.py` | the same SA file on several workers (identical rows, faster) |
| `evaluate_ma.py` | MA on any seed, several workers (used for the unseen seeds) |
| `evaluate_student.py` | SA on any seed, several workers (used for the unseen seeds) |
| `build_official_ma_csv.py` | official-layout MA file from a parallel run |

## Figures and animations

| Script | Output |
|---|---|
| `plot_final_results.py` | seed 42 against the five unseen seeds (report Fig. 3) |
| `measure_behaviour.py`, `plot_behaviour.py` | zig-zagging, getting stuck by areas, conflicts ending in a loss of separation (report Fig. 4); the first re-flies the episodes in BlueSky |
| `plot_teacher_example.py` | one planner decision (report Fig. 2) |
| `explain_search.py` | one episode and the distribution of flight time saved by the residual network |
| `record_competition_gifs.py` | the GIFs of the networks flying |
| `scenario_studio.py` | browser editor: draw a scenario, fly a network through it (page: `scenario_studio.html`) |
| `profile_inference.py` | where inference time goes (BlueSky physics, forecast, route field, network) |

## Training (as documented in [docs/REPRODUCE.md](../docs/REPRODUCE.md))

| Script | Stage |
|---|---|
| `build_planner_cache.py`, `build_ma_cache.py`, `merge_planner_caches.py` | map grids for the GPU lattice planner |
| `train_student.py` (GPU) | SA: imitation of the planner (DAgger), SAC with a KL anchor, self-distillation |
| `train_student_ma.py` (GPU) | MA: the same for ten aircraft; CTDE SAC with `--ctde` |
| `eval_ma_teacher.py`, `mine_hard_scenarios.py`, `mine_hard_scenarios_ma.py` | planner evaluation and mining of hard scenarios on other seeds |
| `widen_for_path.py` | add the 45 route features to a network without changing its behaviour |
| `record_demos.py`, `record_ma_bluesky.py` | record BlueSky flights (commands and observations) as training data |
| `finetune_demonstrations.py` | refine a network on recorded flights with the margin loss |
| `ma_episode_search.py`, `ma_route_search.py`, `ma_route_record.py` | search and record flights for the hardest MA scenarios |
| `merge_ma_demos.py`, `patch_ma_demos.py`, `select_ma_library.py`, `merge_ma_library.py` | assemble the best recorded flight per scenario; an episode is replaced only if no aircraft gets worse |
| `sa_beam_exact.py`, `sa_beam_area.py` | SA beam search over the 63 commands on BlueSky's exact motion |
| `ma_fast_plan.py`, `ma_central_plan.py`, `ma_beam_plan.py`, `ma_batch_search.py`, `ma_joint_plan.py`, `ma_staged_area.py`, `planner_bench_ma.py` | MA joint search for faster or cleaner flights |
| `sa_flight_search.py`, `ma_flight_search.py` | fly the searched flights in BlueSky and record them |
| `distill_preserve.py` | the residual network on the frozen base (built both submitted networks) |
| `judge_ma_recording.py` | compare a network's BlueSky flights with the recorded library, flight by flight |

`data/ma_flagged_flights.json` lists the 44 geometrically constrained MA flights of seed 42 (input to the MA search).
