# Reproducing the results

## 1. Environment
Python 3.11, the packages in `requirements-lock.txt` (torch 2.11, BlueSky simulator 1.1.1). Evaluation runs on CPU.
Training used one NVIDIA RTX 5060 Ti on Windows 11; [ENVIRONMENT.json](ENVIRONMENT.json) records the setup.

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
python -m pytest -q          # 24 tests: environment, models (hashes), losses, the reported results
```

**Determinism.** BlueSky with CPU float32 inference is deterministic: the same network flies the same scenario the
same way every time. GPU training is not bit-reproducible, so a retrained network differs in detail.

## 2. Evaluation (exact)

| Result | Command | Output | Time |
|---|---|---|---|
| SA, official seed 42 | `python -m scripts.evaluate_competition --env sa` | `results/official_sa_seed42.csv` | about 30 min |
| MA, official seed 42 | `python -m scripts.evaluate_competition --env ma` | `results/official_ma_seed42.csv` | about 3 h |
| SA, same file on 12 workers | `python scripts/evaluate_official_sa_parallel.py --model models/sa_final.pt --out x.csv --workers 12` | identical rows | 4 min |
| MA, any seed, 14 workers | `python scripts/evaluate_ma.py --model models/ma_final.pt --episodes 1000 --seed 510511 --workers 14 --out runs/x` | `runs/x/episodes.csv` | 16 min |
| SA, any seed | `python scripts/evaluate_student.py --model models/sa_final.pt --seed 510511 --episodes 1000 --workers 12 --device cpu --out runs/x` | `runs/x/episodes.csv` | 7 min |
| Legacy RL entry (760) | `cd legacy_rl && python scripts/eval/official_parallel.py --kind sa --sector-nm 6.0 --out results/check.csv` | identical to `results/official_sa_seed42_760.csv` | about 20 min |
| Radar of seed 42 vs unseen seeds (not used in the report, which uses Table IV) | `python scripts/plot_final_results.py` | `docs/figures/final_results.pdf` | seconds |
| Report Fig. 3 | `python scripts/measure_behaviour.py --kind sa --episodes 200 --out results/behaviour/sa.csv` (also `legacy_sa`, and `ma` with 100 episodes), then `python scripts/plot_behaviour.py` | `docs/figures/behaviour.pdf` | 15 min |
| Report PDF | `cd docs/paper && pdflatex report && bibtex report && pdflatex report && pdflatex report` | `docs/paper/report.pdf` | seconds |
| GIFs | `python -m scripts.record_competition_gifs --env ma --seeds 1 2 3 4 6 --out docs/media/ma_reel.gif` | GIF | minutes |

The official runs were checked: the sequential command gives exactly the same per-flight file as the parallel one
for both submitted networks.

## 3. Training the two submitted networks

Training needs files that are not in the repository (planner caches 0.7–2.3 GB each, recorded flights up to about
50 GB in total). The commands below rebuild them. Paths under `runs/` are working folders.

### 3.1 Base networks (`models/reference/`)
The base networks were built over about 30 training runs; the scripts for each stage are:
1. Planner caches: `scripts/build_planner_cache.py` (SA), `scripts/build_ma_cache.py` (MA).
2. SA: `scripts/train_student.py` (DAgger, then SAC with a KL pull to the planner; then self-distillation), then
   `scripts/record_demos.py` + `scripts/finetune_demonstrations.py` (fine-tuning on recorded clean flights), with
   scenarios mined by `scripts/mine_hard_scenarios.py`.
3. MA: `scripts/train_student_ma.py` from the SA network, `scripts/widen_for_path.py` (route features), then rounds of
   `scripts/ma_episode_search.py` / `ma_route_search.py` → `patch_ma_demos.py` → `finetune_demonstrations.py`.

### 3.2 Single agent: `models/sa_final.pt` (add-on on the SA base)
1. **Search faster flights** with beam search on BlueSky's exact motion. Episodes are chosen from our own results only:
   those whose flight time is above our network's mean, slowest first, and those that are not clean:
   ```bash
   python scripts/sa_beam_exact.py --ref <current official csv> --beam 2000 --n 4 ... --out runs/sa/beam.json
   python scripts/sa_beam_area.py  ...     # flights that must enter an area: fewest area events and seconds
   ```
   A searched flight is kept only if it is no worse than the current one in goal, events and seconds.
2. **Record the chosen flights in BlueSky** (actions and the network's observations):
   ```bash
   python scripts/sa_flight_search.py --model <current network> --jobs runs/sa/pick.json --out runs/sa/rec.jsonl --save runs/sa/rec.npz --workers 14
   ```
   Then replace those episodes in the full 1000-episode flight file.
3. **Fit the add-on**, keeping the base network's behaviour on fresh scenarios:
   ```bash
   # first add-on (R): 60 000 steps, add-on of 512 units
   python scripts/distill_preserve.py --ref models/reference/student_sa_base.pt --init models/reference/student_sa_base.pt \
       --residual 512 --demos runs/sa/demos_round2.npz --out runs/sa/R.pt
   # then two continuations on the updated flight file (S, then S2 = models/sa_final.pt)
   python scripts/distill_preserve.py --ref models/reference/student_sa_base.pt --init runs/sa/R.pt --demos runs/sa/demos.npz \
       --out runs/sa/S.pt --steps 20000 --updates-per-step 16 --seed 600003
   python scripts/distill_preserve.py --ref models/reference/student_sa_base.pt --init runs/sa/S.pt --demos runs/sa/demos.npz \
       --out runs/sa/S2.pt --steps 8000 --lr 1e-4 --updates-per-step 16 --seed 600004
   ```
4. **Check in BlueSky**: `python scripts/evaluate_official_sa_parallel.py --model runs/sa/S2.pt --out runs/sa/official_S2.csv --workers 12`.

### 3.3 Multi agent: `models/ma_final.pt` (add-on on the MA base)
1. **Build the flight library**: per episode, the best BlueSky run of all ten aircraft among the base network and three
   CTDE SAC checkpoints (`scripts/select_ma_library.py`), then improved by offline search on the episodes slower than our own mean or not clean
   (`ma_fast_plan.py`, `ma_central_plan.py`, `ma_beam_plan.py`, `ma_staged_area.py`, recorded with `ma_flight_search.py`).
   An episode is replaced only if no aircraft gets worse and the episode improves (`scripts/merge_ma_library.py`).
   CTDE SAC (each aircraft's reward plus 0.25 × the other aircraft's mean; 1.5M decisions of KL-only imitation, then
   SAC + KL up to 4M; the library uses the checkpoints at 2.5M, 3.0M and 4.0M decisions):
   ```bash
   python scripts/train_student_ma.py --run-name ctde_v1 --ctde --team 0.25 --init <SA network widened for the route field> \
       --groups 205 --total-steps 4000000 --distill-steps 1500000 --kl-weight 2.0 --kl-tau 0.3 --lr 1e-4 \
       --batch-size 4096 --updates-per-step 4 --label-every 2 --warmup-steps 20000 --alpha0 0.05 \
       --assign runs/portfolio/ma/portfolio_time_first_assign.csv --extra-assign runs/mine/ma_hard_assign.csv \
       --extra-caches runs/cache/mine/planner_grids_ma_hard --plan-gate 1.0 --seed42-weight 1 \
       --teacher-override '{"goal_time": true, "w_goal": 4.0, "commit_bonus": 0.1}'
   ```
2. **Record the library in BlueSky** with the base network's observations:
   ```bash
   python scripts/record_ma_bluesky.py --source teacher --teacher-npz runs/ma/teacher_act.npz \
       --obs-model models/reference/student_ma_base.pt --workers 14 --out runs/ma/teacher_rec      # -> runs/ma/T0.npz
   ```
3. **Fit the add-on (F0)**, with a KL penalty towards the base on ten fresh scenario sets (seed 200003 is held out):
   ```bash
   python scripts/distill_preserve.py --ma 200001 200002 200004 200005 200006 200007 200008 200009 200010 200011 \
       --ma-cache "runs/cache/planner_grids_ma{}_cw2.pt" --ref models/reference/student_ma_base.pt \
       --init models/reference/student_ma_base.pt --residual 1024 --demos runs/ma/T0.npz \
       --steps 200000 --lr 3e-4 --updates-per-step 16 --out runs/ma/F0.pt
   ```
4. **Low-rate polish (FC1 = models/ma_final.pt)** on the same flights, with the two episodes F0 still flew differently
   repeated 20 times (`runs/ma/TC.npz`):
   ```bash
   python scripts/distill_preserve.py --ma 200001 200002 200004 200005 200006 200007 200008 200009 200010 200011 \
       --ma-cache "runs/cache/planner_grids_ma{}_cw2.pt" --ref models/reference/student_ma_base.pt \
       --init runs/ma/F0.pt --demos runs/ma/TC.npz --steps 20000 --lr 2e-5 --updates-per-step 16 --out runs/ma/FC1.pt
   ```
5. **Check in BlueSky**: `python scripts/record_ma_bluesky.py --source model --obs-model runs/ma/FC1.pt --workers 14 --out runs/ma/rec_FC1`
   and `python scripts/judge_ma_recording.py runs/ma/rec_FC1 runs/ma/teacher_rec` (flight-by-flight comparison with the library), then the
   official sequential run.
