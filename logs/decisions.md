# Decisions made for the final experiments

Written by the assistant while building `scripts/run_final.sh`. Each item is a choice the spec left open.

## Locked design
- **Wind model:** gust force ~ N(0, sigma^2 I), resampled every `gust_hold=30` control steps (1 s). Levels: 0, 0.04, 0.05, 0.065 N.
- **Observation noise:** 0 and 0.2 (PID with no wind: 100% at 0.1, 96% at 0.2, 34% at 0.3).
- **Stage 2 observation:** 15 base dims + 6 dims, one (x, y) pair per cylinder, nearest first:
  unit direction x closeness, closeness = clip(1 - surface_distance / 1.5 m, 0, 1). Raw metre offsets blocked learning.
- **Stage 2 "pure PPO" entry:** Track A best checkpoint (`runs/ppo_stage2_wind0.0_seed0_trackA`), one seed, trained without wind.
- **Stage 2 learned method:** residual on APF, executed action = clip(APF + 0.5 * policy, -1, 1); PPO, [64,64],
  `log_std_init=-1.5`, zero-initialised output layer, proximity penalty 0.1, no curriculum, 4 envs, 1M steps.

## Queue (`scripts/run_final.sh`)
- **Core budget:** residual runs use 4 envs each, two at a time. Evaluations run 8 at a time. Stage 1 block:
  PPO one run at a time with 8 envs, then 6 SAC runs in parallel on one core each.
- **Run names:** residual models are `runs/ppo_stage2_wind<w>_seed<s>_res`. The existing no-wind seed-0 Track B run was
  renamed to that pattern and is reused (same settings); the exploratory wind-0.05 seed-0 run was moved to
  `runs/archive/` and seed 0 is retrained, as requested.
- **Held-out evaluation seeds:** final tables use episode seeds 20000+ (`--seed0 20000`). Checkpoint selection during
  training used seeds 10000-10049. `scripts/run_stage1.sh` was switched to the held-out seeds as well; the CSVs carry an
  `eval_seed0` column so results from an older copy of the script can be told apart.
- **Stage 2 evaluation:** 200 episodes per cell; PID, APF, pure PPO, 6 residual models x 4 wind levels x 2 noise levels
  = 72 cells -> `results/stage2_eval_final.csv` with per-cause failure counts.
- **Returns in evaluation** are computed with the base reward (no proximity penalty) for every method, so they are comparable.
- **Commits:** the queue runs `git add -A`, commits and pushes after each block; a failed push is logged and does not stop it.

## Known limitations to state in the report
- Pure PPO on Stage 2 has a single seed and was trained without wind.
- The residual models trained without wind are evaluated under wind they never saw.
- Stage 1 models are selected on 20 evaluation episodes per checkpoint, which is noisy.
