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

## Follow-up queue (`scripts/run_followup.sh`)
- Waits for `logs/final_all.done` (written by `run_final.sh`), then runs; log in `logs/followup.log`; one commit + push at the end.
- **Stage 1 PPO, 2M steps:** wind 0.05, seeds 0-2, run dirs `runs/ppo_stage1_wind0.05_seed<s>_2M`, 8 envs, one run at a
  time, all other settings as the 500k runs. Best checkpoints are evaluated on the same held-out grid (100 episodes,
  seeds 20000+) and merged into `results/stage1_eval_yonghee.csv`; the `policy` column carries the run name (`..._2M`).
  Figures and tables label Stage 1 models with their training length ("500k steps", "2M steps", SAC "1M steps").
- **Paired analysis:** the final evaluation saved only totals, so `scripts/paired_stage2.py` re-runs APF and the six
  residual models at noise 0 (200 episodes, seeds 20000+), saves per-episode outcomes to `results/stage2_episodes.csv`,
  checks the success counts against `results/stage2_eval_final.csv`, and writes `results/stage2_paired.csv` / `.tex`.
  Test: exact two-sided binomial McNemar on the discordant episodes, one test per (model, wind); no pooling across
  seeds (the three seeds share episodes, so pooled counts would not be independent) and no multiple-comparison correction.
- **Stage 1 video:** uses the wind-0.05 PPO model (500k or 2M) with the best held-out success at wind 0.05, noise 0.

## Third queue, "v2" (`scripts/run_improve.sh`)
Question: do learned policies fail under held gusts because the gust is unobservable from one observation, and
because training starts in strong wind?
- **Backup first:** `backup_v1/` holds copies of `results/`, `figures/`, `videos/final/` and `results/tables.tex` as they
  were after the follow-up queue; git tag `v1-results`. `backup_v1/` is made read-only. New outputs go to new names only:
  `results/stage{1,2}_eval_v2.csv`, `results/v2_parts/`, `results/*_paired*_v2.*`, `results/tables_v2.{tex,txt}`,
  `figures/v2/`, `videos/final_v2/`. v1 scripts (`make_figures.py`, `paired_stage2.py`, `run_*.sh`) are unchanged.
- **New options (off by default; default behaviour verified identical: APF Stage 2 at 0.05 N still gives 51/200):**
  - `--frame-stack K`: `baselines.FrameStack`, outermost wrapper; observation = last K raw observations, oldest first,
    first observation repeated at reset. The residual wrappers sit inside it and keep using the single current observation.
  - `--wind-curriculum` (`--wind-max 0.065`, `--wind-ramp-frac 0.4`): the training envs' gust std ramps linearly from 0 to
    0.065 N over the first 40% of the steps (updated at every rollout), then each episode samples it from U(0, 0.065).
    The periodic evaluation used for checkpoint selection stays at the fixed `--wind` (0.05 N), same as the v1 wind runs.
  - `--residual-pid`: `baselines.ResidualPID`, action = clip(PID + 0.5 * policy, -1, 1), zero-initialised output layer.
  - `train.py` now writes `config.json` in the run directory; `evaluate.py`, `make_video.py` and `paired_v2.py` read the
    wrappers from it (older runs: a `_res` suffix means residual-on-APF).
- **Runs (wind tag 0.05 in the name = selection wind), seeds 0-2:**
  (ii) `ppo_stage1_wind0.05_seed<s>_wcfs` 2M steps, 8 envs, one at a time, otherwise as the v1 2M runs;
  (iii) `ppo_stage2_wind0.05_seed<s>_apfres_wcfs` 1M steps, 4 envs, settings of the v1 residual runs (prox 0.1,
  log_std_init -1.5, 50 eval episodes every 50k); (iv) `ppo_stage1_wind0.05_seed<s>_pidres_wcfs` 1M steps, 4 envs,
  log_std_init -1.5, 50 eval episodes every 50k; (i) `ppo_stage1_wind0.05_seed<s>_wc` 2M steps, as (ii) without the stack.
  (iii) and (iv) share a pool of two parallel runs. No run starts after 08:30; skipped runs are logged with "CUTOFF".
- **Comparisons the report uses:** (i) and (ii) vs v1 "PPO trained at 0.05 N, 2M"; (iii) vs v1 residual trained at 0.05 N;
  (iv) vs PID. Note (ii) vs (i) isolates the frame stack; (i) vs v1 2M isolates the wind curriculum.
- **Paired tests:** Stage 2: all v1 residual models and the new (iii) models vs APF (200 episodes); Stage 1: (iv) vs PID
  (100 episodes). Exact McNemar per model and wind level, no multiple-comparison correction.

## Last queue (v3, Stage 1 only) and Overleaf figures — Dec 4, 11:30

- **Order:** the queue (`scripts/run_last.sh`) was launched before the Part A housekeeping, because it needs about
  2 h 25 min and must end by 14:30; Part A was done while it trained (light CPU, trajectory figure only when 4 cores were free).
- **Runs:** (v) `ppo_stage1_wind0.05_seed<s>_pidres_wc`: exactly run (iv) without `--frame-stack` (1M steps, 4 envs, two at
  a time, log_std_init -1.5, 50 eval episodes every 50k). (vi) `ppo_stage1_wind0.05_seed<s>_wc4M`: exactly run (i) with
  4M steps (8 envs, one at a time).
- **Time limits:** no run starts after 13:30. A run still training at 14:10 is stopped (`timeout`) so evaluation, paired
  analysis, figure and push fit before 14:30; its best checkpoint so far is still evaluated and reported as stopped early.
- **Outputs:** `results/stage1_eval_v3.csv` = `stage1_eval_v2.csv` + new rows; `results/stage1_paired_pid_v3.*`;
  `results/tables_v3.tex/.txt`; `figures/v3/success_vs_wind_stage1_v3` (both noise levels). Labels in `scripts/v2_common.py`.
- **Overleaf figures** (`scripts/make_overleaf_figures.py` -> `overleaf_figures/`): redrawn at 3.5 in width with 8 pt text
  instead of shrinking the wide versions; two-panel figures are stacked (learning curves 2x1, failure causes 2x2).
  `success_vs_wind_stage1_v2.pdf` shows noise 0 only, v2 data (no v3 rows, to match its name), short legend labels,
  and leaves out Random, PPO 0.05 N 500k and SAC 0.05 N (all in the tables). `figures/` is not modified.
- **Machine comparison** (`scripts/part_a_analysis.py`): "agree within seed-to-seed spread" = |difference of the 3-seed
  means| <= the larger of the two machines' seed stds; also reported against 2 standard errors of the difference.

## Queue last2 (Stage 2) and final figure — Dec 4, 14:40

- (vii) `ppo_stage2_wind0.05_seed<s>_apfres_wc`: exactly run (iii) without `--frame-stack`. No run starts after 15:15; a run
  still training at 15:40 is stopped and its best checkpoint evaluated. Outputs: `results/stage2_eval_v3.csv`,
  `results/stage2_paired_v3.*` (new models only), `results/tables_stage2_v3.tex/.txt`.
- `overleaf_figures/success_vs_wind_stage1_final.pdf/.png`: six lines as requested, v3 data; the zip was rebuilt to include it.
- The Stage 1 3D clip was re-rendered under the same file name with the (v) model of seed 1 (best held-out success at
  0.05 N: 84%); the earlier version (frame-stack model) is in git history (commit ce517e5).

## Hand-in housekeeping — Dec 4, 15:30

- **Removed as scratch:** `scripts/sac_fps.py`, `scripts/speed_trace.py` (one-off timing checks), `results/eval.csv` (ad hoc
  early evaluations at wind levels not used in the report; a copy is in `backup_v1/`), the three early smoke-test runs under
  `runs/archive/*smoke*`, `logs/sac_smoke.log`. `scripts/render_3d.py` is kept because `make_final_videos.sh` calls it.
- **README install fix:** gym-pybullet-drones has no `v2.1.0` tag; the README now pins the commit actually installed
  (dc23c5e, package version 2.1.0).
- **`csce642_code.zip`** (not tracked in git): source, scripts, README, `logs/decisions.md`, `results/*.csv|tex|txt`, `figures/`,
  `overleaf_figures/`, and from `runs/` only `eval.csv` and `config.json` (learning curves, settings). No checkpoints, videos,
  `backup_v1/`, monitor logs or per-cell `*_parts/` files.
