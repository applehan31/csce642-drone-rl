# CSCE 642 project: quadrotor goal reaching under gusts — RL vs. classical baselines

A Crazyflie flies from a random start to a random goal inside a 3 x 3 x 1 m volume while random gusts
push it. We compare model-free RL (PPO, SAC from Stable-Baselines3) with classical baselines
(straight-line PID, artificial potential field) on top of
[gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (package version 2.1.0).

- **Stage 1** – no obstacles.
- **Stage 2** – 3 vertical cylinders (radius 0.3 m) between start and goal.

## Install

```bash
conda create -n drones python=3.10 -y
conda activate drones
git clone https://github.com/utiasDSL/gym-pybullet-drones.git ~/gym-pybullet-drones
cd ~/gym-pybullet-drones && git checkout dc23c5e57ff9b0419b48d10e7e6c17b8c290c96b && pip install -e .
pip install stable-baselines3 pandas scipy matplotlib
```

The repository has no `v2.1.0` tag; the commit above (`main`, 2026-04-14, `version = "2.1.0"`) is the one all results
were produced with. Tested with Python 3.10, stable-baselines3 2.8.0, torch 2.11, gymnasium 1.2.3, numpy 2.2, pandas 2.3,
scipy 1.15, matplotlib 3.10, pybullet 3.2.7. The video scripts also need `ffmpeg` on the PATH.

Then clone this repository and run everything from its root folder with the `drones` env active.

## Environment (`envs/goal_env.py`)

`GoalAviary` subclasses `VelocityAviary` (240 Hz physics, 30 Hz control, 15 s episodes).

| | |
|---|---|
| Action (4) | velocity direction (3) + speed fraction, mapped to 0–1 m/s, tracked by the built-in PID |
| Observation (15, or 21 in Stage 2) | position, goal − position, velocity, roll/pitch/yaw, angular velocity, (+ 2 per cylinder: direction x closeness, nearest first) |
| Wind | force ~ N(0, `wind_sigma`² I) newtons, resampled every `gust_hold` control steps |
| Reward | 10 x progress toward goal − 0.01 per step, +10 success, −10 collision |
| Success | within 0.1 m of the goal at under 0.2 m/s |
| Failure | cylinder hit, tilt over 1 rad, ground, or more than 0.5 m outside the volume |

## Methods

| Name in the tables | What it is | Training |
|---|---|---|
| PID | straight line to the goal with the built-in velocity PID | none |
| APF (Stage 2) | artificial potential field around the cylinders | none |
| Random | uniform random actions | none |
| PPO / SAC | MLP 64-64 policy on the raw observation (Stable-Baselines3) | fixed wind 0 or 0.05 N; PPO 500k or 2M steps, SAC 1M |
| (i) PPO, wind curriculum | wind sigma ramps 0 -> 0.065 N over the first 40% of training, then uniform in [0, 0.065] per episode | 2M steps |
| (ii) PPO, curriculum + frame stack | as (i), the policy sees the last 4 observations | 2M steps |
| (vi) PPO, wind curriculum, long | as (i) | 4M steps |
| Residual PPO+APF (Stage 2) | action = clip(APF + 0.5 x policy, -1, 1), last layer initialised to zero | fixed wind 0 or 0.05 N, 1M steps |
| (iii) Residual PPO+APF, curriculum + frame stack | as above with the wind curriculum and 4 stacked observations | 1M steps |
| (vii) Residual PPO+APF, curriculum | as (iii) without the frame stack | 1M steps |
| (iv) Residual PPO+PID, curriculum + frame stack | action = clip(PID + 0.5 x policy, -1, 1), Stage 1 | 1M steps |
| (v) Residual PPO+PID, curriculum | as (iv) without the frame stack | 1M steps |

All learned methods use seeds 0-2 and gusts held for 30 control steps (1 s). The best checkpoint of each run is chosen on
evaluation seeds 10000+; every number below is from held-out seeds 20000+.

## Main results

Success rate (%), observation noise 0; +- is the standard deviation over 3 seeds. The noise 0.2 tables are in
`results/tables_v3.tex` (Stage 1) and `results/tables_stage2_v3.tex` (Stage 2).

**Stage 1** (100 held-out episodes)

| Method | wind 0 | 0.04 N | 0.05 N | 0.065 N |
|---|---|---|---|---|
| PID | 100 | 92 | 67 | 34 |
| Random | 0 | 0 | 0 | 0 |
| PPO, trained at 0 N, 500k | 99.3 +- 0.9 | 33.3 +- 2.6 | 16.0 +- 6.4 | 4.3 +- 2.5 |
| PPO, trained at 0.05 N, 500k | 42.7 +- 22.4 | 24.0 +- 17.0 | 15.0 +- 6.4 | 6.7 +- 5.2 |
| PPO, trained at 0.05 N, 2M | 78.7 +- 7.6 | 50.3 +- 16.4 | 38.7 +- 13.5 | 14.0 +- 5.7 |
| SAC, trained at 0 N, 1M | 99.7 +- 0.5 | 58.3 +- 5.4 | 30.0 +- 2.9 | 11.3 +- 2.9 |
| SAC, trained at 0.05 N, 1M | 33.7 +- 8.6 | 23.3 +- 2.6 | 12.7 +- 3.3 | 3.3 +- 0.5 |
| (i) PPO, wind curriculum, 2M | 97.3 +- 1.9 | 80.3 +- 6.2 | 57.0 +- 7.9 | 19.7 +- 2.1 |
| (ii) PPO, curriculum + frame stack, 2M | 85.7 +- 1.7 | 32.3 +- 5.6 | 17.0 +- 3.7 | 3.7 +- 2.6 |
| (vi) PPO, wind curriculum, 4M (seed 2 stopped at 3.6M) | 96.7 +- 2.5 | 64.3 +- 6.8 | 38.0 +- 10.4 | 16.7 +- 5.4 |
| (iv) Residual PPO+PID, curriculum + frame stack | 100.0 +- 0.0 | 94.7 +- 0.5 | 70.3 +- 1.7 | 39.7 +- 0.9 |
| **(v) Residual PPO+PID, curriculum** | 100.0 +- 0.0 | 95.3 +- 1.7 | **83.3 +- 0.5** | **45.0 +- 0.8** |

Residual-on-PID without the frame stack (v) is the only learned method that beats PID: on the same 100 episodes it is
better in all 3 seeds at 0.05 N (exact McNemar p = 0.004, 0.001, 0.0004) and at 0.065 N (p = 0.04, 0.02, 0.03).
With observation noise 0.2 it is worse than PID (16.7% vs 35% at 0.05 N). Pure PPO and SAC stay below PID under wind.

**Stage 2** (200 held-out episodes)

| Method | wind 0 | 0.04 N | 0.05 N | 0.065 N |
|---|---|---|---|---|
| PID | 25.5 | 20.0 | 13.0 | 8.0 |
| APF | 78.0 | 47.0 | 25.5 | 9.5 |
| PPO (pure, 1 seed, trained at 0 N) | 23.5 | 6.5 | 2.5 | 0.5 |
| Residual PPO+APF, trained at 0 N | 75.8 +- 2.7 | 47.3 +- 3.6 | 31.3 +- 1.3 | 11.2 +- 0.6 |
| Residual PPO+APF, trained at 0.05 N | 74.2 +- 0.9 | 51.0 +- 1.8 | 32.2 +- 3.4 | 13.0 +- 3.6 |
| (iii) Residual PPO+APF, curriculum + frame stack | 76.5 +- 1.2 | 49.2 +- 0.8 | 31.2 +- 1.4 | 9.8 +- 1.2 |
| (vii) Residual PPO+APF, curriculum | 77.0 +- 2.3 | 46.3 +- 0.6 | 29.5 +- 1.6 | 11.8 +- 1.0 |

The residual policies are a few points above APF at 0.05 N, but in the paired test only 4 of the 12 models are
significantly better at 0.05 N, and none is better without wind (`results/stage2_paired_v2.csv`, and
`results/stage2_paired_v3.csv` for (vii)). Unlike in Stage 1, removing the frame stack (vii) did not help.

Result files: `results/stage1_eval_v3.csv`, `results/stage2_eval_v3.csv` (one row per policy, wind and noise level),
`results/stage1_paired_pid_v3.csv`, `results/stage2_paired_v2.csv`, `results/stage2_paired_v3.csv`, LaTeX tables `results/tables*.tex`.
`backup_v1/` and the git tag `v1-results` hold the results before the wind-curriculum experiments.

## Reproduce

All commands run from the repository root with the `drones` env active. `<s>` is the seed (0, 1, 2).
A run is written to `runs/<algo>_stage<k>_wind<w>_seed<s>_<tag>/` (`best_model.zip`, `final_model.zip`, the matching
`*_vecnormalize.pkl`, `eval.csv`, `config.json`). Numbers were produced on an 8-core machine; on another machine the same
seed gives a different model and slightly different baseline numbers under observation noise
(`results/stage1_machine_comparison.csv`).

Training:

```bash
# PPO / SAC, fixed wind (use --wind 0.0 or --wind 0.05)
python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold 30 --seed <s> --steps 500000 --n-envs 8 --tag gh30
python train.py --algo sac --stage 1 --wind 0.05 --gust-hold 30 --seed <s> --steps 1000000 --n-envs 1 --tag gh30
python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold 30 --seed <s> --steps 2000000 --n-envs 8 --tag 2M
# (i), (vi) PPO with wind curriculum; (ii) adds the frame stack
python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold 30 --seed <s> --steps 2000000 --n-envs 8 --wind-curriculum --tag wc
python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold 30 --seed <s> --steps 4000000 --n-envs 8 --wind-curriculum --tag wc4M
python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold 30 --seed <s> --steps 2000000 --n-envs 8 --wind-curriculum --frame-stack 4 --tag wcfs
# (v) residual on PID with wind curriculum; (iv) adds the frame stack
python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold 30 --seed <s> --steps 1000000 --n-envs 4 --wind-curriculum \
    --residual-pid --log-std-init -1.5 --eval-episodes 50 --eval-freq 50000 --tag pidres_wc
python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold 30 --seed <s> --steps 1000000 --n-envs 4 --wind-curriculum \
    --frame-stack 4 --residual-pid --log-std-init -1.5 --eval-episodes 50 --eval-freq 50000 --tag pidres_wcfs
# Stage 2 residual on APF (use --wind 0.0 or --wind 0.05); (iii) adds curriculum and frame stack
python train.py --algo ppo --stage 2 --wind 0.05 --gust-hold 30 --seed <s> --steps 1000000 --n-envs 4 \
    --residual --prox 0.1 --log-std-init -1.5 --eval-episodes 50 --eval-freq 50000 --tag res
python train.py --algo ppo --stage 2 --wind 0.05 --gust-hold 30 --seed <s> --steps 1000000 --n-envs 4 --wind-curriculum \
    --frame-stack 4 --residual --prox 0.1 --log-std-init -1.5 --eval-episodes 50 --eval-freq 50000 --tag apfres_wcfs
# (vii): the same without --frame-stack 4, --tag apfres_wc
```

With `--wind-curriculum`, `--wind 0.05` is only the wind used for checkpoint selection. The pure-PPO Stage 2 row comes
from the checkpoint `runs/ppo_stage2_wind0.0_seed0_trackA`; its exact training command was not recorded.

Held-out evaluation (one table cell; winds 0.0, 0.04, 0.05, 0.065 and noise 0.0, 0.2):

```bash
python evaluate.py --policy pid --stage 1 --wind 0.05 --noise 0.0 --gust-hold 30 --episodes 100 --seed0 20000 --out results/my_eval.csv
python evaluate.py --policy apf --stage 2 --wind 0.05 --noise 0.0 --gust-hold 30 --episodes 200 --seed0 20000 --out results/my_eval.csv
python evaluate.py --policy runs/ppo_stage1_wind0.05_seed0_pidres_wc --stage 1 --wind 0.05 --noise 0.0 --gust-hold 30 \
    --episodes 100 --seed0 20000 --out results/my_eval.csv
python evaluate.py --policy runs/ppo_stage2_wind0.05_seed0_res --residual --stage 2 --wind 0.05 --noise 0.0 --gust-hold 30 \
    --episodes 200 --seed0 20000 --out results/my_eval.csv
```

`--policy` is `pid`, `apf`, `random` or a run directory. Runs with a `config.json` apply their wrappers (residual, frame
stack) automatically; the older `_res` runs need `--residual`.

Paired McNemar tests, figures and tables:

```bash
python scripts/paired_v2.py --stage 1 --baseline pid --episodes 100 --prefix results/stage1_paired_pid_v3 \
    --models runs/ppo_stage1_wind0.05_seed[0-9]_pidres_wc runs/ppo_stage1_wind0.05_seed[0-9]_wc4M
python scripts/paired_v2.py --stage 2 --baseline apf --episodes 200 --prefix results/stage2_paired_v2 \
    --models runs/ppo_stage2_wind*_seed[0-9]_res runs/ppo_stage2_wind0.05_seed[0-9]_apfres_wcfs
python scripts/make_figures.py          # figures/*.pdf, results/tables.tex (first set of methods)
python scripts/make_figures_v2.py       # figures/v2/, results/tables_v2.tex
python scripts/make_figures_v3.py       # figures/v3/, results/tables_v3.tex (Stage 1, all methods)
python scripts/make_tables_stage2_v3.py # results/tables_stage2_v3.tex (Stage 2, all methods)
python scripts/make_overleaf_figures.py # overleaf_figures/: single-column PDFs for the report
```

The whole pipeline, as it was run (each script is resumable and logs to `logs/`):

```bash
MACHINE_TAG=yonghee bash scripts/run_stage1.sh   # Stage 1 PPO / SAC + baselines
bash scripts/run_final.sh                        # Stage 2 residual-on-APF, evaluation, figures, videos
bash scripts/run_followup.sh                     # PPO 2M runs, Stage 2 paired analysis
bash scripts/run_improve.sh                      # (i)-(iv)
bash scripts/run_last.sh                         # (v), (vi)
bash scripts/run_last2.sh                        # (vii)
```

The last three contain fixed clock-time cutoffs from the original runs; set `CUTOFF` (and `TRAIN_END` for
`run_last.sh` and `run_last2.sh`) to epoch seconds in the future, e.g. `CUTOFF=$(date -d "+12 hours" +%s) bash scripts/run_improve.sh`.

## Which script produced what

| Output | Script |
|---|---|
| `results/stage1_eval_yonghee.csv`, `results/stage1_train_curves_yonghee.csv` | `scripts/run_stage1.sh` (calls `train.py`, `evaluate.py`) |
| `results/stage2_eval_final.csv` | `scripts/run_final.sh` |
| `results/stage1_eval_v2.csv`, `results/stage2_eval_v2.csv` | `scripts/run_improve.sh` (earlier rows + (i)-(iv)) |
| `results/stage1_eval_v3.csv` | `scripts/run_last.sh` (adds (v), (vi)) |
| `results/stage2_eval_v3.csv` | `scripts/run_last2.sh` (adds (vii)) |
| `results/tables.tex` (first set of methods) | `scripts/make_figures.py` |
| `results/tables_v2.tex`, `.txt` | `scripts/make_figures_v2.py` |
| `results/tables_v3.tex`, `.txt` (Stage 1, final) | `scripts/make_figures_v3.py` |
| `results/tables_stage2_v3.tex`, `.txt` (Stage 2, final) | `scripts/make_tables_stage2_v3.py` |
| `results/stage2_paired.csv`, `.tex` | `scripts/paired_stage2.py` |
| `results/stage1_paired_pid_v2/v3.*`, `results/stage2_paired_v2/v3.*` | `scripts/paired_v2.py` |
| `results/stage1_failure_causes_w0.05.csv`, `results/stage1_machine_comparison.csv` | `scripts/part_a_analysis.py` |
| `figures/learning_curves_stage1/2`, `success_vs_wind_stage1/2`, `failure_causes_stage2`, `obs_encoding_ablation`, `trajectory_apf_vs_residual` | `scripts/make_figures.py` |
| `figures/v2/*` | `scripts/make_figures_v2.py` |
| `figures/v3/success_vs_wind_stage1_v3` | `scripts/make_figures_v3.py` |
| `overleaf_figures/*.pdf` (single-column versions used in the report, incl. `success_vs_wind_stage1_final`) | `scripts/make_overleaf_figures.py` |
| `videos/final/*`, `videos/final_v2/*` (top-down) | `scripts/make_video.py` via `scripts/make_final_videos.sh`, `scripts/make_videos_v2.sh` |
| `videos/final_v3/*` (3D) | `scripts/render_3d_v3.py` |

The learning-curve, ablation and trajectory figures read `runs/*/eval.csv` and trained checkpoints, so they need the
run folders (checkpoints are not in git).

## Videos

```bash
python scripts/make_video.py --run runs/ppo_stage2_wind0.05_seed0_res --residual --stage 2 --wind 0.05 --gust-hold 30 \
    --scan 40 --episodes 4 --out videos/final/stage2_apf_vs_residual_wind0.05.mp4          # top-down
python scripts/render_3d_v3.py --stage 2 --run runs/ppo_stage2_wind0.05_seed0_res \
    --out videos/final_v3/stage2_apf_vs_residual_3d_wind0.05.mp4                            # 3D, side by side
python scripts/render_3d_v3.py --stage 1 --run runs/ppo_stage1_wind0.05_seed2_pidres_wcfs --label "Residual PPO + PID" \
    --out videos/final_v3/stage1_pid_vs_residual_pid_3d_wind0.05.mp4
```

The 3D clips show the first held-out episode where the baseline crashes and the learned policy succeeds.

## Other scripts

- `scripts/part_a_analysis.py` – comparison of two machines' Stage 1 results, Stage 1 failure causes.
- `scripts/check_env.py`, `scripts/check_stage2.py` – environment sanity checks.
- `scripts/tune_apf.py`, `scripts/diag_policy.py` – APF gain check, per-episode behaviour of a trained policy.
- `logs/decisions.md` – design decisions made along the way.
