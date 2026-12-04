# CSCE 642 project: quadrotor goal reaching under gusts — RL vs. classical baselines

A Crazyflie flies from a random start to a random goal inside a 3 x 3 x 1 m volume while random gusts
push it. We compare model-free RL (PPO, SAC from Stable-Baselines3) with classical baselines
(straight-line PID, artificial potential field) on top of
[gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) v2.1.0.

- **Stage 1** – no obstacles.
- **Stage 2** – 3 vertical cylinders (radius 0.3 m) between start and goal.

## Install

```bash
conda create -n drones python=3.10 -y
conda activate drones
git clone https://github.com/utiasDSL/gym-pybullet-drones.git ~/gym-pybullet-drones
cd ~/gym-pybullet-drones && git checkout v2.1.0 && pip install -e .
pip install stable-baselines3 pandas
```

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

## Train

```bash
python train.py --algo ppo --stage 1 --wind 0.05 --gust-hold 30 --seed 0 --steps 500000 --n-envs 8
python train.py --algo sac --stage 1 --wind 0.05 --gust-hold 30 --seed 0 --steps 1000000
```

Each run writes `runs/<algo>_stage<k>_wind<w>_seed<s>[_<tag>]/` with `best_model.zip`, `last_model.zip`,
the matching `*_vecnormalize.pkl`, `eval.csv` (periodic fixed-seed evaluation) and `monitor/` (training episodes).
`python train.py -h` lists the other options (observation noise, Stage 2 curriculum, residual-on-APF, ...).

## Evaluate

```bash
python evaluate.py --policy pid --wind 0.05 --gust-hold 30 --episodes 100
python evaluate.py --policy apf --stage 2 --wind 0.05 --gust-hold 30
python evaluate.py --policy runs/ppo_stage1_wind0.05_seed0 --wind 0.05 --gust-hold 30 --noise 0.2
```

`--policy` is `pid`, `apf`, `random`, or a run directory. Results (success / collision / timeout rates, time to
goal, failure causes) are appended to `results/eval.csv` (`--out` to change). Evaluation episodes use fixed seeds.

## Stage 1 final experiments on another machine

```bash
MACHINE_TAG=lab2 bash scripts/run_stage1.sh
```

Trains PPO (500k steps) and SAC (1M steps) for wind 0 and 0.05 N with seeds 0–2, then evaluates every best
model plus PID and random at 4 wind levels x 2 observation-noise levels. It can be interrupted and re-run:
finished runs are skipped. Output: `results/stage1_eval_<tag>.csv` and `results/stage1_train_curves_<tag>.csv`.

## Other scripts

- `scripts/make_video.py` – top-down trajectory GIF, baseline vs. a trained policy.
- `scripts/check_env.py`, `scripts/check_stage2.py` – environment sanity checks.
- `scripts/tune_apf.py`, `scripts/diag_policy.py` – APF gain check, per-episode behaviour of a trained policy.
