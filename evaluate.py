"""Evaluate a baseline or a saved SB3 model on GoalAviary with fixed evaluation seeds.

Examples:
    python evaluate.py --policy pid --wind 0.05 --gust-hold 30 --episodes 100
    python evaluate.py --policy apf --stage 2 --wind 0.05 --gust-hold 30
    python evaluate.py --policy runs/ppo_stage1_wind0.0_seed0
"""
import argparse
import collections
import csv
import json
import os
import pickle

import numpy as np

from baselines import APF, PIDStraightLine, RandomPolicy, ResidualAPF, wrap_env
from envs.goal_env import GoalAviary

EVAL_SEED0 = 10_000  # episode i uses seed EVAL_SEED0 + i; used for checkpoint selection during training
FINAL_SEED0 = 20_000  # held-out seeds for the final evaluation tables (never used for checkpoint selection)
CAUSES = ("success", "obstacle", "tilt", "ground", "out_of_volume", "timeout")


def run_episodes(policy, n_episodes=100, wind_sigma=0.0, obs_noise=0.0, stage=1, seed0=EVAL_SEED0, gui=False,
                 gust_hold=1, c3=0.0, residual=False, residual_pid=False, frame_stack=1, **env_extra):
    env = GoalAviary(wind_sigma=wind_sigma, obs_noise=obs_noise, gust_hold=gust_hold, c3=c3,
                     n_obstacles=0 if stage == 1 else 3, gui=gui, **env_extra)
    dt = 1.0 / env.CTRL_FREQ
    # residual: the policy outputs a residual on top of APF (residual_pid: on top of PID); frame_stack: last k obs
    env = wrap_env(env, residual=residual, residual_pid=residual_pid, frame_stack=frame_stack)
    causes, times, dists, rets = collections.Counter(), [], [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed0 + i)
        if hasattr(policy, "reset"):
            policy.reset()   # stateful baselines (APF smoothing)
        done, ret, steps = False, 0.0, 0
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += r
            steps += 1
            done = term or trunc
        causes[info["cause"]] += 1
        dists.append(info["final_distance"])
        rets.append(ret)
        if info["is_success"]:
            times.append(steps * dt)
    env.close()
    n = n_episodes
    res = {
        "episodes": n,
        "success_rate": causes["success"] / n,
        "collision_rate": sum(causes[c] for c in ("obstacle", "tilt", "ground", "out_of_volume")) / n,
        "timeout_rate": causes["timeout"] / n,
        "mean_time_to_goal": float(np.mean(times)) if times else float("nan"),  # successful episodes only
        "mean_final_distance": float(np.mean(dists)),
        "mean_return": float(np.mean(rets)),
    }
    res.update({f"n_{c}": causes[c] for c in CAUSES[1:]})   # failure-cause counts
    return res


def load_sb3_policy(run_dir, deterministic=True, which="best"):
    """Load <which>_model.zip + <which>_vecnormalize.pkl from a run directory; returns obs -> action."""
    from stable_baselines3 import PPO, SAC
    algo = SAC if os.path.basename(os.path.normpath(run_dir)).startswith("sac") else PPO
    model = algo.load(os.path.join(run_dir, f"{which}_model.zip"), device="cpu")
    with open(os.path.join(run_dir, f"{which}_vecnormalize.pkl"), "rb") as f:
        vn = pickle.load(f)
    vn.training = False

    def policy(obs):
        action, _ = model.predict(vn.normalize_obs(obs), deterministic=deterministic)
        return action
    return policy


def run_config(run_dir):
    """Wrapper settings a run was trained with: dict(residual, residual_pid, frame_stack).
    Read from <run_dir>/config.json (written by train.py); older runs have none -> '_res' suffix means residual-on-APF."""
    cfg = dict(residual=False, residual_pid=False, frame_stack=1)
    path = os.path.join(run_dir, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        cfg.update({k: saved[k] for k in cfg if k in saved})
    elif os.path.basename(os.path.normpath(run_dir)).endswith("_res"):
        cfg["residual"] = True
    return cfg


def make_policy(name, which="best"):
    if name == "pid":
        return PIDStraightLine()
    if name == "apf":
        return APF()
    if name == "random":
        return RandomPolicy()
    return load_sb3_policy(name, which=which)


def append_csv(path, row):
    """Append a row; if the existing file has different columns, rewrite it with the union of columns."""
    rows, fields = [], list(row.keys())
    if os.path.exists(path):
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            old = rd.fieldnames or []
            if old == fields:
                with open(path, "a", newline="") as g:
                    csv.DictWriter(g, fieldnames=fields).writerow(row)
                return
            rows = list(rd)
            fields = fields + [k for k in old if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows + [row])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="'pid', 'apf', 'random', or a run directory")
    ap.add_argument("--which", default="best", choices=["best", "last"], help="checkpoint to load from a run dir")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--gust-hold", type=int, default=1, help="control steps each gust is held (1 = i.i.d.)")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default="results/eval.csv")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--residual", action="store_true", help="policy was trained with train.py --residual")
    ap.add_argument("--residual-pid", action="store_true", help="policy was trained with train.py --residual-pid")
    ap.add_argument("--frame-stack", type=int, default=1, help="policy was trained with train.py --frame-stack K")
    ap.add_argument("--seed0", type=int, default=EVAL_SEED0, help="first evaluation seed (episode i uses seed0 + i)")
    ap.add_argument("--tag", default="", help="machine / run tag written to the CSV")
    args = ap.parse_args()

    wrap = dict(residual=args.residual, residual_pid=args.residual_pid, frame_stack=args.frame_stack)
    if os.path.exists(os.path.join(args.policy, "config.json")):   # newer runs record their wrappers
        saved = run_config(args.policy)
        wrap = dict(residual=wrap["residual"] or saved["residual"], residual_pid=wrap["residual_pid"] or saved["residual_pid"],
                    frame_stack=max(wrap["frame_stack"], saved["frame_stack"]))
    res = run_episodes(make_policy(args.policy, args.which), args.episodes, args.wind, args.noise, args.stage,
                       seed0=args.seed0, gui=args.gui, gust_hold=args.gust_hold, **wrap)
    row = {"machine": args.tag, "policy": args.policy + ("+residual" if args.residual else ""), "stage": args.stage, "wind_sigma": args.wind, "gust_hold": args.gust_hold,
           "obs_noise": args.noise, "eval_seed0": args.seed0, **res}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    append_csv(args.out, row)
    print(row)
