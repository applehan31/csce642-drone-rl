"""Top-down trajectory animation (no GUI): classical baseline vs a trained SB3 policy on the same episodes.

    python scripts/make_video.py --run runs/ppo_stage1_wind0.0_seed0 --stage 1 --out videos/stage1_pid_vs_ppo.gif
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from baselines import APF, PIDStraightLine
from envs.goal_env import GoalAviary, VOL_LOW, VOL_HIGH, MARGIN, OBS_RADIUS, GOAL_RADIUS
from evaluate import EVAL_SEED0, load_sb3_policy

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--stage", type=int, default=1)
ap.add_argument("--baseline", default=None, help="pid or apf (default: pid for stage 1, apf for stage 2)")
ap.add_argument("--wind", type=float, default=0.0)
ap.add_argument("--gust-hold", type=int, default=1)
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--out", required=True)
args = ap.parse_args()
base = args.baseline or ("pid" if args.stage == 1 else "apf")
policies = {base.upper(): PIDStraightLine() if base == "pid" else APF(),
            os.path.basename(os.path.normpath(args.run)).split("_")[0].upper(): load_sb3_policy(args.run)}

# roll out every policy on the same seeds, recording true positions
env = GoalAviary(wind_sigma=args.wind, gust_hold=args.gust_hold, n_obstacles=0 if args.stage == 1 else 3)
eps = []   # per episode: dict(start, goal, obstacles, traj={name: (xyz array, cause)})
for i in range(args.episodes):
    ep = {"traj": {}}
    for name, pol in policies.items():
        obs, info = env.reset(seed=EVAL_SEED0 + i)
        if hasattr(pol, "reset"):
            pol.reset()
        ep.update(start=env.pos[0].copy(), goal=env.goal.copy(), obstacles=env.obstacles.copy())
        xyz, done = [env.pos[0].copy()], False
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs))
            xyz.append(env.pos[0].copy()); done = term or trunc
        ep["traj"][name] = (np.array(xyz), info["cause"])
    eps.append(ep)
env.close()

STRIDE = 2   # 30 Hz sim -> 15 fps
frames = [(e, k) for e, ep in enumerate(eps)
          for k in list(range(0, max(len(t) for t, _ in ep["traj"].values()), STRIDE)) + [10**6] * 12]  # hold the end
fig, axes = plt.subplots(1, len(policies), figsize=(4.6 * len(policies), 4.9))

def draw(frame):
    e, k = frame
    ep = eps[e]
    for ax, (name, (xyz, cause)) in zip(axes, ep["traj"].items()):
        ax.clear()
        ax.add_patch(plt.Rectangle(VOL_LOW[:2], *(VOL_HIGH - VOL_LOW)[:2], fill=False, ls="--", ec="gray"))
        for c in ep["obstacles"]:
            ax.add_patch(plt.Circle(c, OBS_RADIUS, color="firebrick", alpha=0.6))
        ax.add_patch(plt.Circle(ep["goal"][:2], GOAL_RADIUS, color="green", alpha=0.5))
        ax.plot(*ep["start"][:2], "ks", ms=6)
        n = min(k, len(xyz) - 1)
        ax.plot(xyz[:n + 1, 0], xyz[:n + 1, 1], "-", color="tab:blue", lw=1.5)
        ax.plot(xyz[n, 0], xyz[n, 1], "o", color="tab:blue", ms=7)
        status = cause if n == len(xyz) - 1 else "flying"
        ax.set_title(f"{name} | episode {e + 1} | t={n / 30:.1f}s z={xyz[n, 2]:.2f}m | {status}", fontsize=9)
        ax.set_xlim(VOL_LOW[0] - MARGIN, VOL_HIGH[0] + MARGIN); ax.set_ylim(VOL_LOW[1] - MARGIN, VOL_HIGH[1] + MARGIN)
        ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
FuncAnimation(fig, draw, frames=frames).save(args.out, writer=PillowWriter(fps=15), dpi=80)
for e, ep in enumerate(eps):
    print(f"episode {e + 1}:", {n: (c, f'{(len(t) - 1) / 30:.1f}s') for n, (t, c) in ep["traj"].items()})
print("saved", args.out, f"({len(frames)} frames)")
