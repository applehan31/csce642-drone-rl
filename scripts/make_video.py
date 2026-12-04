"""Top-down trajectory animation (no GUI): classical baseline vs a trained SB3 policy on the same episodes.

    python scripts/make_video.py --run runs/ppo_stage1_wind0.05_seed0_gh30 --stage 1 --wind 0.05 --gust-hold 30 \
        --scan 40 --episodes 4 --out videos/final/stage1_pid_vs_ppo_wind0.05.mp4
    python scripts/make_video.py --run runs/ppo_stage2_wind0.05_seed0_res --residual --stage 2 ... --out x.mp4

--scan N rolls out N seeds first and picks representative episodes: learned policy wins, both succeed, learned fails.
Output format follows the extension (.mp4 via ffmpeg, .gif via Pillow).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from baselines import APF, PIDStraightLine, ResidualAPF, wrap_env
from envs.goal_env import GoalAviary, VOL_LOW, VOL_HIGH, MARGIN, OBS_RADIUS, GOAL_RADIUS
from evaluate import FINAL_SEED0, load_sb3_policy, run_config

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--residual", action="store_true", help="the run is a residual-on-APF policy")
ap.add_argument("--stage", type=int, default=1)
ap.add_argument("--baseline", default=None, help="pid or apf (default: pid for stage 1, apf for stage 2)")
ap.add_argument("--wind", type=float, default=0.0)
ap.add_argument("--gust-hold", type=int, default=1)
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--scan", type=int, default=0, help="number of seeds to roll out before picking episodes")
ap.add_argument("--seed0", type=int, default=FINAL_SEED0)
ap.add_argument("--label", default=None, help="display name of the learned policy")
ap.add_argument("--out", required=True)
args = ap.parse_args()
cfg = run_config(args.run)                       # wrappers the run was trained with (residual / frame stack)
cfg["residual"] = cfg["residual"] or args.residual
base = args.baseline or ("pid" if args.stage == 1 else "apf")
base_name = base.upper()
learned_name = args.label if args.label else "Residual PPO + APF" if args.residual else os.path.basename(os.path.normpath(args.run)).split("_")[0].upper()

def make_env(learned):
    env = GoalAviary(wind_sigma=args.wind, gust_hold=args.gust_hold, n_obstacles=0 if args.stage == 1 else 3)
    return wrap_env(env, **cfg) if learned else env

runners = {base_name: (make_env(False), PIDStraightLine() if base == "pid" else APF()),
           learned_name: (make_env(True), load_sb3_policy(args.run))}

def rollout(seed):
    """Run both policies on one seed; returns dict(start, goal, obstacles, traj={name: (xyz, cause)})."""
    ep = {"seed": seed, "traj": {}}
    for name, (env, pol) in runners.items():
        u = env.unwrapped
        obs, info = env.reset(seed=seed)
        if hasattr(pol, "reset"):
            pol.reset()
        ep.update(start=u.pos[0].copy(), goal=u.goal.copy(), obstacles=u.obstacles.copy())
        xyz, done = [u.pos[0].copy()], False
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs))
            xyz.append(u.pos[0].copy()); done = term or trunc
        ep["traj"][name] = (np.array(xyz), info["cause"])
    return ep

n_scan = max(args.scan, args.episodes)
pool = [rollout(args.seed0 + i) for i in range(n_scan)]
ok = lambda ep, name: ep["traj"][name][1] == "success"
wins = [e for e in pool if ok(e, learned_name) and not ok(e, base_name)]
both = [e for e in pool if ok(e, learned_name) and ok(e, base_name)]
fails = [e for e in pool if not ok(e, learned_name)]
eps = (wins[:2] + both[:1] + fails[:1]) if args.scan else []
eps += [e for e in pool if e not in eps][:max(0, args.episodes - len(eps))]
eps = eps[:args.episodes]
print(f"scanned {n_scan} seeds: {learned_name} success {sum(ok(e, learned_name) for e in pool)}, "
      f"{base_name} success {sum(ok(e, base_name) for e in pool)}; learned-only wins {len(wins)}, learned fails {len(fails)}")

STRIDE = 2   # 30 Hz sim -> 15 fps
frames = [(e, k) for e, ep in enumerate(eps)
          for k in list(range(0, max(len(t) for t, _ in ep["traj"].values()), STRIDE)) + [10**6] * 15]  # hold the end
fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.4))
fig.suptitle(f"Stage {args.stage}, wind sigma = {args.wind} N", fontsize=11)

def draw(frame):
    e, k = frame
    ep = eps[e]
    for ax, (name, (xyz, cause)) in zip(axes, ep["traj"].items()):
        ax.clear()
        ax.add_patch(plt.Rectangle(VOL_LOW[:2], *(VOL_HIGH - VOL_LOW)[:2], fill=False, ls="--", ec="#c2c2c2"))
        for c in ep["obstacles"]:
            ax.add_patch(plt.Circle(c, OBS_RADIUS, color="#666666", alpha=0.55))
        ax.add_patch(plt.Circle(ep["goal"][:2], GOAL_RADIUS, color="#008a17", alpha=0.7))
        ax.plot(*ep["start"][:2], "s", color="#191919", ms=6)
        n = min(k, len(xyz) - 1)
        col = "#257de0"
        ax.plot(xyz[:n + 1, 0], xyz[:n + 1, 1], "-", color=col, lw=2)
        ax.plot(xyz[n, 0], xyz[n, 1], "o", color=col, ms=8, mec="white", mew=1.5)
        status = cause.replace("_", " ") if n == len(xyz) - 1 else "flying"
        ax.set_title(f"{name}  |  episode {e + 1}  |  t = {n / 30:.1f} s  |  {status}", fontsize=10)
        ax.set_xlim(VOL_LOW[0] - MARGIN, VOL_HIGH[0] + MARGIN); ax.set_ylim(VOL_LOW[1] - MARGIN, VOL_HIGH[1] + MARGIN)
        ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
writer = FFMpegWriter(fps=15, bitrate=1800) if args.out.endswith(".mp4") else PillowWriter(fps=15)
FuncAnimation(fig, draw, frames=frames).save(args.out, writer=writer, dpi=100)
for e, ep in enumerate(eps):
    print(f"episode {e + 1} (seed {ep['seed']}):", {n: (c, f'{(len(t) - 1) / 30:.1f}s') for n, (t, c) in ep["traj"].items()})
print("saved", args.out, f"({len(frames)} frames)")
