"""3D clip with PyBullet's offscreen software renderer (no GUI): a residual policy flying between cylinders.

    python scripts/render_3d.py --run runs/ppo_stage2_wind0.05_seed0_res --out videos/final/stage2_3d_residual.mp4
"""
import argparse, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pybullet as p
from baselines import ResidualAPF
from envs.goal_env import GoalAviary
from evaluate import FINAL_SEED0, load_sb3_policy

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--wind", type=float, default=0.05)
ap.add_argument("--gust-hold", type=int, default=30)
ap.add_argument("--scan", type=int, default=30, help="seeds to try; the first successful episode is rendered")
ap.add_argument("--out", required=True)
args = ap.parse_args()
W, H = 640, 480
pol = load_sb3_policy(args.run)
env = ResidualAPF(GoalAviary(wind_sigma=args.wind, gust_hold=args.gust_hold, n_obstacles=3, visuals=True))
u = env.unwrapped
proj = p.computeProjectionMatrixFOV(fov=55, aspect=W / H, nearVal=0.05, farVal=30)

def run(seed, render):
    obs, info = env.reset(seed=seed)
    mid = (u.pos[0] + u.goal) / 2
    frames, done, k = [], False, 0
    while not done:
        if render and k % 2 == 0:   # fixed camera looking at the middle of the route, slightly from above
            view = p.computeViewMatrixFromYawPitchRoll([mid[0], mid[1], 1.0], 3.2, 35, -35, 0, 2)
            img = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=u.CLIENT)[2]
            frames.append(np.reshape(img, (H, W, 4))[:, :, :3].astype(np.uint8))
        obs, r, term, trunc, info = env.step(pol(obs)); done = term or trunc; k += 1
    return info["cause"], frames

seed = next((FINAL_SEED0 + i for i in range(args.scan) if run(FINAL_SEED0 + i, False)[0] == "success"), FINAL_SEED0)
cause, frames = run(seed, True)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                       "-r", "15", "-i", "-", "-pix_fmt", "yuv420p", args.out], stdin=subprocess.PIPE)
for f in frames + [frames[-1]] * 15:
    ff.stdin.write(f.tobytes())
ff.stdin.close(); ff.wait()
print(f"saved {args.out}: seed {seed}, outcome {cause}, {len(frames)} frames")
