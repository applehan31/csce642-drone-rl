"""3D presentation clips: baseline vs learned policy on the same episode, side by side, fixed camera (no GUI).

The episode is simulated first (exactly as in evaluate.py), then replayed in a separate render-only PyBullet scene:
the whole 3 x 3 m flight area is in view, cylinders are drawn shorter and semi-transparent (render only), the drone is drawn enlarged
with a coloured marker and a trail of small spheres, start = black sphere, goal = green sphere.

    python scripts/render_3d_v3.py --stage 2 --run runs/ppo_stage2_wind0.05_seed0_res \
        --out videos/final_v3/stage2_apf_vs_residual_3d_wind0.05.mp4
    python scripts/render_3d_v3.py --stage 1 --run runs/ppo_stage1_wind0.05_seed2_pidres_wcfs --label "Residual PPO + PID" \
        --out videos/final_v3/stage1_pid_vs_residual_pid_3d_wind0.05.mp4
Output: <out> (1280x720, 30 fps, real time) and <out without .mp4>_still.png (middle frame).
Single process, single thread.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pybullet as p
import torch
torch.set_num_threads(1)
from PIL import Image, ImageDraw, ImageFont
import matplotlib
from baselines import APF, PIDStraightLine, wrap_env
from envs.goal_env import GoalAviary, VOL_LOW, VOL_HIGH, OBS_RADIUS, GOAL_RADIUS
from evaluate import FINAL_SEED0, load_sb3_policy, run_config

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--stage", type=int, required=True)
ap.add_argument("--wind", type=float, default=0.05)
ap.add_argument("--gust-hold", type=int, default=30)
ap.add_argument("--scan", type=int, default=60)
ap.add_argument("--seed", type=int, default=None, help="render this evaluation seed instead of scanning")
ap.add_argument("--label", default="Residual PPO + APF")
ap.add_argument("--out", required=True)
ap.add_argument("--cam", type=float, nargs=3, default=[5.0, 83.0, -51.0], metavar=("DIST", "YAW", "PITCH"))
ap.add_argument("--target", type=float, nargs=3, default=[1.5, 1.5, 0.5])
ap.add_argument("--fov", type=float, default=55.0)
ap.add_argument("--cyl-height", type=float, default=1.5, help="cylinder height in the render (real: 2.5 m; flight volume ends at 1.5 m)")
ap.add_argument("--still-only", action="store_true", help="only write the middle frame (camera check)")
args = ap.parse_args()

PW, PH = 640, 720                     # one panel; two panels side by side = 1280 x 720
base = "pid" if args.stage == 1 else "apf"
NAMES = [base.upper(), args.label]
COLS = {NAMES[0]: (37, 125, 224), NAMES[1]: (244, 114, 48)}      # blue = baseline, orange = learned

# ---- 1. simulate ---------------------------------------------------------------------------------------
cfg = run_config(args.run)
mk = lambda learned: (lambda e: wrap_env(e, **cfg) if learned else e)(
    GoalAviary(wind_sigma=args.wind, gust_hold=args.gust_hold, n_obstacles=0 if args.stage == 1 else 3))
runners = {NAMES[0]: (mk(False), PIDStraightLine() if base == "pid" else APF()), NAMES[1]: (mk(True), load_sb3_policy(args.run))}


def rollout(name, seed):
    env, pol = runners[name]; u = env.unwrapped
    obs, info = env.reset(seed=seed)
    if hasattr(pol, "reset"):
        pol.reset()
    xyz, quat, done = [u.pos[0].copy()], [u.quat[0].copy()], False
    while not done:
        obs, r, term, trunc, info = env.step(pol(obs))
        xyz.append(u.pos[0].copy()); quat.append(u.quat[0].copy()); done = term or trunc
    return dict(xyz=np.array(xyz), quat=np.array(quat), cause=info["cause"], goal=u.goal.copy(), obstacles=u.obstacles.copy())


def pick():
    """First held-out seed where the baseline fails and the learned policy succeeds; a baseline crash (short clip) is
    preferred over a baseline timeout."""
    fallback = None
    for seed in ([args.seed] if args.seed is not None else range(FINAL_SEED0, FINAL_SEED0 + args.scan)):
        b = rollout(NAMES[0], seed)
        if b["cause"] == "success" and args.seed is None:
            continue
        l = rollout(NAMES[1], seed)
        if args.seed is not None or (l["cause"] == "success" and b["cause"] != "timeout"):
            return seed, b, l
        if l["cause"] == "success" and fallback is None:
            fallback = (seed, b, l)
    return fallback


seed, eb, el = pick()
eps = {NAMES[0]: eb, NAMES[1]: el}
print(f"seed {seed}: " + ", ".join(f"{n}: {e['cause']} after {(len(e['xyz']) - 1) / 30:.1f} s" for n, e in eps.items()))
for env, _ in runners.values():
    env.close()

# ---- 2. render-only scenes -----------------------------------------------------------------------------
import gym_pybullet_drones
URDF = os.path.join(os.path.dirname(gym_pybullet_drones.__file__), "assets", "cf2x.urdf")
DRONE_SCALE = 3.0


def body(c, vis, pos, orn=(0, 0, 0, 1)):
    return p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=list(pos), baseOrientation=orn, physicsClientId=c)


def build(ep, col):
    c = p.connect(p.DIRECT)
    rgb = [v / 255 for v in col]
    box = lambda half, rgba: p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, physicsClientId=c)
    sph = lambda r, rgba: p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=rgba, physicsClientId=c)
    body(c, box([2.6, 2.6, 0.01], [0.93, 0.93, 0.93, 1]), [1.5, 1.5, -0.01])                       # floor
    t = 0.012                                                                                      # 3 x 3 m area outline
    for x0, y0, hx, hy in ((1.5, 0, 1.5, t), (1.5, 3, 1.5, t), (0, 1.5, t, 1.5), (3, 1.5, t, 1.5)):
        body(c, box([hx, hy, 0.004], [0.35, 0.35, 0.35, 1]), [x0, y0, 0.004])
    cyls = []
    for o in ep["obstacles"]:                                                                      # shorter cylinders
        cyls.append(body(c, p.createVisualShape(p.GEOM_CYLINDER, radius=OBS_RADIUS, length=args.cyl_height, rgbaColor=[0.42, 0.42, 0.5, 1],
                                    physicsClientId=c), [o[0], o[1], args.cyl_height / 2]))
    start, goal = ep["xyz"][0], ep["goal"]
    for q, rgba, r in ((start, [0.05, 0.05, 0.05, 1], 0.07), (goal, [0.0, 0.62, 0.1, 1], GOAL_RADIUS)):
        body(c, sph(r, rgba), q)
        body(c, p.createVisualShape(p.GEOM_CYLINDER, radius=0.008, length=float(q[2]), rgbaColor=rgba, physicsClientId=c),
             [q[0], q[1], q[2] / 2])                                                               # pole to the floor
        body(c, p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=0.004, rgbaColor=rgba, physicsClientId=c), [q[0], q[1], 0.006])
    drone = p.loadURDF(URDF, start.tolist(), globalScaling=DRONE_SCALE, useFixedBase=True, physicsClientId=c)
    marker = body(c, sph(0.055, rgb + [1]), start)
    shadow = body(c, p.createVisualShape(p.GEOM_CYLINDER, radius=0.06, length=0.004, rgbaColor=[0.25, 0.25, 0.25, 1], physicsClientId=c),
                  [start[0], start[1], 0.008])
    return dict(c=c, cyls=cyls, drone=drone, marker=marker, shadow=shadow, trail=sph(0.02, rgb + [1]), n_trail=0)


VIEW = p.computeViewMatrixFromYawPitchRoll(args.target, args.cam[0], args.cam[1], args.cam[2], 0, 2)
PROJ = p.computeProjectionMatrixFOV(fov=args.fov, aspect=PW / PH, nearVal=0.05, farVal=30)
FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
F_BIG = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"), 30)
F_SMALL = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans.ttf"), 22)
STATUS = {"success": "reached the goal", "obstacle": "hit a cylinder", "tilt": "tipped over", "ground": "hit the ground",
          "out_of_volume": "left the flight area", "timeout": "timed out (15 s)"}
TRAIL_EVERY = 2
CYL_ALPHA = 0.45


def panel(name, sc, k):
    ep = eps[name]; n = min(k, len(ep["xyz"]) - 1); c = sc["c"]
    pos = ep["xyz"][n]
    p.resetBasePositionAndOrientation(sc["drone"], pos.tolist(), ep["quat"][n].tolist(), physicsClientId=c)
    p.resetBasePositionAndOrientation(sc["marker"], [pos[0], pos[1], pos[2] + 0.07], [0, 0, 0, 1], physicsClientId=c)
    p.resetBasePositionAndOrientation(sc["shadow"], [pos[0], pos[1], 0.008], [0, 0, 0, 1], physicsClientId=c)
    while sc["n_trail"] * TRAIL_EVERY <= n:                       # trail: one small sphere every TRAIL_EVERY steps
        body(c, sc["trail"], ep["xyz"][sc["n_trail"] * TRAIL_EVERY]); sc["n_trail"] += 1
    shot = lambda: np.reshape(p.getCameraImage(PW, PH, VIEW, PROJ, renderer=p.ER_TINY_RENDERER, shadow=0, lightDirection=[1, 1, 3],
                                               physicsClientId=c)[2], (PH, PW, 4))[:, :, :3].astype(np.float32)
    a = shot()
    if sc["cyls"]:      # TinyRenderer ignores alpha: render again without the cylinders and blend -> semi-transparent
        for b, o in zip(sc["cyls"], ep["obstacles"]):
            p.resetBasePositionAndOrientation(b, [o[0], o[1], -50], [0, 0, 0, 1], physicsClientId=c)
        a = CYL_ALPHA * a + (1 - CYL_ALPHA) * shot()
        for b, o in zip(sc["cyls"], ep["obstacles"]):
            p.resetBasePositionAndOrientation(b, [o[0], o[1], args.cyl_height / 2], [0, 0, 0, 1], physicsClientId=c)
    im = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, PW, 92], fill=(255, 255, 255))
    d.rectangle([18, 20, 42, 44], fill=COLS[name]); d.text((54, 12), name, font=F_BIG, fill=(25, 25, 25))
    done = n == len(ep["xyz"]) - 1
    d.text((18, 56), f"t = {n / 30:4.1f} s   " + (STATUS[ep["cause"]] if done else "flying"), font=F_SMALL,
           fill=((0, 138, 23) if ep["cause"] == "success" else (200, 40, 40)) if done else (90, 90, 90))
    return im


def frame(scenes, k, title):
    im = Image.new("RGB", (2 * PW, PH), (255, 255, 255))
    for i, name in enumerate(NAMES):
        im.paste(panel(name, scenes[name], k), (i * PW, 0))
    d = ImageDraw.Draw(im)
    d.line([PW, 0, PW, PH], fill=(120, 120, 120), width=2)
    d.text((18, PH - 36), title, font=F_SMALL, fill=(60, 60, 60))
    return im


title = f"Stage {args.stage}, wind sigma {args.wind:g} N, same episode (evaluation seed {seed}); black = start, green = goal"
n_steps = max(len(e["xyz"]) for e in eps.values())
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
still = args.out[:-4] + "_still.png"
scenes = {n: build(eps[n], COLS[n]) for n in NAMES}
if args.still_only:
    frame(scenes, n_steps // 2, title).save(still); print("saved", still); sys.exit()
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * PW}x{PH}", "-r", "30",
                       "-i", "-", "-threads", "1", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", args.out], stdin=subprocess.PIPE)
for k in range(n_steps):                 # one frame per 30 Hz control step = real time at 30 fps
    im = frame(scenes, k, title)
    if k == n_steps // 2:
        im.save(still)
    ff.stdin.write(im.tobytes())
for _ in range(60):                      # hold the final frame for 2 s
    ff.stdin.write(im.tobytes())
ff.stdin.close(); ff.wait()
print(f"saved {args.out} ({n_steps + 60} frames, {(n_steps + 60) / 30:.1f} s) and {still}")
