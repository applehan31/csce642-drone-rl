"""Phase-1 sanity checks: env_checker, speed limit, hover drift, wind effect, env steps/sec."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from gymnasium.utils.env_checker import check_env
from envs.goal_env import GoalAviary

env = GoalAviary()
check_env(env, skip_render_check=True)
print("env_checker: PASSED", env.action_space, env.observation_space)

# speed limit: command full speed along +x for 3 s
obs, _ = env.reset(seed=1)
env.goal = np.array([100.0, 0, 1.0])  # keep success from triggering
speeds = []
for _ in range(90):
    obs, r, term, trunc, info = env.step(np.array([1, 0, 0, 1], dtype=np.float32))
    speeds.append(np.linalg.norm(env.vel[0]))
    if term: break
print(f"full-speed command: max speed {max(speeds):.3f} m/s, speed after 1s {speeds[29]:.3f}, steps survived {len(speeds)}")

# hover: zero-speed command for 5 s, measure drift
obs, _ = env.reset(seed=2); p0 = env.pos[0].copy()
for _ in range(150):
    env.step(np.array([0, 0, 0, -1], dtype=np.float32))
print(f"hover 5s drift: {np.linalg.norm(env.pos[0]-p0):.4f} m (dz={env.pos[0][2]-p0[2]:+.4f})")
env.close()

# wind: constant hover command, displacement after 1 control step with known force
env = GoalAviary(wind_sigma=0.02)
obs, _ = env.reset(seed=3); p0 = env.pos[0].copy()
for _ in range(150):
    env.step(np.array([0, 0, 0, -1], dtype=np.float32))
print(f"hover 5s drift with wind_sigma=0.02: {np.linalg.norm(env.pos[0]-p0):.4f} m")
env.close()

# steps/sec, single env, random actions (includes resets)
env = GoalAviary(wind_sigma=0.02, obs_noise=0.01)
env.reset(seed=0); n = 20000; t = time.time()
for _ in range(n):
    _, _, term, trunc, _ = env.step(env.action_space.sample())
    if term or trunc: env.reset()
print(f"single-env speed: {n/(time.time()-t):.0f} steps/s")
