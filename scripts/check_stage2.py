"""Stage 2 sanity: env_checker, layout statistics, reset cost."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from gymnasium.utils.env_checker import check_env
from envs.goal_env import GoalAviary, OBS_RADIUS, DRONE_RADIUS
env = GoalAviary(n_obstacles=3)
check_env(env, skip_render_check=True)
print("env_checker stage 2: PASSED", env.observation_space.shape)
blocked, dmin, t = 0, [], time.time()
for i in range(200):
    obs, _ = env.reset(seed=i)
    s, g = env.pos[0][:2], env.goal[:2]
    e = (g - s) / np.linalg.norm(g - s)
    rel = env.obstacles - s
    along = rel @ e; lat = np.abs(rel @ np.array([-e[1], e[0]]))
    blocked += bool(np.any((lat < OBS_RADIUS + DRONE_RADIUS) & (along > 0) & (along < np.linalg.norm(g - s))))
    dmin.append(min(np.linalg.norm(env.obstacles - s, axis=1).min(), np.linalg.norm(env.obstacles - g, axis=1).min()))
    from envs.goal_env import decode_offsets
    dec = decode_offsets(obs[15:])
    near = sorted(np.linalg.norm(env.obstacles - s, axis=1))[:len(dec)]
    assert np.allclose(np.linalg.norm(dec, axis=1), near, atol=1e-4)   # encode/decode round trip
print(f"200 resets in {time.time()-t:.1f}s; straight line blocked in {blocked/2:.0f}% of layouts; min centre distance to start/goal {min(dmin):.2f} m")
