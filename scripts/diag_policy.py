"""What does a trained policy do on Stage 2? Per-episode behaviour, split by whether the straight line is blocked.
    python scripts/diag_policy.py RUN_DIR [n_episodes]"""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from envs.goal_env import GoalAviary, OBS_RADIUS, DRONE_RADIUS
from evaluate import load_sb3_policy, EVAL_SEED0
run = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
pol = load_sb3_policy(run); env = GoalAviary(n_obstacles=3)
stats = {True: collections.Counter(), False: collections.Counter()}; rows = []
for i in range(n):
    obs, info = env.reset(seed=EVAL_SEED0 + i)
    s, g = env.pos[0].copy(), env.goal.copy(); L = np.linalg.norm(g[:2] - s[:2]); e = (g[:2] - s[:2]) / L
    rel = env.obstacles - s[:2]; along = rel @ e; lat = np.abs(rel @ np.array([-e[1], e[0]]))
    blocked = bool(np.any((lat < OBS_RADIUS + DRONE_RADIUS) & (along > 0) & (along < L)))
    done, sp, acts, steps = False, [], [], 0
    while not done:
        a = pol(obs); obs, r, term, trunc, info = env.step(a); done = term or trunc; steps += 1
        sp.append(np.linalg.norm(env.vel[0])); acts.append(a)
    acts = np.array(acts)
    stats[blocked][info["cause"]] += 1
    rows.append((blocked, info["cause"], steps / 30, np.linalg.norm(g - s), info["final_distance"], np.mean(sp), np.mean(sp[-30:]),
                 0.5 * (acts[:, 3].mean() + 1), s[2] - env.pos[0][2] if False else env.pos[0][2] - g[2]))
print("line blocked :", dict(stats[True])); print("line free    :", dict(stats[False]))
print("blocked cause   T[s] d0   d_end  v_mean v_last1s cmd_speed_frac dz_to_goal")
for r in rows[:14]:
    print(f"{str(r[0]):7} {r[1]:13} {r[2]:5.1f} {r[3]:.2f} {r[4]:.2f}  {r[5]:.2f}   {r[6]:.2f}     {r[7]:.2f}          {r[8]:+.2f}")
