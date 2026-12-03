import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from envs.goal_env import GoalAviary
env = GoalAviary()
for frac in [1.0, 0.0]:   # speed fraction action: 1 -> 1 m/s, 0 -> 0.5 m/s
    env.reset(seed=1); env.goal = np.array([100.0, 0, 1.0])
    env.INIT_XYZS = np.array([[0., 1.5, 1.0]]); 
    import pybullet as p
    p.resetBasePositionAndOrientation(env.DRONE_IDS[0], [0,1.5,1.0], [0,0,0,1], physicsClientId=env.CLIENT)
    env._updateAndStoreKinematicInformation()
    tr = []
    for i in range(100):
        _, _, term, _, _ = env.step(np.array([1, 0, 0, frac], dtype=np.float32))
        tr.append((env.vel[0][0], env.pos[0][2], env.rpy[0][1]))
        if term: break
    tr = np.array(tr)
    print(f"cmd {0.5*(frac+1):.1f} m/s: steps={len(tr)} vx every 10 steps:", np.round(tr[::10,0],2), "z:", np.round(tr[::10,1],2), "max|pitch|", np.abs(tr[:,2]).max().round(2))
