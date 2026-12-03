"""Clean SAC throughput (1 env, 1 torch thread, no eval): steps/s once gradient updates are running."""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch; torch.set_num_threads(1)
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from envs.goal_env import GoalAviary
venv = VecNormalize(make_vec_env(GoalAviary, n_envs=1), norm_reward=False)
m = SAC("MlpPolicy", venv, policy_kwargs=dict(net_arch=[64, 64]), learning_starts=1000, device="cpu")
t = time.time(); m.learn(1000); t1 = time.time(); m.learn(8000, reset_num_timesteps=False)
print(f"SAC 1 env: {8000/(time.time()-t1):.0f} steps/s with updates ({1000/(t1-t):.0f} steps/s during random warm-up)")
