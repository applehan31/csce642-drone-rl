"""Train SB3 PPO or SAC on GoalAviary.

Example:
    python train.py --algo ppo --stage 1 --seed 0 --wind 0.0 --noise 0.0 --steps 300000 --n-envs 8

Outputs in runs/<algo>_stage<k>_wind<w>_seed<s>[_<tag>]/:
    best_model.zip, best_vecnormalize.pkl   checkpoint with the best eval success (ties -> higher return)
    last_model.zip, last_vecnormalize.pkl   checkpoint from the most recent eval / end of training
    final_model.zip                         written only when training has finished (used to resume scripts)
    monitor/*.monitor.csv                   per-episode return / length / is_success / collision
    eval.csv                                periodic evaluation (fixed seeds) during training
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"   # set before importing torch/numpy; inherited by SubprocVecEnv workers

import argparse
import functools
import json
import shutil
import time

import torch

torch.set_num_threads(1)   # tiny MLPs: extra threads only fight the env processes for cores

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from baselines import ResidualAPF, wrap_env
from envs.goal_env import GoalAviary
from evaluate import append_csv, run_episodes


class EvalCSVCallback(BaseCallback):
    """Every eval_freq env steps: fixed-seed eval, append to eval.csv, save last + best checkpoints."""

    def __init__(self, run_dir, eval_freq, n_episodes, env_kwargs, stage, total_steps=0, curriculum=0.0,
                 curriculum_frac=0.6, stop_success=None, residual=False, residual_pid=False, frame_stack=1,
                 wind_curriculum=False, wind_max=0.065, wind_ramp_frac=0.4):
        super().__init__()
        self.residual_pid, self.frame_stack = residual_pid, frame_stack
        self.wind_curriculum, self.wind_max, self.wind_ramp_frac = wind_curriculum, wind_max, wind_ramp_frac
        self.total_steps, self.curriculum, self.curriculum_frac = total_steps, curriculum, curriculum_frac
        self.stop_success = stop_success
        self.residual = residual
        self.stop = False
        self.run_dir, self.eval_freq, self.n_episodes = run_dir, eval_freq, n_episodes
        self.env_kwargs, self.stage = env_kwargs, stage
        self.next_eval = eval_freq
        self.last_eval = 0
        self.best = (-1.0, -float("inf"))   # (success_rate, mean_return)
        self.eval_time = 0.0
        self.t0 = time.time()

    def _evaluate(self):
        t = time.time()
        self.last_eval = self.num_timesteps
        vn = self.model.get_vec_normalize_env()

        def policy(obs):
            action, _ = self.model.predict(vn.normalize_obs(obs), deterministic=True)
            return action
        res = run_episodes(policy, self.n_episodes, self.env_kwargs["wind_sigma"], self.env_kwargs["obs_noise"],
                           self.stage, gust_hold=self.env_kwargs["gust_hold"], c3=self.env_kwargs["c3"],
                           prox=self.env_kwargs["prox"], lat_min=self.env_kwargs["lat_min"],
                           mask_obstacle_obs=self.env_kwargs["mask_obstacle_obs"], residual=self.residual,
                           residual_pid=self.residual_pid, frame_stack=self.frame_stack)
        if self.stop_success is not None and res["success_rate"] >= self.stop_success:
            self.stop = True
        row = {"timesteps": self.num_timesteps, "wall_time": round(time.time() - self.t0, 1), **res}
        append_csv(os.path.join(self.run_dir, "eval.csv"), row)

        self.model.save(os.path.join(self.run_dir, "last_model.zip"))
        vn.save(os.path.join(self.run_dir, "last_vecnormalize.pkl"))
        score = (res["success_rate"], res["mean_return"])
        is_best = score >= self.best
        if is_best:
            self.best = score
            for f in ("model.zip", "vecnormalize.pkl"):
                shutil.copyfile(os.path.join(self.run_dir, "last_" + f), os.path.join(self.run_dir, "best_" + f))
        print(f"[eval] steps={self.num_timesteps} success={res['success_rate']:.2f} "
              f"collision={res['collision_rate']:.2f} timeout={res['timeout_rate']:.2f} "
              f"return={res['mean_return']:.1f} final_dist={res['mean_final_distance']:.2f}"
              f"{' *best*' if is_best else ''}", flush=True)
        self.eval_time += time.time() - t

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_freq
            self._evaluate()
        return not self.stop

    def _on_rollout_start(self):
        # obstacle curriculum: lateral offset shrinks linearly to the real distribution (eval is always real)
        if self.curriculum > 0:
            p = self.num_timesteps / max(self.total_steps, 1)
            lat = self.curriculum * max(0.0, 1.0 - p / self.curriculum_frac)
            self.training_env.env_method("set_lat_min", lat)
        # wind curriculum: gust std ramps 0 -> wind_max over the first wind_ramp_frac of training, then every
        # episode samples its gust std uniformly from [0, wind_max] (periodic eval keeps the fixed --wind)
        if self.wind_curriculum:
            p = self.num_timesteps / max(self.total_steps, 1)
            if p < self.wind_ramp_frac:
                self.training_env.env_method("set_wind", sigma=self.wind_max * p / self.wind_ramp_frac, wind_max=None)
            else:
                self.training_env.env_method("set_wind", sigma=None, wind_max=self.wind_max)

    def _on_training_end(self):
        if self.num_timesteps - self.last_eval > self.eval_freq // 2:  # skip a near-duplicate final eval
            self._evaluate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--gust-hold", type=int, default=1, help="control steps each gust is held (1 = i.i.d.)")
    ap.add_argument("--c3", type=float, default=0.0, help="speed penalty coefficient within 0.3 m of the goal")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=None, help="default: nproc for PPO, 1 for SAC")
    ap.add_argument("--eval-freq", type=int, default=20_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--log-std-init", type=float, default=-1.0, help="PPO initial action log-std")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--n-steps", type=int, default=None, help="PPO rollout length per env (default 2048/n_envs)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--prox", type=float, default=0.0, help="proximity penalty coefficient near cylinders")
    ap.add_argument("--lat-min", type=float, default=0.0, help="fixed min lateral cylinder offset (train AND eval)")
    ap.add_argument("--curriculum", type=float, default=0.0, help="initial lat_min for training only; shrinks to 0")
    ap.add_argument("--curriculum-frac", type=float, default=0.6, help="fraction of training over which it shrinks")
    ap.add_argument("--mask-obstacle-obs", action="store_true", help="diagnostic: zero obstacle obs dims")
    ap.add_argument("--net", type=int, default=64, help="hidden units per layer (2 layers)")
    ap.add_argument("--ent-coef", type=float, default=0.0, help="PPO entropy coefficient")
    ap.add_argument("--residual", action="store_true", help="learn a residual on top of the APF baseline (PPO)")
    ap.add_argument("--residual-pid", action="store_true", help="learn a residual on top of the PID baseline (PPO)")
    ap.add_argument("--frame-stack", type=int, default=1, help="policy sees the last K observations concatenated")
    ap.add_argument("--wind-curriculum", action="store_true",
                    help="training wind: ramp 0 -> --wind-max over the first --wind-ramp-frac of training, then "
                         "sample uniformly from [0, --wind-max] per episode (--wind is still used for the periodic eval)")
    ap.add_argument("--wind-max", type=float, default=0.065)
    ap.add_argument("--wind-ramp-frac", type=float, default=0.4)
    ap.add_argument("--stop-success", type=float, default=None, help="stop once eval success reaches this")
    ap.add_argument("--tag", default="", help="suffix appended to the run directory name")
    args = ap.parse_args()

    n_envs = args.n_envs or (os.cpu_count() if args.algo == "ppo" else 1)
    run_dir = f"runs/{args.algo}_stage{args.stage}_wind{args.wind}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:   # read back by evaluate.run_config()
        json.dump(vars(args), f, indent=1)
    env_kwargs = dict(wind_sigma=args.wind, obs_noise=args.noise, gust_hold=args.gust_hold, c3=args.c3,
                      prox=args.prox, lat_min=args.lat_min, mask_obstacle_obs=args.mask_obstacle_obs, n_obstacles=0 if args.stage == 1 else 3)

    venv = make_vec_env(GoalAviary, n_envs=n_envs, seed=args.seed, env_kwargs=env_kwargs,
                        monitor_dir=os.path.join(run_dir, "monitor"),
                        monitor_kwargs=dict(info_keywords=("is_success", "collision", "final_distance")),
                        wrapper_class=(functools.partial(wrap_env, residual=args.residual, residual_pid=args.residual_pid,
                                                         frame_stack=args.frame_stack)
                                       if (args.residual_pid or args.frame_stack > 1)
                                       else (ResidualAPF if args.residual else None)),
                        vec_env_cls=SubprocVecEnv if n_envs > 1 else DummyVecEnv)
    policy_kwargs = dict(net_arch=[args.net, args.net])
    if args.algo == "ppo":
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
        model = PPO("MlpPolicy", venv, policy_kwargs=dict(log_std_init=args.log_std_init, **policy_kwargs),
                    seed=args.seed, device="cpu", gamma=args.gamma, ent_coef=args.ent_coef,
                    n_steps=args.n_steps or max(2048 // n_envs, 64), batch_size=args.batch_size, verbose=0)
        if args.residual or args.residual_pid:   # zero residual at the start -> initial behaviour equals APF
            torch.nn.init.zeros_(model.policy.action_net.weight)
            torch.nn.init.zeros_(model.policy.action_net.bias)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = SAC("MlpPolicy", venv, policy_kwargs=policy_kwargs, seed=args.seed, device="cpu", gamma=args.gamma,
                    learning_starts=5000, verbose=0)

    cb = EvalCSVCallback(run_dir, args.eval_freq, args.eval_episodes, env_kwargs, args.stage, total_steps=args.steps,
                         curriculum=args.curriculum, curriculum_frac=args.curriculum_frac,
                         stop_success=args.stop_success, residual=args.residual, residual_pid=args.residual_pid,
                         frame_stack=args.frame_stack, wind_curriculum=args.wind_curriculum, wind_max=args.wind_max,
                         wind_ramp_frac=args.wind_ramp_frac)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    dt = time.time() - t0
    model.save(os.path.join(run_dir, "last_model.zip"))
    venv.save(os.path.join(run_dir, "last_vecnormalize.pkl"))
    shutil.copyfile(os.path.join(run_dir, "last_model.zip"), os.path.join(run_dir, "final_model.zip"))
    venv.close()
    print(f"[done] {model.num_timesteps} steps in {dt:.0f}s; training-only throughput "
          f"{model.num_timesteps / (dt - cb.eval_time):.0f} steps/s (n_envs={n_envs}, eval took {cb.eval_time:.0f}s) "
          f"-> {run_dir}  best success={cb.best[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
