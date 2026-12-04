"""Classical baselines. A policy is a callable: obs (np.ndarray) -> action (4,) in [-1, 1]."""
import gymnasium as gym
import numpy as np

from envs.goal_env import DRONE_RADIUS, MAX_SPEED, OBS_RADIUS, decode_offsets


def _to_action(v):
    """Desired velocity vector [m/s] -> (direction, speed fraction) action, speed capped at MAX_SPEED."""
    speed = np.linalg.norm(v)
    direction = v / speed if speed > 1e-6 else np.zeros(3)
    return np.append(direction, 2.0 * min(speed, MAX_SPEED) / MAX_SPEED - 1.0).astype(np.float32)


def _attract(obs, k):
    """Velocity toward the goal: speed = min(MAX_SPEED, k * distance), using goal - noisy position = obs[3:6]."""
    to_goal = np.asarray(obs[3:6], dtype=np.float64)
    d = np.linalg.norm(to_goal)
    return (to_goal / d * min(MAX_SPEED, k * d) if d > 1e-6 else np.zeros(3)), d


class PIDStraightLine:
    """Fly straight at the goal; the env's built-in PID tracks the velocity command. Ignores obstacles."""

    def __init__(self, k=1.0):
        self.k = k

    def __call__(self, obs):
        v, _ = _attract(obs, self.k)
        return _to_action(v)


class APF:
    """Artificial potential field: PID-style attraction + Khatib repulsion from each cylinder.

    Repulsion (horizontal only): k_rep * (1/rho - 1/rho0) / rho^2 away from the cylinder, for rho < rho0,
    where rho = distance from the drone's edge to the cylinder surface.
    k_tan adds a tangential component (same magnitude scale, on the side the goal lies) to slide around
    cylinders instead of stalling in the local minimum in front of them; fade_dist scales the repulsion
    down close to the goal so the goal stays reachable when a cylinder is nearby.
    rep_max caps each cylinder's repulsion [m/s] and smooth low-pass filters the commanded velocity
    (v <- (1-smooth)*v_prev + smooth*v): without them the command flips abruptly near a cylinder and the
    velocity controller tips the drone over. slow_rho > 0 also caps the speed at
    MAX_SPEED * clip(rho_min / slow_rho, 0.3, 1) so the drone slows down when it is close to a cylinder.
    """

    def __init__(self, k=1.0, k_rep=0.02, rho0=0.8, k_tan=1.0, fade_dist=0.8, rep_max=2.0, smooth=0.3, slow_rho=0.4):
        self.k, self.k_rep, self.rho0, self.k_tan, self.fade_dist = k, k_rep, rho0, k_tan, fade_dist
        self.rep_max, self.smooth, self.slow_rho = rep_max, smooth, slow_rho
        self.v_prev = None

    def reset(self):
        self.v_prev = None

    def __call__(self, obs):
        v, d = _attract(obs, self.k)
        fade = min(1.0, d / self.fade_dist) ** 2 if self.fade_dist > 0 else 1.0   # ~0 at the goal
        rho_min = np.inf
        for off in decode_offsets(obs[15:]):   # drone -> cylinder centre [m], cylinders in sensing range
            dist = np.linalg.norm(off)
            rho = max(dist - OBS_RADIUS - DRONE_RADIUS, 1e-3)
            rho_min = min(rho_min, rho)
            if rho >= self.rho0 or dist < 1e-6:
                continue
            mag = fade * min(self.k_rep * (1.0 / rho - 1.0 / self.rho0) / rho ** 2, self.rep_max)
            away = -off / dist
            v[:2] += mag * away
            if self.k_tan > 0:
                tan = np.array([-away[1], away[0]])
                if np.dot(tan, obs[3:5]) < 0:      # pick the tangent that points toward the goal side
                    tan = -tan
                v[:2] += self.k_tan * mag * tan
        cap = MAX_SPEED * (np.clip(rho_min / self.slow_rho, 0.3, 1.0) if self.slow_rho > 0 else 1.0)
        speed = np.linalg.norm(v)
        if speed > cap:
            v *= cap / speed
        if self.v_prev is not None:
            v = (1.0 - self.smooth) * self.v_prev + self.smooth * v
        self.v_prev = v
        return _to_action(v)


class ResidualAPF(gym.Wrapper):
    """Residual RL on top of APF: executed action = clip(APF(obs) + scale * policy_action, -1, 1).

    Observation, reward and action space are unchanged, so train.py / evaluate.py work as-is (--residual).
    """

    def __init__(self, env, scale=0.5):
        super().__init__(env)
        self.scale = scale
        self.apf = APF()
        self._obs = None

    def reset(self, **kwargs):
        self._obs, info = self.env.reset(**kwargs)
        self.apf.reset()
        return self._obs, info

    def step(self, action):
        a = np.clip(self.apf(self._obs) + self.scale * np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._obs, r, term, trunc, info = self.env.step(a)
        return self._obs, r, term, trunc, info


class ResidualPID(gym.Wrapper):
    """Residual RL on top of the straight-line PID baseline (Stage 1):
    executed action = clip(PID(obs) + scale * policy_action, -1, 1). Same idea as ResidualAPF."""

    def __init__(self, env, scale=0.5):
        super().__init__(env)
        self.scale = scale
        self.pid = PIDStraightLine()
        self._obs = None

    def reset(self, **kwargs):
        self._obs, info = self.env.reset(**kwargs)
        return self._obs, info

    def step(self, action):
        a = np.clip(self.pid(self._obs) + self.scale * np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._obs, r, term, trunc, info = self.env.step(a)
        return self._obs, r, term, trunc, info


class FrameStack(gym.Wrapper):
    """Observation = the last k observations concatenated (oldest first, newest last); at reset the first
    observation is repeated k times. Lets a memoryless policy infer a held gust from the recent motion.
    Must be the outermost wrapper: the residual wrappers below it keep using the single current observation."""

    def __init__(self, env, k=4):
        super().__init__(env)
        self.k = int(k)
        n = env.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.k * n,), dtype=np.float32)
        self._frames = []

    def _stacked(self):
        return np.concatenate(self._frames).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._frames = [np.asarray(obs, dtype=np.float32)] * self.k
        return self._stacked(), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self._frames = self._frames[1:] + [np.asarray(obs, dtype=np.float32)]
        return self._stacked(), r, term, trunc, info


def wrap_env(env, residual=False, residual_pid=False, frame_stack=1):
    """Apply the optional wrappers in the one valid order: residual (APF or PID) inside, frame stack outside."""
    if residual:
        env = ResidualAPF(env)
    if residual_pid:
        env = ResidualPID(env)
    if frame_stack and frame_stack > 1:
        env = FrameStack(env, frame_stack)
    return env


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        return self.rng.uniform(-1.0, 1.0, 4).astype(np.float32)
