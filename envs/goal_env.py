"""GoalAviary: single Crazyflie flies from a random start to a random goal under random gusts.

Built on gym-pybullet-drones VelocityAviary (velocity commands tracked by DSLPIDControl).
Stage 1: n_obstacles=0.  Stage 2: n_obstacles=3 vertical cylinders between start and goal.
"""
import numpy as np
import pybullet as p
from gymnasium import spaces
from gymnasium.utils import seeding
from scipy import ndimage

from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

# Flight volume (ENU, metres)
VOL_LOW = np.array([0.0, 0.0, 0.5])
VOL_HIGH = np.array([3.0, 3.0, 1.5])
MARGIN = 0.5            # allowed excursion outside the volume before termination
MIN_START_GOAL = 2.0    # minimum start-goal separation [m]
MAX_SPEED = 1.0         # commanded speed limit [m/s]
GOAL_RADIUS = 0.1       # success: within this distance [m] ...
GOAL_SPEED = 0.2        # ... and slower than this [m/s]
NEAR_GOAL = 0.3         # optional speed penalty (c3) applies within this distance [m]
GROUND_Z = 0.05         # below this height counts as hitting the ground [m]
MAX_TILT = 1.0          # |roll| or |pitch| above this counts as flipped [rad]
EPISODE_SECONDS = 15.0

# Stage 2 obstacles
OBS_RADIUS = 0.3        # cylinder radius [m]
OBS_HEIGHT = 2.5        # taller than the flight volume (+ margin)
DRONE_RADIUS = 0.06     # collision if horizontal distance to cylinder axis < OBS_RADIUS + DRONE_RADIUS
OBS_CLEAR = 0.6         # min horizontal distance from cylinder centre to start and to goal [m]
OBS_LATERAL = 0.75      # cylinders sampled within this lateral distance of the start-goal line [m]
PROX_DIST = 0.3         # optional proximity penalty (prox) applies within this distance of a surface [m]
OBS_SENSE = 1.5         # cylinders farther than this (surface distance) read as zero in the observation [m]
MIN_GAP = 0.5           # a corridor at least this wide must connect start and goal [m]

# grid used for the "is there a passable path" check (covers volume + margin)
_GRID_RES = 0.05
_GX, _GY = np.meshgrid(np.arange(VOL_LOW[0] - MARGIN, VOL_HIGH[0] + MARGIN + 1e-9, _GRID_RES),
                       np.arange(VOL_LOW[1] - MARGIN, VOL_HIGH[1] + MARGIN + 1e-9, _GRID_RES), indexing="ij")


def encode_offsets(offs):
    """Raw horizontal offsets drone -> cylinder centre, (n, 2) -> bounded features, nearest first.

    feature = unit direction * max(0, 1 - surface_distance / OBS_SENSE): zero for far cylinders, norm -> 1 at
    the surface. Raw metre offsets of far, irrelevant cylinders stopped PPO from learning even goal reaching.
    """
    dist = np.linalg.norm(offs, axis=1)
    order = np.argsort(dist)
    offs, dist = offs[order], np.maximum(dist[order], 1e-6)
    prox = np.clip(1.0 - (dist - OBS_RADIUS) / OBS_SENSE, 0.0, 1.0)
    return (offs / dist[:, None] * prox[:, None]).ravel()


def decode_offsets(feat):
    """Inverse of encode_offsets for cylinders within sensing range; returns (m, 2) raw offsets (m <= n)."""
    f = np.asarray(feat, dtype=np.float64).reshape(-1, 2)
    prox = np.linalg.norm(f, axis=1)
    keep = prox > 1e-6
    f, prox = f[keep], prox[keep]
    dist = (1.0 - np.minimum(prox, 1.0)) * OBS_SENSE + OBS_RADIUS
    return f / prox[:, None] * dist[:, None]


def layout_passable(centers, start_xy, goal_xy):
    """True if start and goal are connected by a corridor >= MIN_GAP wide (inside volume + margin)."""
    free = np.ones(_GX.shape, dtype=bool)
    for c in centers:
        free &= np.hypot(_GX - c[0], _GY - c[1]) > OBS_RADIUS + MIN_GAP / 2
    labels, _ = ndimage.label(free)
    cell = lambda q: tuple(np.round((np.asarray(q) - (VOL_LOW[:2] - MARGIN)) / _GRID_RES).astype(int))
    ls, lg = labels[cell(start_xy)], labels[cell(goal_xy)]
    return ls != 0 and ls == lg


class GoalAviary(VelocityAviary):

    def __init__(self,
                 wind_sigma: float = 0.0,
                 obs_noise: float = 0.0,
                 gust_hold: int = 1,
                 n_obstacles: int = 0,
                 c1: float = 10.0,
                 c2: float = 0.01,
                 c3: float = 0.0,
                 prox: float = 0.0,
                 lat_min: float = 0.0,
                 mask_obstacle_obs: bool = False,
                 visuals: bool = False,
                 gui: bool = False,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 30):
        self.wind_sigma = float(wind_sigma)
        self.obs_noise = float(obs_noise)
        self.gust_hold = max(int(gust_hold), 1)  # gust resampled every gust_hold control steps (1 = i.i.d.)
        self.n_obstacles = int(n_obstacles)
        self.c1, self.c2, self.c3 = c1, c2, c3  # c3: speed penalty when within NEAR_GOAL of the goal
        self.visuals = visuals   # create goal / cylinder visual shapes without the GUI (offscreen rendering)
        self.mask_obstacle_obs = mask_obstacle_obs   # diagnostic: zero the obstacle dims of the observation
        self.prox = prox        # proximity penalty coefficient (per step, within PROX_DIST of a cylinder surface)
        self.lat_min = lat_min  # cylinders sampled with |lateral offset| in [lat_min, lat_min + OBS_LATERAL];
        #                         0 = real Stage 2 distribution, > 0.36 = start-goal line never blocked
        self.goal = np.array([2.0, 2.0, 1.0])
        self.obstacles = np.zeros((0, 2))        # cylinder centres (x, y), set in reset()
        self.wind = np.zeros(3)
        self.wind_max = None    # set by set_wind(): each episode then samples wind_sigma ~ U(0, wind_max)
        self.max_steps = int(EPISODE_SECONDS * ctrl_freq)
        self.ep_steps = 0
        self.d_prev = 0.0
        super().__init__(drone_model=DroneModel.CF2X,
                         num_drones=1,
                         initial_xyzs=np.array([[0.0, 0.0, 1.0]]),
                         physics=Physics.PYB,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=False,
                         obstacles=self.n_obstacles > 0,   # -> _addObstacles() on every reset
                         user_debug_gui=False)
        self.SPEED_LIMIT = MAX_SPEED  # VelocityAviary default is only ~0.25 m/s

    # ---- spaces (flat, single drone) -------------------------------------
    def _actionSpace(self):
        return spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    def _observationSpace(self):
        n = 15 + 2 * self.n_obstacles
        return spaces.Box(low=-np.inf, high=np.inf, shape=(n,), dtype=np.float32)

    # ---- reset / step ----------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random, _ = seeding.np_random(seed)
        while True:
            start = self.np_random.uniform(VOL_LOW, VOL_HIGH)
            goal = self.np_random.uniform(VOL_LOW, VOL_HIGH)
            if np.linalg.norm(goal - start) >= MIN_START_GOAL:
                break
        self.goal = goal
        self.INIT_XYZS = start.reshape(1, 3)
        if self.n_obstacles > 0:
            self.obstacles = self._sample_obstacles(start[:2], goal[:2])
        if self.wind_max is not None:   # wind curriculum, second phase (training only)
            self.wind_sigma = float(self.np_random.uniform(0.0, self.wind_max))
        self.wind = np.zeros(3)
        self.ep_steps = 0
        self.ctrl[0].reset()
        obs, _ = super().reset(seed=None, options=options)  # seed=None keeps our RNG
        self.d_prev = float(np.linalg.norm(self.goal - self.pos[0]))
        if self.GUI or self.visuals:
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=GOAL_RADIUS,
                                      rgbaColor=[0, 1, 0, 0.5], physicsClientId=self.CLIENT)
            p.createMultiBody(baseVisualShapeIndex=vis, basePosition=self.goal.tolist(),
                              physicsClientId=self.CLIENT)
        return obs, self._info("")

    def _sample_obstacles(self, s, g):
        """Cylinder centres in the band between start and goal; resample until a passable layout is found."""
        axis = g - s
        e = axis / np.linalg.norm(axis)
        perp = np.array([-e[1], e[0]])
        while True:
            t = self.np_random.uniform(0.0, 1.0, self.n_obstacles)
            u = (self.np_random.uniform(self.lat_min, self.lat_min + OBS_LATERAL, self.n_obstacles)
                 * self.np_random.choice([-1.0, 1.0], self.n_obstacles))
            c = s + t[:, None] * axis + u[:, None] * perp
            if min(np.linalg.norm(c - s, axis=1).min(), np.linalg.norm(c - g, axis=1).min()) < OBS_CLEAR:
                continue
            if layout_passable(c, s, g):
                return c

    def set_lat_min(self, lat_min):
        """Curriculum hook (called through VecEnv.env_method); takes effect at the next reset."""
        self.lat_min = float(lat_min)

    def set_wind(self, sigma=None, wind_max=None):
        """Wind-curriculum hook (VecEnv.env_method). sigma: fixed gust std from now on;
        wind_max: sample the gust std uniformly from [0, wind_max] at every reset (None switches that off)."""
        if sigma is not None:
            self.wind_sigma = float(sigma)
        self.wind_max = None if wind_max is None else float(wind_max)

    def step(self, action):
        # gust F ~ N(0, sigma^2 I) resampled every gust_hold control steps, held over all physics substeps (see _physics)
        if self.wind_sigma > 0 and self.ep_steps % self.gust_hold == 0:
            self.wind = self.np_random.normal(0.0, self.wind_sigma, 3)
        obs, _, _, _, _ = super().step(action)
        self.ep_steps += 1

        pos, vel, rpy = self.pos[0], self.vel[0], self.rpy[0]  # true state
        d = float(np.linalg.norm(self.goal - pos))
        reward = self.c1 * (self.d_prev - d) - self.c2
        if d < NEAR_GOAL:
            reward -= self.c3 * float(np.linalg.norm(vel))
        if self.prox > 0 and len(self.obstacles):
            surf = np.linalg.norm(self.obstacles - pos[:2], axis=1).min() - OBS_RADIUS   # distance to nearest surface
            if surf < PROX_DIST:
                reward -= self.prox * (1.0 - max(surf, 0.0) / PROX_DIST)
        self.d_prev = d

        # outcome of this step; "cause" is '' while the episode continues
        cause = ""
        if d < GOAL_RADIUS and np.linalg.norm(vel) < GOAL_SPEED:
            cause = "success"
        elif len(self.obstacles) and (np.linalg.norm(self.obstacles - pos[:2], axis=1).min() < OBS_RADIUS + DRONE_RADIUS
                                      or self._touching_cylinder()):
            cause = "obstacle"
        elif abs(rpy[0]) > MAX_TILT or abs(rpy[1]) > MAX_TILT:
            cause = "tilt"
        elif pos[2] < GROUND_Z:
            cause = "ground"
        elif np.any(pos < VOL_LOW - MARGIN) or np.any(pos > VOL_HIGH + MARGIN):
            cause = "out_of_volume"
        terminated = cause != ""
        if cause == "success":
            reward += 10.0
        elif terminated:
            reward -= 10.0
        truncated = bool(not terminated and self.ep_steps >= self.max_steps)
        if truncated:
            cause = "timeout"
        return obs, float(reward), terminated, truncated, self._info(cause)

    def _touching_cylinder(self):
        """Physical contact with a cylinder (the body can touch it just outside the geometric threshold)."""
        contacts = p.getContactPoints(bodyA=int(self.DRONE_IDS[0]), physicsClientId=self.CLIENT)
        return any(c[2] != self.PLANE_ID for c in contacts)

    def _info(self, cause):
        return {"is_success": cause == "success",
                "collision": cause in ("obstacle", "tilt", "ground", "out_of_volume"),
                "final_distance": float(np.linalg.norm(self.goal - self.pos[0])),
                "cause": cause}

    # ---- simulator hooks -------------------------------------------------
    def _addObstacles(self):
        for c in self.obstacles:
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=OBS_RADIUS, height=OBS_HEIGHT,
                                         physicsClientId=self.CLIENT)
            vis = p.createVisualShape(p.GEOM_CYLINDER, radius=OBS_RADIUS, length=OBS_HEIGHT,
                                      rgbaColor=[0.8, 0.2, 0.2, 0.8], physicsClientId=self.CLIENT) if (self.GUI or self.visuals) else -1
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                              basePosition=[c[0], c[1], OBS_HEIGHT / 2], physicsClientId=self.CLIENT)

    def _computeObs(self):
        s = self._getDroneStateVector(0)
        pos, rpy, vel, ang = s[0:3], s[7:10], s[10:13], s[13:16]
        parts = [pos, self.goal - pos, vel, rpy, ang]
        if self.n_obstacles > 0:
            # horizontal offsets drone -> each cylinder centre [m]
            offs = (self.obstacles - pos[:2]) if len(self.obstacles) else np.full((self.n_obstacles, 2), 100.0)
            parts.append(offs.ravel())
        obs = np.concatenate(parts)
        if self.obs_noise > 0:   # same sensor noise on every measured quantity, incl. the raw offsets
            obs = obs + self.np_random.normal(0.0, self.obs_noise, obs.shape)
        if self.n_obstacles > 0:
            feat = encode_offsets(obs[15:].reshape(-1, 2))
            obs = np.concatenate([obs[:15], np.zeros_like(feat) if self.mask_obstacle_obs else feat])
        return obs.astype(np.float32)

    def _preprocessAction(self, action):
        """action in [-1,1]^4 -> (direction, speed fraction in [0,1]) -> motor RPMs."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
        vel_cmd = np.array([[a[0], a[1], a[2], 0.5 * (a[3] + 1.0)]])
        return super()._preprocessAction(vel_cmd)

    def _physics(self, rpm, nth_drone):
        # applyExternalForce is cleared after every stepSimulation -> re-apply each substep
        if self.wind_sigma > 0:
            com, _ = p.getBasePositionAndOrientation(self.DRONE_IDS[nth_drone], physicsClientId=self.CLIENT)
            p.applyExternalForce(self.DRONE_IDS[nth_drone], -1, forceObj=self.wind.tolist(),
                                 posObj=com, flags=p.WORLD_FRAME, physicsClientId=self.CLIENT)
        super()._physics(rpm, nth_drone)

    # unused VelocityAviary hooks (step() above computes these)
    def _computeReward(self):
        return 0.0

    def _computeTerminated(self):
        return False

    def _computeTruncated(self):
        return False

    def _computeInfo(self):
        return {}
