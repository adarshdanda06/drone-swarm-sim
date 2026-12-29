"""One drone's autonomy loop: sense -> map -> plan -> act.

Modes:
  explore  fly to the best frontier, replanning every few seconds
  return   no frontiers left (or told to), fly back to the take-off spot
  landed   back home, mission over for this drone
"""
from dataclasses import dataclass, field

import numpy as np

from .control import ControlConfig, PathFollower
from .dynamics import QuadConfig, QuadState, step_quad
from .mapping import UNKNOWN, OccupancyMap
from .planning import PlannerConfig, plan_exploration, plan_to
from .sensors import LidarConfig, ThermalConfig, lidar_scan, thermal_detect


@dataclass
class DroneConfig:
    quad: QuadConfig = field(default_factory=QuadConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    sense_period: float = 0.1     # 10 Hz lidar + thermal
    replan_period: float = 2.0
    keep_goal_bonus: float = 1.5  # hysteresis: stick with the current goal unless something is clearly better
    stuck_time: float = 6.0       # no progress toward the goal for this long -> give up on it
    blacklist_time: float = 30.0


class Drone:
    def __init__(self, did, start_xy, shape, res, cfg: DroneConfig, rng, geofence=None):
        self.id = did
        self.cfg = cfg
        self.res = res
        self.rng = rng
        self.home = np.asarray(start_xy, float)
        self.geofence = geofence
        self.state = QuadState(self.home.copy(), np.zeros(2), np.zeros(2))
        self.map = OccupancyMap(shape, res)
        self.dead = np.zeros(shape, dtype=bool)  # visited frontiers we could not see past
        self.follower = PathFollower(cfg.control, cfg.quad.max_speed)
        self.mode = "explore"
        self.goal_xy = None
        self.next_sense = 0.0
        self.next_plan = 0.0
        self.blacklist = []           # [(xy, expires_t)]
        self.best_dist = np.inf
        self.last_progress_t = 0.0
        self.scan_pts = np.zeros((0, 2))
        self.found = {}               # victim index -> (t, reported xy)
        self.collisions = 0
        self.collision_log = []       # (t, xy) for debugging
        self.t = 0.0
        self.distance = 0.0
        self.trail = [self.home.copy()]
        self.n_plans = 0

    @property
    def pos(self):
        return self.state.pos

    # --- sense ------------------------------------------------------------
    def sense(self, t, world):
        if t + 1e-9 < self.next_sense:
            return
        self.next_sense = t + self.cfg.sense_period
        ang, rng_, hit = lidar_scan(world, self.pos, self.cfg.lidar, self.rng)
        self.map.integrate_scan(self.pos, ang, rng_, hit)
        d = np.stack([np.cos(ang[hit]), np.sin(ang[hit])], 1)
        self.scan_pts = self.pos[None] + rng_[hit, None] * d
        for i, xy in thermal_detect(world, self.pos, self.cfg.thermal, self.rng):
            if i not in self.found:
                self.found[i] = (t, xy)

    # --- plan -------------------------------------------------------------
    def _goal_still_useful(self, state):
        if self.goal_xy is None:
            return False
        r, c = int(self.goal_xy[1] // self.res), int(self.goal_xy[0] // self.res)
        win = state[max(0, r - 2):r + 3, max(0, c - 2):c + 3]
        return bool((win == UNKNOWN).any())

    def think(self, t, claims=()):
        self.t = t
        if self.mode == "landed":
            return
        if self.mode == "return":
            if self.follower.done(self.pos):
                self.mode = "landed"
                self.follower.clear()
            elif t >= self.next_plan:
                self._plan_home(t)
            return
        state = self.map.state()
        # progress / stuck check
        if self.goal_xy is not None:
            d = np.linalg.norm(self.goal_xy - self.pos)
            if d < self.best_dist - 0.3:
                self.best_dist, self.last_progress_t = d, t
            elif t - self.last_progress_t > self.cfg.stuck_time:
                self.blacklist.append((self.goal_xy.copy(), t + self.cfg.blacklist_time))
                self.goal_xy = None
        # arrived but the goal is still a frontier: the unknown behind it can't be observed
        # from here (inside a rubble pile, a crack too thin for the lidar). Retire it.
        if self.goal_xy is not None and np.linalg.norm(self.goal_xy - self.pos) < 0.5 \
                and self._goal_still_useful(state):
            r, c = int(self.goal_xy[1] // self.res), int(self.goal_xy[0] // self.res)
            k = int(1.0 / self.res)
            self.dead[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1] = True
            self.goal_xy = None
        need = (self.goal_xy is None or t >= self.next_plan or self.follower.done(self.pos)
                or not self._goal_still_useful(state))
        if not need:
            return
        self.blacklist = [(b, e) for b, e in self.blacklist if e > t]
        plan = plan_exploration(state, self.res, self.pos, self.cfg.planner, claims=claims,
                                blacklist=[b for b, _ in self.blacklist],
                                prefer=self.goal_xy if self._goal_still_useful(state) else None,
                                prefer_bonus=self.cfg.keep_goal_bonus, geofence=self.geofence,
                                ignore=self.dead)
        self.n_plans += 1
        self.next_plan = t + self.cfg.replan_period
        if plan is None and self.blacklist:
            self.goal_xy = None          # some goals are on timeout; hover and retry later
            self.follower.clear()
            return
        if plan is None:
            self.mode = "return"
            self.goal_xy = None
            self._plan_home(t)
            return
        new_goal = (np.array(plan.goal_rc[::-1], float) + 0.5) * self.res
        if self.goal_xy is None or np.linalg.norm(new_goal - self.goal_xy) > 0.5:
            self.best_dist, self.last_progress_t = np.inf, t
        self.goal_xy = new_goal
        self.follower.set_path(plan.path_xy)

    def _plan_home(self, t):
        self.next_plan = t + self.cfg.replan_period
        path = plan_to(self.map.state(), self.res, self.pos, self.home, self.cfg.planner, self.geofence)
        if path is None:
            path = np.vstack([self.pos, self.home])
        self.follower.set_path(path)

    # --- act --------------------------------------------------------------
    def act(self, dt, world):
        if self.mode == "landed":
            return
        a = self.follower.command(self.pos, self.state.vel, self.scan_pts)
        old = self.pos.copy()
        self.state, hit = step_quad(self.state, a, self.cfg.quad, dt, world, self.rng)
        self.collisions += int(hit)
        if hit:
            self.collision_log.append((round(self.t, 2), old.round(2).tolist()))
        self.distance += float(np.linalg.norm(self.pos - old))
        if np.linalg.norm(self.pos - self.trail[-1]) > 0.2:
            self.trail.append(self.pos.copy())
