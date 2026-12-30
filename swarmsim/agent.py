"""One drone's autonomy loop: sense -> map -> plan -> act.

Modes:
  explore  fly to the best frontier, replanning every few seconds
  return   no frontiers left (or told to), fly back to the take-off spot
  landed   back home, mission over for this drone
"""
from dataclasses import dataclass, field

import numpy as np

from .control import ControlConfig, PathFollower
from .localization import LocalizationConfig, Odometry, scan_match
from .dynamics import QuadConfig, QuadState, step_quad
from .mapping import FREE, OCC, UNKNOWN, OccupancyMap
from .planning import PlannerConfig, plan_exploration, plan_to
from .sensors import LidarConfig, ThermalConfig, lidar_scan, thermal_blobs, thermal_detect
from .tracks import TrackConfig, TrackSet


@dataclass
class BatteryConfig:
    enabled: bool = False
    endurance: float = 300.0      # seconds of hover on a full pack (small indoor quads: 4 to 8 min)
    speed_cost: float = 0.25      # extra drain at full speed, as a fraction of hover drain
    reserve: float = 0.08         # fraction of the pack never planned away
    margin: float = 1.5           # safety factor on the estimated trip home
    safe_return: bool = True      # turn back while the trip home still fits in the battery
    swap_time: float = 45.0       # responders swap the pack and relaunch (None: no relaunch)


@dataclass
class RelayConfig:
    link_margin_dB: float = 6.0   # keep this much budget in hand when choosing a relay spot
    retarget: float = 3.0         # seconds between relay spot updates
    budget_dB: float = 80.0       # must match the radio's link budget
    wall_dB: float = 12.0
    L0: float = 40.0
    exponent: float = 2.2


@dataclass
class DroneConfig:
    quad: QuadConfig = field(default_factory=QuadConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    loc: LocalizationConfig = field(default_factory=LocalizationConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    tracks: TrackConfig = field(default_factory=TrackConfig)
    relay: RelayConfig = field(default_factory=RelayConfig)
    prior_beta: float = 0.0       # weight of the learned victim prior in frontier gain (0 = off, 1 = proportional)
    prior_source: str = "learned" # learned | oracle (true victim spots: an upper bound on what any prior could give)
    prior_period: float = 6.0     # recompute the prior map this often (s); it changes slowly
    fusion: str = "sum"           # sum: static world | recent: newest observations win (aftershocks)
    fusion_window: float = 10.0
    replan_on_block: bool = False # replan at once when known obstacles appear on the current path
    sync_tol: float = 0.5         # publish a map block only when a cell moved this much (None: every touch)
    sense_period: float = 0.1     # 10 Hz lidar + thermal
    search_aware: bool = True     # frontiers = not yet swept by the thermal camera (vs. lidar only)
    coordinate: bool = True       # coordinate frontier choice with teammates heard on the radio
    allocation: str = "claims"    # claims: discount teammates' announced goals | auction: greedy auction
    peer_timeout: float = 5.0     # forget a teammate's goal/position after this long without news
    replan_period: float = 2.0
    keep_goal_bonus: float = 3.0  # hysteresis: stick with the current goal unless something is clearly better
    stuck_time: float = 6.0       # no progress toward the goal for this long -> give up on it
    wander_window: float = 15.0   # moved less than wander_dist (net) in this window -> give up on the goal
    wander_dist: float = 1.0
    blacklist_time: float = 30.0
    max_failures: int = 2         # a goal area that failed this often is given up for good
    land_radius: float = 1.2      # returning drones land (exit the building) this close to home
    report_policy: str = "none"   # none | return: fly back toward the base to deliver victim reports
    report_delay: float = 20.0    # an unreported victim this old (s) with no base link triggers a trip
    base_link_fresh: float = 5.0  # heard from the base (directly or through a teammate) this recently

_PRIOR = None     # loaded once per process


class Drone:
    is_base = False

    def __init__(self, did, start_xy, shape, res, cfg: DroneConfig, rng, geofence=None,
                 n_layers=1, active_at=0.0, role="explore", relay_rank=0, base_xy=None):
        self.id = did
        self.cfg = cfg
        self.res = res
        self.rng = rng
        self.home = np.asarray(start_xy, float)
        self.role = role              # "explore" or "relay" (holds a radio link for the others)
        self.relay_rank = relay_rank  # relay 0 hangs off the base, relay 1 off relay 0, ...
        self.base_xy = self.home if base_xy is None else np.asarray(base_xy, float)
        self.next_relay = 0.0
        self.geofence = geofence
        self.state = QuadState(self.home.copy(), np.zeros(2), np.zeros(2))
        self.map = OccupancyMap(shape, res)
        self.dead = np.zeros(shape, dtype=bool)  # visited frontiers we could not see past
        from .teammap import TeamMap
        self.team = TeamMap(did, n_layers, self.map, tol=cfg.sync_tol, fusion=cfg.fusion, window=cfg.fusion_window)   # our layer + teammates' copies
        self.searched = self.team.swept[did]          # our own thermal sweep (shared via team)
        self.peers = {}                               # id -> latest status heard over the radio
        self.base_link_t = -np.inf                    # last time we had a path to the base (any hops)
        self.base_knows = set()                       # victims we know the base has been told about
        self.n_report_trips = 0
        self.alive = True
        self.active_at = active_at
        self.visited = np.zeros(shape, dtype=bool)   # cells the drone center flew through
        self.follower = PathFollower(cfg.control, cfg.quad.max_speed)
        self.mode = "waiting" if active_at > 0 else "explore"
        self.goal_xy = None
        self.next_sense = 0.0
        self.next_plan = 0.0
        self.blacklist = []           # [(xy, expires_t)]
        self.failures = []            # every goal we gave up on, to spot repeat offenders
        self.best_dist = np.inf
        self.last_progress_t = 0.0
        self.scan_pts = np.zeros((0, 2))
        self.found = {}               # victim index -> (t, reported xy)
        self.collisions = 0
        self.crash_events = 0
        self._in_contact = False
        self.collision_log = []       # (t, xy) for debugging
        self.t = 0.0
        self.distance = 0.0
        self.trail = [self.home.copy()]
        self.recent = []              # [(t, xy)] for the wander check
        self.n_plans = 0
        self._prior_cache = None   # (valid_until, weights)
        self.n_path_blocked = 0
        self._world = None
        self._next_block_check = 0.0
        self.hold_until = 0.0         # don't replan before this (hovering while goals are on timeout)
        self.est = self.home.copy()   # where the drone *thinks* it is (take-off pad is surveyed)
        self.odom = Odometry(cfg.loc, np.random.default_rng([did, 77]))
        self.pose_err = []            # (t, |est - true|) for evaluation only
        self.energy = cfg.battery.endurance
        self.tracks = TrackSet(cfg.tracks, did)                 # victim reports built from blobs
        self.blob_rng = np.random.default_rng([did, 555])       # own stream: keeps other results unchanged
        self.batt_return = False      # current trip home is for a battery swap, not the end
        self.next_batt_check = 0.0
        self.home_len = 0.0
        self.n_battery_returns = 0
        self.n_relaunches = 0
        self.battery_dead = False
        self.avg_speed = 0.6          # running average ground speed while flying, m/s

    @property
    def pos(self):
        """The drone's own position estimate. Everything the drone decides uses this."""
        return self.est

    @property
    def true_pos(self):
        """Ground truth, used only by the physics, sensors and the evaluator."""
        return self.state.pos

    # --- sense ------------------------------------------------------------
    def sense(self, t, world):
        if not self.alive or self.mode in ("waiting", "landed"):
            return
        if t + 1e-9 < self.next_sense:
            return
        self.next_sense = t + self.cfg.sense_period
        self._world = world        # only the oracle-prior ablation reads it
        ang, rng_, hit = lidar_scan(world, self.true_pos, self.cfg.lidar, self.rng)
        if self.cfg.loc.drift and self.cfg.loc.scan_match:
            rel = rng_[hit, None] * np.stack([np.cos(ang[hit]), np.sin(ang[hit])], 1)
            fix, _ = scan_match(self.team.fused().lo, self.res, self.est, rel, self.cfg.loc)
            self.est = self.est + self.cfg.loc.gain * fix
        changed = self.map.integrate_scan(self.pos, ang, rng_, hit)
        self.team.touch(changed, t)
        swept = self.map.ray_cells(self.pos, ang, rng_, self.cfg.thermal.max_range)
        self.searched.reshape(-1)[swept] = True
        self.team.mark_own(np.concatenate([changed, swept]))
        d = np.stack([np.cos(ang[hit]), np.sin(ang[hit])], 1)
        self.scan_pts = self.pos[None] + rng_[hit, None] * d
        for i, xy in thermal_detect(world, self.true_pos, self.cfg.thermal, self.rng):
            if i not in self.found:
                # the camera measures the victim relative to the drone; report it in our frame
                self.found[i] = (t, self.est + (xy - self.true_pos))
        for xy, score, truth in thermal_blobs(world, self.true_pos, self.cfg.thermal, self.blob_rng):
            self.tracks.add(self.est + (xy - self.true_pos), score, t, truth)
        self.pose_err.append((t, float(np.linalg.norm(self.est - self.true_pos))))

    # --- plan -------------------------------------------------------------
    def _give_up(self, t):
        """Current goal failed: time it out, and retire its area if it keeps failing."""
        g = self.goal_xy.copy()
        self.blacklist.append((g, t + self.cfg.blacklist_time))
        self.failures.append(g)
        if sum(np.linalg.norm(f - g) < 2.0 for f in self.failures) >= self.cfg.max_failures:
            r, c = int(g[1] // self.res), int(g[0] // self.res)
            k = int(1.0 / self.res)
            self.dead[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1] = True
        self.goal_xy = None

    def _goal_still_useful(self, state):
        if self.goal_xy is None:
            return False
        r, c = int(self.goal_xy[1] // self.res), int(self.goal_xy[0] // self.res)
        win = state[max(0, r - 2):r + 3, max(0, c - 2):c + 3]
        if self.cfg.search_aware:
            sw = self.searched[max(0, r - 2):r + 3, max(0, c - 2):c + 3]
            return bool(((win == UNKNOWN) | ((win == FREE) & ~sw)).any())
        return bool((win == UNKNOWN).any())

    def receive_status(self, other, t):
        """Radio contact with a teammate or the base: note where it is, where it's going,
        and any victims it has seen."""
        self.tracks.merge_from(other.tracks, t)
        # gossip: teammates' latest status travels hop by hop, newest wins
        for pid, rec in other.peers.items():
            if pid != self.id and (pid not in self.peers or rec["t"] > self.peers[pid]["t"]):
                self.peers[pid] = dict(rec)
        if other.is_base:
            self.base_link_t = t
            self.base_knows |= set(other.found_at_base)
            return
        self.peers[other.id] = {"t": t, "pos": other.pos.copy(),
                                "goal": None if other.goal_xy is None else other.goal_xy.copy(),
                                "mode": other.mode, "role": other.role, "rank": other.relay_rank}
        for v, rec in other.found.items():
            if v not in self.found or rec[0] < self.found[v][0]:
                self.found[v] = rec
        # multi-hop: if a teammate can reach the base, so can our data (it will relay it)
        self.base_link_t = max(self.base_link_t, other.base_link_t)
        self.base_knows |= other.base_knows

    def _link_ok_on_map(self, a, b, grid):
        from .comms import CommsConfig, link_loss
        c = self.cfg.relay
        cc = CommsConfig(model="radio", L0=c.L0, exponent=c.exponent, wall_dB=c.wall_dB, budget_dB=c.budget_dB)
        return link_loss(cc, grid, a, b) <= c.budget_dB - c.link_margin_dB

    def _relay_think(self, t):
        """Relay drone: fly to the farthest point along the route from my anchor (the base, or
        the relay ahead of me in the chain) toward the explorers that still has a solid link back
        to the anchor, judged with walls from the shared map. Then hover there and forward traffic."""
        from types import SimpleNamespace
        active = [p for p in self.peers.values() if t - p["t"] <= 10.0 and p.get("role") == "explore"
                  and p["mode"] in ("explore", "report")]
        if not active:
            known = [p for p in self.peers.values() if p.get("role") == "explore"]
            if t > self.active_at + 30 and known and all(p["mode"] in ("landed", "dead") for p in known):
                self.mode = "return"
                self.role = "explore"          # from here on it behaves like any drone heading home
                self._plan_home(t)
            return
        if t < self.next_relay and self.follower.path is not None:
            return
        self.next_relay = t + self.cfg.relay.retarget
        anchor = self.base_xy
        for p in self.peers.values():
            if p.get("role") == "relay" and p.get("rank") == self.relay_rank - 1 and t - p["t"] <= 10.0:
                anchor = p["pos"]
        target = np.mean([p["pos"] for p in active], axis=0)
        fused = self.team.fused()
        state = fused.state()
        route = plan_to(state, self.res, anchor, target, self.cfg.planner, self.geofence, self.visited)
        if route is None:
            return
        # resample the route every 0.4 m and walk back from the far end
        seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
        s_cum = np.concatenate([[0], np.cumsum(seg)])
        ss = np.arange(0, s_cum[-1] + 1e-9, 0.4)
        pts = np.stack([np.interp(ss, s_cum, route[:, 0]), np.interp(ss, s_cum, route[:, 1])], 1)
        grid = SimpleNamespace(occ=fused.occupied(), res=self.res)
        spot = pts[0]
        for p in pts[::-1]:
            if self._link_ok_on_map(anchor, p, grid):
                spot = p
                break
        self.goal_xy = spot
        path = plan_to(state, self.res, self.pos, spot, self.cfg.planner, self.geofence, self.visited)
        if path is not None:
            self.follower.set_path(path)

    def _battery_says_go_home(self, t):
        """True when the estimated trip home (with margin) plus the reserve is about to exceed
        what is left in the pack. The trip length comes from a real path on the shared map."""
        b = self.cfg.battery
        if not (b.enabled and b.safe_return) or self.mode not in ("explore", "report", "relay"):
            return False
        if t >= self.next_batt_check:
            self.next_batt_check = t + 2.0
            path = plan_to(self.team.fused().state(), self.res, self.pos, self.home, self.cfg.planner,
                           self.geofence, self.visited)
            self.home_len = (np.linalg.norm(np.diff(path, axis=0), axis=1).sum() if path is not None
                             else 2 * np.linalg.norm(self.pos - self.home))
        # speed this drone actually averages in this building (braking, corners, traffic)
        cruise = max(0.35, min(self.avg_speed, 0.8 * self.cfg.quad.max_speed))
        need = self.home_len / cruise * (1 + b.speed_cost) * b.margin + b.reserve * b.endurance + 2.0
        return self.energy < need

    def _needs_report_trip(self, t):
        if t - self.base_link_t <= self.cfg.base_link_fresh:
            return False
        return any(v not in self.base_knows and t - tv >= self.cfg.report_delay
                   for v, (tv, _) in self.found.items())

    def _fresh_peers(self, t):
        return [p for p in self.peers.values() if t - p["t"] <= self.cfg.peer_timeout]

    def think(self, t, claims=None):
        self.t = t
        if not self.alive or self.mode == "landed":
            return
        if self.mode == "waiting":
            if t < self.active_at:
                return
            self.mode = "explore"
            self.energy = self.cfg.battery.endurance          # fresh pack
        if self._battery_says_go_home(t):
            self.mode = "return"
            self.batt_return = True
            self.n_battery_returns += 1
            self.goal_xy = None
            self._plan_home(t)
            return
        if self.role == "relay" and self.mode in ("explore", "relay"):
            self.mode = "relay"
            self._relay_think(t)
            return
        teammates = []
        if claims is None:
            fresh = [p for p in self._fresh_peers(t) if p["mode"] == "explore"] if self.cfg.coordinate else []
            if self.cfg.allocation == "auction":
                claims = []
                teammates = [(p["pos"], p["goal"]) for p in fresh]
            else:
                claims = [p["goal"] for p in fresh if p["goal"] is not None]
        if self.mode == "report":
            if t - self.base_link_t <= 1.0:          # delivered (or a relay to the base is in reach)
                self.mode = "explore"
                self.goal_xy = None
            else:
                if self.follower.done(self.pos) or t >= self.next_plan:
                    self._plan_home(t)
                return
        if self.mode == "explore" and self.cfg.report_policy == "return" and self._needs_report_trip(t):
            self.mode = "report"
            self.n_report_trips += 1
            self.goal_xy = None
            self._plan_home(t)
            return
        if self.mode in ("return", "report") and self._blocked_now(t):
            self.next_plan = t                         # the way home just got blocked: replan it
        if self.mode == "return":
            if self.follower.done(self.pos) or np.linalg.norm(self.pos - self.home) < self.cfg.land_radius:
                self.follower.clear()
                if self.batt_return and self.cfg.battery.swap_time is not None:
                    # pack swap at the entry, then back to work
                    self.mode = "waiting"
                    self.active_at = t + self.cfg.battery.swap_time
                    self.batt_return = False
                    self.n_relaunches += 1
                    self.state.vel[:] = 0
                else:
                    self.mode = "landed"
            elif t >= self.next_plan:
                self._plan_home(t)
            return
        state = self.team.fused().state()
        # the map changed under our path (new rubble from an aftershock, or a wall we hadn't
        # resolved yet): replan now instead of waiting for the next replan tick
        if self._blocked_now(t, state):
            self.next_plan = t
        # progress / stuck check
        if self.goal_xy is not None:
            d = np.linalg.norm(self.goal_xy - self.pos)
            if d < self.best_dist - 0.3:
                self.best_dist, self.last_progress_t = d, t
            elif t - self.last_progress_t > self.cfg.stuck_time:
                self._give_up(t)
        # dithering check that survives goal switches: little net motion over a long window
        self.recent.append((t, self.pos.copy()))
        while self.recent and self.recent[0][0] < t - self.cfg.wander_window:
            self.recent.pop(0)
        if (self.goal_xy is not None and t - self.recent[0][0] >= self.cfg.wander_window - 0.1
                and np.linalg.norm(self.pos - self.recent[0][1]) < self.cfg.wander_dist):
            self._give_up(t)
            self.recent.clear()
        # arrived but the goal is still a frontier: the unknown behind it can't be observed
        # from here (inside a rubble pile, a crack too thin for the lidar). Retire it.
        if self.goal_xy is not None and np.linalg.norm(self.goal_xy - self.pos) < 0.5 \
                and self._goal_still_useful(state):
            r, c = int(self.goal_xy[1] // self.res), int(self.goal_xy[0] // self.res)
            k = int(1.0 / self.res)
            self.dead[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1] = True
            self.goal_xy = None
        if t < self.hold_until:
            return
        need = (self.goal_xy is None or t >= self.next_plan or self.follower.done(self.pos)
                or not self._goal_still_useful(state))
        if not need:
            return
        self.blacklist = [(b, e) for b, e in self.blacklist if e > t]
        prior = None
        if self.cfg.prior_beta > 0:
            if self._prior_cache is None or t >= self._prior_cache[0]:
                self._prior_cache = (t + self.cfg.prior_period, self._prior_weights(state))
            prior = self._prior_cache[1]
        plan = plan_exploration(state, self.res, self.pos, self.cfg.planner, claims=claims,
                                blacklist=[b for b, _ in self.blacklist],
                                prefer=self.goal_xy if self._goal_still_useful(state) else None,
                                prefer_bonus=self.cfg.keep_goal_bonus, geofence=self.geofence,
                                ignore=self.dead,
                                searched=self.team.swept_any() if self.cfg.search_aware else None,
                                visited=self.visited, teammates=teammates, prior=prior)
        self.n_plans += 1
        self.next_plan = t + self.cfg.replan_period
        if isinstance(plan, str):        # "no_start": hover, the next scans will usually fix it
            self.follower.clear()
            self.hold_until = t + 0.5
            return
        if plan is None and self.blacklist:
            self.goal_xy = None          # some goals are on timeout; hover and retry later
            self.follower.clear()
            self.hold_until = t + 2.0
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

    def _blocked_now(self, t, state=None):
        """Rate-limited check (4 Hz) whether known obstacles now sit on the rest of our path."""
        if not (self.cfg.replan_on_block and self.follower.path is not None and t >= self._next_block_check):
            return False
        self._next_block_check = t + 0.25
        if self._path_blocked(self.team.fused().state() if state is None else state):
            self.n_path_blocked += 1
            return True
        return False

    def _path_blocked(self, state):
        """Does the rest of our path run within the hard clearance of a known obstacle?"""
        P = self.follower.path
        k = int(np.argmin(np.linalg.norm(P - self.pos, axis=1)))
        P = P[k:]
        if len(P) < 2:
            return False
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        n = max(2, int(seg.sum() / (self.res * 0.5)))
        s_ = np.linspace(0, seg.sum(), n)
        cum = np.r_[0, np.cumsum(seg)]
        pts = np.stack([np.interp(s_, cum, P[:, 0]), np.interp(s_, cum, P[:, 1])], 1)
        rc = np.clip((pts[:, ::-1] / self.res).astype(int), 0, np.array(state.shape) - 1)
        occ = state == OCC
        # skip the first few samples: the drone itself may legitimately be close to a wall
        rc = rc[3:]
        r = int(np.ceil(self.cfg.planner.escape_radius / self.res))
        H, W = occ.shape
        for dr in range(-r + 1, r):
            for dc in range(-r + 1, r):
                rr = np.clip(rc[:, 0] + dr, 0, H - 1)
                cc = np.clip(rc[:, 1] + dc, 0, W - 1)
                if occ[rr, cc].any():
                    return True
        return False

    def _prior_weights(self, state):
        """Learned victim prior turned into gain weights around 1: likely cells count more."""
        global _PRIOR
        if self.cfg.prior_source == "oracle" and self._world is None:
            return None
        if self.cfg.prior_source == "oracle":
            from .prior import victim_labels
            p = victim_labels(state.shape, self.res, self._world.victims, 1.5).astype(np.float32) + 0.02
        else:
            if _PRIOR is None:
                from .prior import VictimPrior
                _PRIOR = VictimPrior.load(self.res)
            p = _PRIOR(state)
        # a likely spot stops being interesting once someone has a victim there: otherwise drones
        # keep circling a found person, chasing unknown cells inside the rubble next to them
        known = [rec[1] for rec in self.found.values()] + [tr["xy"] for tr in self.tracks.confirmed()]
        if known:
            from .prior import victim_labels
            p = np.where(victim_labels(state.shape, self.res, np.array(known), 2.0), p.min(), p)
        m = p[self.geofence].mean() if self.geofence is not None else p.mean()
        return np.clip(1 + self.cfg.prior_beta * (p / max(m, 1e-6) - 1), 0.05, None).astype(np.float32)

    def _plan_home(self, t):
        self.next_plan = t + self.cfg.replan_period
        path = plan_to(self.team.fused().state(), self.res, self.pos, self.home, self.cfg.planner, self.geofence,
                       self.visited)
        if path is None:
            path = np.vstack([self.pos, self.home])
        self.follower.set_path(path)

    # --- act ------------------------------------------------------------
    def _carve(self):
        """Space the body occupies right now is certainly free: write that into the map."""
        res, H, W = self.res, *self.map.shape
        r0, c0 = int(self.pos[1] // res), int(self.pos[0] // res)
        if 0 <= r0 < H and 0 <= c0 < W:
            self.visited[r0, c0] = True
        k = int(np.ceil(self.cfg.quad.radius / res))
        for r in range(max(0, r0 - k), min(H, r0 + k + 1)):
            for c in range(max(0, c0 - k), min(W, c0 + k + 1)):
                cx, cy = (c + 0.5) * res, (r + 0.5) * res
                if (cx - self.pos[0]) ** 2 + (cy - self.pos[1]) ** 2 <= self.cfg.quad.radius ** 2:
                    if self.map.lo[r, c] != self.map.L_MIN:
                        self.map.lo[r, c] = self.map.L_MIN
                        self.team.mark_own([r * W + c])

    def _peer_points(self):
        """Teammates' bodies as obstacle points for the braking layer (from their last broadcast).

        Right of way goes to the lower id: a drone only brakes for teammates with a lower id.
        If everyone braked for everyone, two drones meeting in a corridor would both stop forever."""
        pts = []
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        ring = 0.22 * np.stack([np.cos(ang), np.sin(ang)], 1)
        for pid, p in self.peers.items():
            if pid > self.id or self.t - p["t"] > self.cfg.peer_timeout:
                continue
            if p["mode"] not in ("landed", "waiting", "dead") and np.linalg.norm(p["pos"] - self.pos) < 3.0:
                pts.append(p["pos"][None] + ring)
        return np.vstack(pts) if pts else np.zeros((0, 2))

    def act(self, dt, world):
        if not self.alive or self.mode in ("landed", "waiting"):
            return
        obstacles = self.scan_pts
        peers = self._peer_points()
        if len(peers):
            obstacles = np.vstack([obstacles, peers])
        a = self.follower.command(self.pos, self.state.vel, obstacles)
        old = self.true_pos.copy()
        self.state, hit = step_quad(self.state, a, self.cfg.quad, dt, world, self.rng)
        if self.mode in ("explore", "return", "report", "relay"):
            self.avg_speed += 0.002 * (np.linalg.norm(self.state.vel) - self.avg_speed)   # ~25 s window
        if self.cfg.battery.enabled:
            sp = np.linalg.norm(self.state.vel) / self.cfg.quad.max_speed
            self.energy -= dt * (1 + self.cfg.battery.speed_cost * sp * sp)
            if self.energy <= 0:              # pack empty: the drone comes down where it is
                self.alive = False
                self.mode = "dead"
                self.battery_dead = True
        if self.cfg.loc.drift:
            self.est = self.est + self.odom.measure(self.state.vel, dt) * dt
        else:
            self.est = self.state.pos.copy()
        self._carve()
        self.collisions += int(hit)          # sim steps in contact (pressing on a wall counts every step)
        self.crash_events += int(hit and not self._in_contact)   # separate impacts
        self._in_contact = bool(hit)
        if hit:
            self.collision_log.append((round(self.t, 2), old.round(2).tolist()))
        self.distance += float(np.linalg.norm(self.true_pos - old))
        if np.linalg.norm(self.true_pos - self.trail[-1]) > 0.2:
            self.trail.append(self.true_pos.copy())
