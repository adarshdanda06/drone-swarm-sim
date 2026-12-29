"""Episode runner and metrics.

Coverage = share of the building's reachable free area (world.target) that the team's
maps mark as free. Victims count as found once any drone's thermal camera saw them.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .agent import Drone, DroneConfig
from .mapping import OccupancyMap
from .world import WorldConfig, generate_world


@dataclass
class SimConfig:
    n_drones: int = 1
    dt: float = 0.05
    t_max: float = 600.0
    metric_period: float = 1.0
    frame_period: float = 0.5     # snapshot cadence for videos (0 = no frames)
    seed: int = 0


@dataclass
class Snapshot:
    t: float
    map_state: np.ndarray         # int8 team map (for one drone: its own map)
    poses: np.ndarray             # (n, 2)
    modes: list
    paths: list                   # per drone (N, 2) or None
    found: set


def team_state(drones):
    """Union view for metrics only: the most confident log-odds per cell across drones.
    (Real map sharing between drones is milestone 2; this is just the evaluator's view.)"""
    lo = np.stack([d.map.lo for d in drones])
    pick = np.take_along_axis(lo, np.abs(lo).argmax(0)[None], 0)[0]
    m = OccupancyMap(lo.shape[1:], drones[0].res)
    m.lo = pick
    return m


def run_episode(world_cfg: WorldConfig, sim_cfg: SimConfig, drone_cfg: DroneConfig = None,
                world=None, record=False, progress=False):
    drone_cfg = drone_cfg or DroneConfig()
    world = world or generate_world(world_cfg)
    rng = np.random.default_rng(sim_cfg.seed)
    drones = [Drone(i, world.starts[i % len(world.starts)], world.shape, world.res, drone_cfg,
                    np.random.default_rng([sim_cfg.seed, i]), geofence=world.footprint)
              for i in range(sim_cfg.n_drones)]
    target = world.target
    n_target = int(target.sum())
    series, frames = [], []
    first_found = {}
    t, next_metric, next_frame = 0.0, 0.0, 0.0
    wall0 = time.time()
    plan_time = 0.0
    while t <= sim_cfg.t_max:
        for d in drones:
            d.sense(t, world)
        for d in drones:
            claims = [o.goal_xy for o in drones if o is not d and o.goal_xy is not None]
            p0 = time.time()
            d.think(t, claims=claims)
            plan_time += time.time() - p0
        for d in drones:
            d.act(sim_cfg.dt, world)
        for d in drones:
            for v, (tv, _) in d.found.items():
                if v not in first_found or tv < first_found[v]:
                    first_found[v] = tv
        if t >= next_metric or (record and sim_cfg.frame_period and t >= next_frame):
            team = team_state(drones)
            if t >= next_metric:
                next_metric += sim_cfg.metric_period
                cov = float((team.free() & target).sum()) / n_target
                series.append({"t": round(t, 2), "coverage": round(cov, 4),
                               "victims": len(first_found),
                               "collisions": sum(d.collisions for d in drones),
                               "distance": round(sum(d.distance for d in drones), 2),
                               "modes": [d.mode for d in drones]})
                if progress and int(t) % 30 == 0:
                    print(f"t={t:5.0f}s coverage={cov:.2f} victims={len(first_found)} "
                          f"modes={[d.mode for d in drones]}", flush=True)
            if record and sim_cfg.frame_period and t >= next_frame:
                next_frame += sim_cfg.frame_period
                frames.append(Snapshot(t, team.state(), np.array([d.pos for d in drones]),
                                       [d.mode for d in drones],
                                       [None if d.follower.path is None else d.follower.path.copy()
                                        for d in drones],
                                       set(first_found)))
        if all(d.mode == "landed" for d in drones):
            break
        t += sim_cfg.dt

    def t_at(level):
        for row in series:
            if row["coverage"] >= level:
                return row["t"]
        return None

    metrics = {
        "n_drones": sim_cfg.n_drones,
        "sim_time": round(t, 2),
        "final_coverage": series[-1]["coverage"],
        "t_cov50": t_at(0.5), "t_cov90": t_at(0.9), "t_cov95": t_at(0.95),
        "victims_total": int(len(world.victims)),
        "victims_found": len(first_found),
        "victim_times": {int(k): round(v, 2) for k, v in sorted(first_found.items())},
        "t_all_victims": round(max(first_found.values()), 2) if len(first_found) == len(world.victims) else None,
        "collisions": sum(d.collisions for d in drones),
        "distance_m": round(sum(d.distance for d in drones), 2),
        "all_landed": all(d.mode == "landed" for d in drones),
        "n_plans": sum(d.n_plans for d in drones),
        "wall_time_s": round(time.time() - wall0, 2),
        "plan_time_s": round(plan_time, 2),
    }
    return {"metrics": metrics, "series": series, "frames": frames, "world": world, "drones": drones}
