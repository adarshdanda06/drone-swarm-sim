"""Episode runner and metrics.

Scoring (all against ground truth, which drones never see):
  coverage        share of the building's reachable free area (world.target) that the team's
                  maps mark free (evaluator's union view of every drone's knowledge)
  searched        share of that area swept by some drone's thermal camera
  base_coverage   what the responders at the entry actually have: the base station's map
  victims_found   seen by any drone;  victims_at_base: reported back to the base
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .agent import Drone, DroneConfig
from .comms import BaseStation, CommsConfig, Radio
from .mapping import OccupancyMap
from .world import WorldConfig, generate_world


@dataclass
class SimConfig:
    n_drones: int = 1
    dt: float = 0.05
    t_max: float = 600.0
    launch_gap: float = 3.0       # drones take off one after another through the entry
    metric_period: float = 1.0
    frame_period: float = 0.5     # snapshot cadence for videos (0 = no frames)
    near_miss: float = 0.45       # drone centers closer than this count as a drone-drone conflict
    seed: int = 0
    comms: CommsConfig = field(default_factory=CommsConfig)
    failures: tuple = ()          # ((drone_id, t_fail), ...) used in milestone 3
    aftershocks: tuple = ()       # times (s) at which new rubble falls (milestone 8)
    aftershock_piles: int = 6
    n_relays: int = 0             # the last n_relays drones hold radio links instead of exploring


@dataclass
class Snapshot:
    t: float
    map_state: np.ndarray         # int8 evaluator's team view
    poses: np.ndarray             # (n, 2)
    modes: list
    paths: list                   # per drone (N, 2) or None
    found: set
    links: list = None            # [(i, j)] working radio links this frame


def team_state(drones):
    """Evaluator's union view: the most confident fused log-odds per cell across drones."""
    lo = np.stack([d.team.fused().lo for d in drones])
    pick = np.take_along_axis(lo, np.abs(lo).argmax(0)[None], 0)[0]
    m = OccupancyMap(lo.shape[1:], drones[0].res)
    m.lo = pick
    return m


def _report_metrics(drones, base, world):
    """Victim reports built without ground-truth ids: precision and recall at the base and team-wide."""
    from .tracks import TrackSet, score_reports
    team = TrackSet(drones[0].tracks.cfg, -1)
    for d in drones:
        team.merge_from(d.tracks, 0.0)
    tb, tt = score_reports(base.tracks.confirmed(), world), score_reports(team.confirmed(), world)
    conf = [tr["t_confirm"] for tr in base.tracks.confirmed()]
    return {"reports_recall": round(tt["recall"], 3), "reports_precision": round(tt["precision"], 3),
            "base_reports_recall": round(tb["recall"], 3), "base_reports_precision": round(tb["precision"], 3),
            "base_false_reports": tb["fp"]}


def _seen_stale(drones, new_solid, shock_t, team):
    obs = np.zeros(new_solid.shape, bool)
    for d in drones:
        obs |= d.team.seen[d.id] >= shock_t
    return {"stale_seen": int((new_solid & obs & team.free()).sum()), "rubble_seen": int((new_solid & obs).sum())}


def _nth_time(found, n_total, frac):
    """Time by which `frac` of all victims had been found (None if never)."""
    k = int(np.ceil(frac * n_total))
    ts = sorted(found.values())
    return round(float(ts[k - 1]), 2) if k and len(ts) >= k else None


def run_episode(world_cfg: WorldConfig, sim_cfg: SimConfig, drone_cfg: DroneConfig = None,
                world=None, record=False, progress=False, hook=None):
    """hook(t, drones, world), if given, is called once per metric period (for data collection)."""
    drone_cfg = drone_cfg or DroneConfig()
    world = world or generate_world(world_cfg)
    n = sim_cfg.n_drones
    base_xy = world.starts[0] - np.array([1.2, 0.0])          # just outside the entry
    n_exp = n - sim_cfg.n_relays
    drones = [Drone(i, world.starts[i % len(world.starts)], world.shape, world.res, drone_cfg,
                    np.random.default_rng([sim_cfg.seed, i]), geofence=world.footprint,
                    n_layers=n + 1, active_at=i * sim_cfg.launch_gap,
                    role="explore" if i < n_exp else "relay", relay_rank=max(0, i - n_exp), base_xy=base_xy)
              for i in range(n)]
    base = BaseStation(n, n + 1, base_xy, world.shape, world.res, fusion=drone_cfg.fusion,
                       window=drone_cfg.fusion_window)
    shocks = sorted(sim_cfg.aftershocks)
    shock_rng = np.random.default_rng([sim_cfg.seed, 555])
    new_solid = np.zeros(world.shape, bool)       # surface cells of aftershock rubble (what lidar can see)
    shock_log = []
    shock_t = np.full(world.shape, np.inf, np.float32)   # when each such cell became solid
    radio = Radio(sim_cfg.comms, np.random.default_rng([sim_cfg.seed, 999]))
    fail_at = dict(sim_cfg.failures)
    target = world.target
    n_target = int(target.sum())
    series, frames = [], []
    t, next_metric, next_frame = 0.0, 0.0, 0.0
    wall0 = time.time()
    plan_time = 0.0
    conflicts = 0
    while t <= sim_cfg.t_max:
        for d in drones:
            if d.alive and d.id in fail_at and t >= fail_at[d.id]:
                d.alive = False
                d.mode = "dead"
        if shocks and t >= shocks[0]:
            shocks.pop(0)
            fresh = world.aftershock(shock_rng, [d.true_pos for d in drones if d.alive],
                                     n_piles=sim_cfg.aftershock_piles)
            # count only the outer surface: lidar can never see inside a pile, and nothing
            # can fly there, so a "free" interior on the map is harmless
            from scipy import ndimage as _nd
            surf = fresh & _nd.binary_dilation(~world.occ) & _nd.binary_dilation(world.reachable, iterations=3)
            new_solid |= surf
            shock_t[surf] = t
            shock_log.append({"t": round(t, 2), "cells": int(fresh.sum())})
        for d in drones:
            d.sense(t, world)
        radio.step(t, world, drones + [base])
        for d in drones:
            p0 = time.time()
            d.think(t)
            plan_time += time.time() - p0
        for d in drones:
            d.act(sim_cfg.dt, world)
        flying = [d for d in drones if d.alive and d.mode in ("explore", "return", "report", "relay")]
        for i in range(len(flying)):
            for j in range(i + 1, len(flying)):
                if np.linalg.norm(flying[i].true_pos - flying[j].true_pos) < sim_cfg.near_miss:
                    conflicts += 1
        found_any = {}
        for d in drones:
            for v, (tv, _) in d.found.items():
                if v not in found_any or tv < found_any[v]:
                    found_any[v] = tv
        want_frame = record and sim_cfg.frame_period and t >= next_frame
        if t >= next_metric or want_frame:
            team = team_state(drones)
            if t >= next_metric:
                next_metric += sim_cfg.metric_period
                if hook is not None:
                    hook(t, drones, world)
                cov = float((team.free() & target).sum()) / n_target
                swept = np.logical_or.reduce([d.searched for d in drones])
                srch = float((swept & target).sum()) / n_target
                bcov = float((base.team.fused().free() & target).sum()) / n_target
                series.append({"t": round(t, 2), "coverage": round(cov, 4), "searched": round(srch, 4),
                               "base_coverage": round(bcov, 4),
                               "victims": len(found_any), "victims_at_base": len(base.found_at_base),
                               "collisions": sum(d.collisions for d in drones),
                               # aftershock rubble the team map still calls free (stale map)
                               "stale_free": int((new_solid & team.free()).sum()) if new_solid.any() else 0,
                               # ...of which some drone's lidar has seen since it fell: the team had
                               # the evidence and the merged map still ignores it
                               **(_seen_stale(drones, new_solid, shock_t, team) if new_solid.any() else
                                  {"stale_seen": 0, "rubble_seen": 0}),
                               "distance": round(sum(d.distance for d in drones), 2),
                               "bytes": radio.bytes, "links": radio.link_log[-1] if radio.link_log else 0,
                               "modes": [d.mode for d in drones]})
                if progress and int(t) % 30 == 0:
                    print(f"t={t:5.0f}s cov={cov:.2f} base={bcov:.2f} victims={len(found_any)} "
                          f"at_base={len(base.found_at_base)} modes={[d.mode for d in drones]}", flush=True)
            if want_frame:
                next_frame += sim_cfg.frame_period
                nodes = drones + [base]
                links = []
                if sim_cfg.comms.model == "radio":
                    from .comms import link_loss
                    for i in range(len(nodes)):
                        for j in range(i + 1, len(nodes)):
                            if nodes[i].alive and nodes[j].alive and \
                                    link_loss(sim_cfg.comms, world, getattr(nodes[i], "true_pos", nodes[i].pos),
                                              getattr(nodes[j], "true_pos", nodes[j].pos)) <= sim_cfg.comms.budget_dB:
                                links.append((i, j))
                frames.append(Snapshot(t, team.state(), np.array([d.true_pos for d in drones] + [base.pos]),
                                       [d.mode for d in drones],
                                       [None if d.follower.path is None else d.follower.path.copy()
                                        for d in drones],
                                       set(found_any), links))
        if all(d.mode in ("landed", "dead") for d in drones):
            break
        t += sim_cfg.dt

    def t_at(key, level):
        for row in series:
            if row[key] >= level:
                return row["t"]
        return None

    found_any = {}
    for d in drones:
        for v, (tv, _) in d.found.items():
            found_any[v] = min(tv, found_any.get(v, np.inf))
    nv = int(len(world.victims))
    metrics = {
        "n_drones": n,
        "comms": sim_cfg.comms.model,
        "sim_time": round(t, 2),
        "final_coverage": series[-1]["coverage"],
        "final_searched": series[-1]["searched"],
        "final_base_coverage": series[-1]["base_coverage"],
        "t_cov50": t_at("coverage", 0.5), "t_cov90": t_at("coverage", 0.9), "t_cov95": t_at("coverage", 0.95),
        "t_base90": t_at("base_coverage", 0.9),
        "victims_total": nv,
        "victims_found": len(found_any),
        "victims_at_base": len(base.found_at_base),
        "victim_times": {int(k): round(v, 2) for k, v in sorted(found_any.items())},
        "t_vic50": _nth_time(found_any, nv, 0.5), "t_vic75": _nth_time(found_any, nv, 0.75),
        "t_all_victims": round(max(found_any.values()), 2) if len(found_any) == nv else None,
        "t_all_at_base": round(max(base.found_at_base.values()), 2) if len(base.found_at_base) == nv else None,
        "collisions": sum(d.collisions for d in drones),
        "crash_events": sum(d.crash_events for d in drones),
        "drone_conflict_steps": conflicts,
        "distance_m": round(sum(d.distance for d in drones), 2),
        "all_landed": all(d.mode in ("landed", "dead") for d in drones),
        "radio_kB": round(radio.bytes / 1024, 1),
        "report_trips": sum(d.n_report_trips for d in drones),
        **_report_metrics(drones, base, world),
        # map blocks the responders still hold an old version of at the end (0 = fully synced)
        "base_stale_blocks": int(sum((base.team.version[d.id] < d.team.version[d.id]).sum() for d in drones)),
        "battery_returns": sum(d.n_battery_returns for d in drones),
        "relaunches": sum(d.n_relaunches for d in drones),
        "battery_deaths": sum(d.battery_dead for d in drones),
        "pose_err_mean": round(float(np.mean([e for d in drones for _, e in d.pose_err])), 3) if any(d.pose_err for d in drones) else 0.0,
        "pose_err_max": round(float(np.max([e for d in drones for _, e in d.pose_err])), 3) if any(d.pose_err for d in drones) else 0.0,
        "map_false_occ": round(float((team_state(drones).occupied() & ~world.occ & world.footprint).sum())
                               / max(1, int((team_state(drones).occupied() & world.footprint).sum())), 4),
        "victim_loc_err": round(float(np.mean([np.linalg.norm(rec[1] - world.victims[v])
                                               for d in drones for v, rec in d.found.items()])), 3) if found_any else None,
        "mean_links": round(float(np.mean(radio.link_log)), 2) if radio.link_log else 0.0,
        "n_failed": sum(not d.alive for d in drones),
        "aftershocks": shock_log,
        "stale_free_final": series[-1].get("stale_free", 0),
        "stale_free_peak": max(r.get("stale_free", 0) for r in series),
        "stale_seen_final": series[-1].get("stale_seen", 0),
        "rubble_seen_final": series[-1].get("rubble_seen", 0),
        "victim_delivery_delay": round(float(np.mean([base.found_at_base[v] - found_any[v]
                                                       for v in base.found_at_base])), 1) if base.found_at_base else None,
        "n_plans": sum(d.n_plans for d in drones),
        "path_blocked_replans": sum(d.n_path_blocked for d in drones),
        "wall_time_s": round(time.time() - wall0, 2),
        "plan_time_s": round(plan_time, 2),
    }
    return {"metrics": metrics, "series": series, "frames": frames, "world": world,
            "drones": drones, "base": base}
