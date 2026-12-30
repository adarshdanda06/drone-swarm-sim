"""Fast checks for the building blocks. Run: python -m pytest -q tests"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarmsim.world import WorldConfig, generate_world
from swarmsim.sensors import march, LidarConfig, lidar_scan
from swarmsim.mapping import OccupancyMap, FREE, OCC, UNKNOWN
from swarmsim.planning import PlannerConfig, plan_to, plan_exploration
from swarmsim.dynamics import QuadConfig, QuadState, step_quad, body_hits


class Box:
    """A 10 m x 10 m room, walls 0.4 m thick, nothing inside."""
    def __init__(self, res=0.2):
        n = int(10 / res)
        self.occ = np.zeros((n, n), bool)
        self.occ[:2], self.occ[-2:], self.occ[:, :2], self.occ[:, -2:] = True, True, True, True
        self.res = res
        self.victims = np.zeros((0, 2))


def test_world_is_reproducible_and_connected():
    a = generate_world(WorldConfig(seed=3))
    b = generate_world(WorldConfig(seed=3))
    assert (a.occ == b.occ).all() and np.allclose(a.victims, b.victims)
    assert a.reachable.sum() > 0.3 * a.footprint.sum()
    for v in a.victims:                      # every victim sits in coverage-target space
        r, c = int(v[1] / a.res), int(v[0] / a.res)
        assert a.target[r, c] and not a.occ[r, c]


def test_lidar_measures_wall_distance():
    w = Box()
    r, hit = march(w.occ, w.res, np.array([5.0, 5.0]), np.array([0.0, np.pi / 2]), 6.0)
    assert hit.all()
    assert np.allclose(r, 4.6, atol=0.11)   # inner wall face at 9.6 m


def test_lidar_misses_beyond_range():
    w = Box()
    r, hit = march(w.occ, w.res, np.array([5.0, 5.0]), np.array([0.0]), 3.0)
    assert not hit[0] and r[0] == 3.0


def test_mapping_marks_free_and_walls():
    w = Box()
    m = OccupancyMap(w.occ.shape, w.res)
    rng = np.random.default_rng(0)
    for _ in range(5):
        a, r, h = lidar_scan(w, np.array([5.0, 5.0]), LidarConfig(dropout=0.0), rng)
        m.integrate_scan(np.array([5.0, 5.0]), a, r, h)
    s = m.state()
    assert s[25, 25] == FREE                  # the drone's own cell
    assert s[25, 48] == OCC                   # east wall, inner face
    inner = s[3:-3, 3:-3]
    assert (inner == FREE).mean() > 0.9


def test_plan_to_goes_around_a_wall():
    w = Box()
    w.occ[:35, 24:26] = True                 # wall from the bottom up to y = 7 m
    st = np.where(w.occ, OCC, FREE).astype(np.int8)
    path = plan_to(st, w.res, np.array([2.5, 2.5]), np.array([7.5, 2.5]), PlannerConfig())
    assert path is not None
    assert path[:, 1].max() > 7.0            # had to go over the top of the wall
    for p in path:                           # waypoints keep the safety distance
        assert not body_hits(w, p, 0.3)


def test_exploration_returns_none_when_everything_is_known():
    w = Box()
    st = np.where(w.occ, OCC, FREE).astype(np.int8)
    assert plan_exploration(st, w.res, np.array([5.0, 5.0]), PlannerConfig()) is None


def test_quad_respects_limits_and_stops_on_contact():
    w = Box()
    cfg = QuadConfig(gust_std=0.0)
    s = QuadState(np.array([5.0, 5.0]), np.zeros(2), np.zeros(2))
    rng = np.random.default_rng(0)
    hit_any = False
    for _ in range(200):                     # full thrust east for 10 s
        s, hit = step_quad(s, np.array([10.0, 0.0]), cfg, 0.05, w, rng)
        assert np.linalg.norm(s.vel) <= cfg.max_speed + 1e-9
        hit_any |= hit
        assert not body_hits(w, s.pos, cfg.radius)   # never ends a step inside a wall
    assert hit_any
