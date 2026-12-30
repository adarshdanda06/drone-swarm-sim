"""Aftershocks, the time-aware map merge and the victim prior.  python -m pytest -q tests"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarmsim.mapping import OccupancyMap, FREE, OCC
from swarmsim.teammap import TeamMap, sync_pair
from swarmsim.world import WorldConfig, generate_world
from swarmsim import prior as P


def _team(n, fusion):
    maps = [OccupancyMap((20, 20), 0.2) for _ in range(n)]
    return [TeamMap(i, n, maps[i], fusion=fusion, window=10.0) for i in range(n)]


def _observe(t, k, cell, lo, when):
    t[k].lo[k][cell] = lo
    flat = [np.ravel_multi_index(cell, t[k].shape)]
    t[k].touch(flat, when)
    t[k].mark_own(flat)


def _sync_all(T):
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            sync_pair(T[i], T[j])


def test_new_rubble_beats_old_free_evidence_only_with_recent_fusion():
    cell = (5, 5)
    for fusion, want in (("sum", FREE), ("recent", OCC)):
        T = _team(4, fusion)
        for k in range(3):
            _observe(T, k, cell, -4.0, when=10.0)       # three drones saw it free early on
        _observe(T, 3, cell, 4.0, when=200.0)           # after the aftershock, one sees rubble
        _sync_all(T)
        assert T[0].fused().state()[cell] == want, fusion


def test_one_weak_glimpse_does_not_erase_a_free_cell():
    cell = (7, 3)
    T = _team(3, "recent")
    for k in range(2):
        _observe(T, k, cell, -4.0, when=10.0)
    _observe(T, 2, cell, 1.2, when=200.0)               # a single noisy hit
    _sync_all(T)
    assert T[0].fused().state()[cell] == FREE


def test_aftershock_adds_rubble_away_from_drones_and_victims():
    w = generate_world(WorldConfig(seed=3))
    drone = w.starts[0] + np.array([4.0, 0.0])
    occ0, target0 = w.occ.copy(), w.target.sum()
    fresh = w.aftershock(np.random.default_rng(0), [drone], n_piles=8)
    assert fresh.sum() > 0 and not (fresh & occ0).any()
    H, W = w.occ.shape
    yy, xx = np.mgrid[:H, :W]
    xy = np.stack([(xx + 0.5) * w.res, (yy + 0.5) * w.res], -1)
    assert np.linalg.norm(xy[fresh] - drone, axis=1).min() > 1.2
    for v in w.victims:
        assert np.linalg.norm(xy[fresh] - v, axis=1).min() > 0.8
    assert w.target.sum() < target0


def test_prior_features_and_auc():
    state = np.full((30, 30), FREE, np.int8)
    state[10:13, 10:13] = OCC
    F = P.features(state, 0.2)
    assert F.shape == (30, 30, len(P.FEATURE_NAMES)) and np.isfinite(F).all()
    y = np.array([0, 0, 1, 1], bool)
    assert P.auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert P.auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
