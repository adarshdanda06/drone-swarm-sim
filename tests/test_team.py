"""Map sharing and radio checks.  python -m pytest -q tests"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarmsim.mapping import OccupancyMap
from swarmsim.teammap import TeamMap, sync_pair
from swarmsim.comms import CommsConfig, walls_crossed, link_loss


def team(n, shape=(40, 40)):
    maps = [OccupancyMap(shape, 0.2) for _ in range(n)]
    return maps, [TeamMap(i, n, maps[i]) for i in range(n)]


def write(m, tm, rc, value):
    m.lo[rc] = value
    tm.mark_own([rc[0] * m.shape[1] + rc[1]])


def test_sync_copies_only_new_blocks_and_is_idempotent():
    maps, T = team(2)
    write(maps[0], T[0], (5, 5), -2.0)
    b1, kab, kba = sync_pair(T[0], T[1])
    assert T[1].lo[0][5, 5] == -2.0 and T[1].fused().lo[5, 5] == -2.0
    b2, kab, kba = sync_pair(T[0], T[1], kab, kba)      # nothing changed: only bookkeeping
    assert b2 < b1 and b2 < 100


def test_gossip_through_a_relay():
    maps, T = team(3)
    write(maps[0], T[0], (30, 30), 3.0)
    sync_pair(T[0], T[1])                                # 0 and 2 never meet
    sync_pair(T[1], T[2])
    assert T[2].lo[0][30, 30] == 3.0                     # drone 0's data reached drone 2
    write(maps[2], T[2], (1, 1), -1.0)
    sync_pair(T[2], T[1]); sync_pair(T[1], T[0])
    assert T[0].fused().lo[1, 1] == -1.0


def test_old_data_never_overwrites_new():
    maps, T = team(3)
    write(maps[0], T[0], (2, 2), -1.0)
    sync_pair(T[0], T[1])                                # 1 holds the old version
    write(maps[0], T[0], (2, 2), -3.0)
    sync_pair(T[0], T[2])                                # 2 holds the new version
    sync_pair(T[1], T[2])                                # 1 must not push its stale copy onto 2
    assert T[2].lo[0][2, 2] == -3.0 and T[1].lo[0][2, 2] == -3.0


class Wall:
    res = 0.2
    def __init__(self):
        self.occ = np.zeros((50, 50), bool)
        self.occ[:, 20:22] = True
        self.occ[:, 30:32] = True


def test_walls_cut_the_link_budget():
    w = Wall()
    a, b, c = np.array([1.0, 5.0]), np.array([5.0, 5.0]), np.array([9.0, 5.0])
    assert walls_crossed(w, a, b) == 1 and walls_crossed(w, a, c) == 2
    cfg = CommsConfig(model="radio")
    assert link_loss(cfg, w, a, c) - link_loss(cfg, w, b, c) > cfg.wall_dB - 1
