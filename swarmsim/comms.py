"""Radio between drones and the responders' base station at the entry.

Every `period` seconds, every pair of nodes that can hear each other runs an anti-entropy
sync (see teammap.py) and swaps small status messages: position, current goal, victims seen.

Link models
  perfect   everyone always hears everyone (milestone 2 upper bound)
  none      no radio at all; a drone only unloads its data when it lands at the base
  radio     log-distance path loss plus a fixed loss for every wall the line crosses.
            Concrete rubble eats radio, which is the whole problem in real collapse sites.
              loss_dB = L0 + 10 * n * log10(d) + wall_dB * walls_crossed
            The link works if loss <= budget_dB. Near the edge packets get dropped:
              p_drop = clip((loss - (budget - fade_dB)) / fade_dB, 0, 1)
"""
from dataclasses import dataclass

import numpy as np

from .teammap import sync_pair


@dataclass
class CommsConfig:
    model: str = "perfect"        # perfect | none | radio
    period: float = 0.5
    L0: float = 40.0              # dB at 1 m
    exponent: float = 2.2
    wall_dB: float = 12.0
    budget_dB: float = 80.0
    fade_dB: float = 6.0
    base_range: float = 1.5       # "none" model: unload when this close to the base


def walls_crossed(world, a, b):
    """Count solid runs along the straight line a->b (a 2-cell wall counts once)."""
    d = np.linalg.norm(b - a)
    n = max(2, int(d / (world.res * 0.5)))
    pts = a[None] + np.linspace(0, 1, n)[:, None] * (b - a)[None]
    r = np.clip((pts[:, 1] / world.res).astype(int), 0, world.occ.shape[0] - 1)
    c = np.clip((pts[:, 0] / world.res).astype(int), 0, world.occ.shape[1] - 1)
    solid = world.occ[r, c].astype(np.int8)
    return int(((solid[1:] - solid[:-1]) == 1).sum() + solid[0])


def link_loss(cfg: CommsConfig, world, a, b):
    d = max(1.0, float(np.linalg.norm(b - a)))
    return cfg.L0 + 10 * cfg.exponent * np.log10(d) + cfg.wall_dB * walls_crossed(world, a, b)


class Radio:
    def __init__(self, cfg: CommsConfig, rng):
        self.cfg = cfg
        self.rng = rng
        self.next_t = 0.0
        self.bytes = 0
        self.link_log = []        # per round: number of working links
        self.known = {}           # (i, j) -> i's record of j's version table

    def link_ok(self, world, a, b):
        c = self.cfg
        if c.model == "perfect":
            return True
        if c.model == "none":
            return False
        loss = link_loss(c, world, a, b)
        if loss > c.budget_dB:
            return False
        p_drop = np.clip((loss - (c.budget_dB - c.fade_dB)) / c.fade_dB, 0, 1)
        return self.rng.random() >= p_drop

    def step(self, t, world, nodes):
        """nodes: objects with .pos, .team, .alive, and .receive_status(other, t)."""
        if t + 1e-9 < self.next_t:
            return
        self.next_t = t + self.cfg.period
        live = [n for n in nodes if n.alive]
        links = 0
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a, b = live[i], live[j]
                pa, pb = getattr(a, "true_pos", a.pos), getattr(b, "true_pos", b.pos)   # physics uses truth
                ok = self.link_ok(world, pa, pb)
                if not ok and self.cfg.model == "none":
                    # data mule: only when physically back at the base
                    if (a.is_base or b.is_base) and np.linalg.norm(pa - pb) < self.cfg.base_range:
                        ok = True
                if not ok:
                    continue
                links += 1
                kab, kba = self.known.get((a.id, b.id)), self.known.get((b.id, a.id))
                nbytes, kab, kba = sync_pair(a.team, b.team, kab, kba)
                self.known[(a.id, b.id)], self.known[(b.id, a.id)] = kab, kba
                self.bytes += nbytes
                a.receive_status(b, t)
                b.receive_status(a, t)
                self.bytes += 2 * 64
        self.link_log.append(links)


class BaseStation:
    """The responders' laptop at the entry. It never scans; it just collects."""
    is_base = True
    alive = True

    def __init__(self, idx, n_layers, pos, shape, res, fusion="sum", window=10.0):
        from .teammap import TeamMap
        self.id = idx
        self.pos = np.asarray(pos, float)
        self.team = TeamMap(idx, n_layers, None, shape=shape, res=res, fusion=fusion, window=window)
        self.found = {}           # victim -> (t first seen by a drone, xy)
        self.found_at_base = {}   # victim -> t the base learned about it
        self.peers = {}
        from .tracks import TrackConfig, TrackSet
        self.tracks = TrackSet(TrackConfig(), idx)

    def receive_status(self, other, t):
        self.tracks.merge_from(other.tracks, t)
        for pid, rec in other.peers.items():
            if pid not in self.peers or rec["t"] > self.peers[pid]["t"]:
                self.peers[pid] = dict(rec)
        self.peers[other.id] = {"t": t, "pos": other.pos.copy(), "goal": getattr(other, "goal_xy", None),
                                "mode": getattr(other, "mode", None), "role": getattr(other, "role", None),
                                "rank": getattr(other, "relay_rank", 0)}
        for v, rec in other.found.items():
            if v not in self.found_at_base:
                self.found_at_base[v] = t
            if v not in self.found or rec[0] < self.found[v][0]:
                self.found[v] = rec
