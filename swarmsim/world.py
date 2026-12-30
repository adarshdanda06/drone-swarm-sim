"""Collapsed-building generator.

Grid convention used everywhere: a cell is (row, col) = (y / res, x / res).
World coordinates are meters, x to the right, y up the rows.

Steps:
  1. Outer building walls with an entry gap on the left side.
  2. Split the floor into rooms with a binary space partition, one doorway per wall.
  3. "Collapse": knock holes in some walls, drop rubble piles, block some doorways,
     scatter small debris.
  4. Keep only what a drone can reach from the entry, and hide victims near rubble.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class WorldConfig:
    width: float = 40.0          # meters
    height: float = 30.0
    res: float = 0.2             # meters per cell
    margin: float = 2.0          # open ground around the building
    min_room: float = 4.0        # BSP stops splitting below this
    max_room: float = 9.0
    door_width: float = 1.4
    collapse: float = 0.5        # 0 = intact, 1 = badly collapsed
    n_victims: int = 8
    n_decoys: int = 4            # warm objects that fool a thermal camera (hot pipes, embers, engines)
    n_starts: int = 6
    min_reachable: float = 0.35  # reject worlds where less of the floor than this is reachable
    clearance: float = 0.4       # reachability: gaps narrower than ~0.8 m count as blocked (conservative,
                                 # leaves room for map noise; the planner itself needs ~0.6 m)
    seed: int = 0


@dataclass
class World:
    cfg: WorldConfig
    occ: np.ndarray              # bool [H, W], True = solid
    victims: np.ndarray          # (N, 2) meters
    starts: np.ndarray           # (K, 2) meters, take-off spots just inside the entry
    reachable: np.ndarray        # bool [H, W], centers a drone of `clearance` radius can reach
    target: np.ndarray           # bool [H, W], free area that counts toward coverage
    decoys: np.ndarray = field(repr=False, default=None)     # (M, 2) meters, warm non-victims
    footprint: np.ndarray = field(repr=False, default=None)  # bool [H, W], building outline incl. walls.
                                 # Drones get this as prior knowledge (responders know the address),
                                 # and use it as a geofence so they search inside, not the parking lot.
    rubble: np.ndarray = field(repr=False, default=None)  # bool [H, W], collapse debris only

    @property
    def res(self):
        return self.cfg.res

    def aftershock(self, rng, avoid_xy=(), n_piles=6, pile_radius=(0.5, 1.0)):
        """Drop new rubble piles mid-mission. Piles land in open, reachable space (often right in
        corridors and doorways the drones already mapped) but never within 1.2 m of a drone, 0.8 m
        of a victim, or near the entry. Reachability and the coverage target are recomputed.
        Returns a bool grid of the cells that became solid."""
        res = self.res
        before = self.occ.copy()
        H, W = self.occ.shape
        yy, xx = np.mgrid[:H, :W]
        ok = self.reachable & ~self.occ
        for p, r in [(q, 1.2) for q in avoid_xy] + [(v, 0.8) for v in self.victims] + [(self.starts[0], 3.0)]:
            ok &= np.hypot((xx + 0.5) * res - p[0], (yy + 0.5) * res - p[1]) > r + pile_radius[1]
        cand = np.argwhere(ok)
        if len(cand) == 0:
            return np.zeros_like(self.occ)
        for _ in range(n_piles):
            c = cand[rng.integers(len(cand))]
            k = _disk(rng.uniform(*pile_radius) / res)
            _stamp(self.occ, tuple(c), k)
            _stamp(self.rubble, tuple(c), k)
        self.occ &= self.footprint
        self.occ |= before
        # what can still be reached from the entry, by a drone of the configured clearance
        clear_cells = self.cfg.clearance / res
        safe = ndimage.distance_transform_edt(~self.occ) > clear_cells
        lab, _ = ndimage.label(safe, structure=np.ones((3, 3)))
        sr = tuple((self.starts[0][::-1] / res).astype(int))
        if lab[sr]:
            self.reachable = (lab == lab[sr]) & self.reachable
        near = ndimage.binary_dilation(self.reachable, structure=_disk(1.0 / res))
        self.target = near & ~self.occ & self.target
        return self.occ & ~before

    @property
    def shape(self):
        return self.occ.shape

    def to_cell(self, xy):
        xy = np.asarray(xy, dtype=float)
        rc = np.floor(xy[..., ::-1] / self.res).astype(int)
        return rc

    def to_xy(self, rc):
        rc = np.asarray(rc, dtype=float)
        return (rc[..., ::-1] + 0.5) * self.res


def _bsp_rooms(rng, x0, y0, x1, y1, min_room, max_room, out):
    """Recursively split a rectangle (cells) into rooms. Records split walls in `out`."""
    w, h = x1 - x0, y1 - y0
    can_v = w >= 2 * min_room
    can_h = h >= 2 * min_room
    if (w <= max_room and h <= max_room and rng.random() < 0.6) or not (can_v or can_h):
        return
    vertical = can_v and (not can_h or w > h or (w == h and rng.random() < 0.5))
    if vertical:
        s = int(rng.integers(x0 + min_room, x1 - min_room + 1))
        out.append(("v", s, y0, y1))
        _bsp_rooms(rng, x0, y0, s, y1, min_room, max_room, out)
        _bsp_rooms(rng, s, y0, x1, y1, min_room, max_room, out)
    else:
        s = int(rng.integers(y0 + min_room, y1 - min_room + 1))
        out.append(("h", s, x0, x1))
        _bsp_rooms(rng, x0, y0, x1, s, min_room, max_room, out)
        _bsp_rooms(rng, x0, s, x1, y1, min_room, max_room, out)


def _disk(radius_cells):
    r = int(np.ceil(radius_cells))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= radius_cells ** 2


def _stamp(mask, rc, kernel, value=True):
    """Write a small boolean kernel into mask centered at rc (clipped at the borders)."""
    H, W = mask.shape
    k = kernel.shape[0] // 2
    r, c = rc
    r0, r1 = max(0, r - k), min(H, r + k + 1)
    c0, c1 = max(0, c - k), min(W, c + k + 1)
    sub = kernel[r0 - (r - k): r1 - (r - k), c0 - (c - k): c1 - (c - k)]
    mask[r0:r1, c0:c1][sub] = value


def generate_world(cfg: WorldConfig = WorldConfig(), max_tries: int = 20) -> World:
    for attempt in range(max_tries):
        world = _try_generate(cfg, np.random.default_rng([cfg.seed, attempt]))
        if world is not None:
            return world
    raise RuntimeError("could not generate a connected world; lower collapse")


def _try_generate(cfg, rng):
    res = cfg.res
    H, W = int(round(cfg.height / res)), int(round(cfg.width / res))
    occ = np.zeros((H, W), dtype=bool)
    m = int(round(cfg.margin / res))
    t = 2                                    # wall thickness in cells (0.4 m)
    bx0, by0, bx1, by1 = m, m, W - m, H - m  # building outline
    door = int(round(cfg.door_width / res))

    # 1. outer walls
    occ[by0:by0 + t, bx0:bx1] = True
    occ[by1 - t:by1, bx0:bx1] = True
    occ[by0:by1, bx0:bx0 + t] = True
    occ[by0:by1, bx1 - t:bx1] = True
    entry_r = int(rng.integers(by0 + 3 * door, by1 - 3 * door))
    occ[entry_r - door:entry_r + door, bx0:bx0 + t] = False   # wide entry gap

    # 2. rooms
    walls = []
    _bsp_rooms(rng, bx0 + t, by0 + t, bx1 - t, by1 - t,
               int(cfg.min_room / res), int(cfg.max_room / res), walls)
    doors = []
    for kind, s, a, b in walls:
        if kind == "v":
            occ[a:b, s:s + t] = True
        else:
            occ[s:s + t, a:b] = True
    def door_clear(kind, s, d):
        # a doorway is useless if a perpendicular wall lands in it: check a strip on both sides
        if kind == "v":
            return not occ[d - 2:d + door + 2, s - 3:s + t + 3].sum() > (door + 4) * t
        return not occ[s - 3:s + t + 3, d - 2:d + door + 2].sum() > (door + 4) * t

    for kind, s, a, b in walls:              # doors after all walls, so later walls don't seal them
        n_doors = 1 + int(rng.random() < 0.3)
        for _ in range(n_doors):
            for _try in range(30):
                d = int(rng.integers(a + door, max(a + door + 1, b - 2 * door)))
                if door_clear(kind, s, d):
                    break
            if kind == "v":
                occ[d:d + door, s:s + t] = False
                doors.append((d + door // 2, s + t // 2))
            else:
                occ[s:s + t, d:d + door] = False
                doors.append((s + t // 2, d + door // 2))

    rubble = np.zeros_like(occ)
    inside = np.zeros_like(occ)
    inside[by0 + t:by1 - t, bx0 + t:bx1 - t] = True
    entry_zone = np.zeros_like(occ)
    entry_zone[entry_r - 4 * door:entry_r + 4 * door, bx0:bx0 + 4 * door] = True

    # 3. collapse
    c = cfg.collapse
    # 3a. breaches: holes knocked through interior walls
    for kind, s, a, b in walls:
        for _ in range(rng.poisson(1.2 * c)):
            L = int(rng.integers(door // 2, 2 * door))
            d = int(rng.integers(a, max(a + 1, b - L)))
            if kind == "v":
                occ[d:d + L, s:s + t] = False
            else:
                occ[s:s + t, d:d + L] = False
    # 3b. rubble piles: clumps of overlapping disks
    area = (bx1 - bx0) * (by1 - by0) * res * res
    n_piles = rng.poisson(c * area / 30.0)
    free_inside = np.argwhere(inside & ~occ)
    for _ in range(n_piles):
        center = free_inside[rng.integers(len(free_inside))]
        for _ in range(int(rng.integers(2, 6))):
            off = rng.normal(0, 0.8 / res, size=2).astype(int)
            rad = rng.uniform(0.3, 1.2) / res
            _stamp(rubble, tuple(center + off), _disk(rad))
    # 3c. some doorways buried
    for rc in doors:
        if rng.random() < 0.35 * c:
            _stamp(rubble, rc, _disk(rng.uniform(0.6, 1.0) / res))
    # 3d. small debris
    n_debris = rng.poisson(c * area / 4.0)
    for _ in range(n_debris):
        rc = free_inside[rng.integers(len(free_inside))]
        _stamp(rubble, tuple(rc), _disk(rng.uniform(0.5, 1.5)))
    rubble &= inside & ~entry_zone
    occ |= rubble

    # 4. reachability for a drone of radius `clearance`, from just inside the entry
    clear_cells = cfg.clearance / res
    dist = ndimage.distance_transform_edt(~occ)
    safe = dist > clear_cells
    lab, _ = ndimage.label(safe, structure=np.ones((3, 3)))
    want = np.array([entry_r, bx0 + t + int(1.0 / res)])
    cand = np.argwhere(safe & inside)
    if len(cand) == 0:
        return None
    seed_rc = tuple(cand[np.argmin(np.abs(cand - want).sum(1))])
    if np.abs(np.array(seed_rc) - want).sum() > 10:
        return None
    reachable = (lab == lab[seed_rc]) & inside
    if reachable.sum() < cfg.min_reachable * inside.sum():
        return None

    # coverage target: free cells inside the building within 1 m of a reachable spot
    near = ndimage.binary_dilation(reachable, structure=_disk(1.0 / res))
    target = near & ~occ & inside

    # take-off spots: a short column just inside the entry
    starts = []
    for k in range(cfg.n_starts):
        dr = (k // 2) * 4 * (1 if k % 2 == 0 else -1) if k else 0
        rc = (entry_r + dr, bx0 + t + int(1.0 / res) + (k % 2) * 4)
        if reachable[rc]:
            starts.append(rc)
    if len(starts) < min(cfg.n_starts, 3):
        return None
    starts = (np.array(starts, dtype=float)[:, ::-1] + 0.5) * res

    # victims: reachable-adjacent free cells, preferably near rubble, spread out, away from entry
    near_rubble = ndimage.binary_dilation(rubble, structure=_disk(1.0 / res))
    cand = target & ~ndimage.binary_dilation(entry_zone, iterations=int(4 / res))
    pref = np.argwhere(cand & near_rubble)
    other = np.argwhere(cand)
    victims = []
    for pool in (pref, other):
        order = rng.permutation(len(pool))
        for i in order:
            if len(victims) >= cfg.n_victims:
                break
            p = pool[i]
            if all(np.hypot(*(p - q)) * res > 4.0 for q in victims):
                victims.append(p)
    victims = (np.array(victims, dtype=float)[:, ::-1] + 0.5) * res

    # decoys: drawn from their own random stream so adding them doesn't move anything else
    drng = np.random.default_rng([cfg.seed, 31337])
    decoys = []
    for i in drng.permutation(len(other)):
        if len(decoys) >= cfg.n_decoys:
            break
        p = other[i]
        vic_cells = (victims[:, ::-1] / res).astype(int)
        if all(np.hypot(*(p - q)) * res > 3.0 for q in list(vic_cells) + decoys):
            decoys.append(p)
    decoys = (np.array(decoys, dtype=float).reshape(-1, 2)[:, ::-1] + 0.5) * res

    footprint = np.zeros_like(occ)
    footprint[by0:by1, bx0:bx1] = True
    return World(cfg=cfg, occ=occ, victims=victims, starts=starts,
                 reachable=reachable, target=target, rubble=rubble, footprint=footprint,
                 decoys=decoys)
