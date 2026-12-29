"""Frontier exploration planner.

A frontier is known-free space touching unknown space: flying there reveals new area.
Each replan we:
  1. Build a costmap from the drone's own map: cells we may fly through and their cost.
  2. Run Dijkstra once from the drone, which gives the path cost to every cell.
  3. Group frontier cells into clusters and score each one:
        utility = (unknown area near the cluster) * exp(-lambda * path cost)
     minus a penalty if another drone already claimed something nearby (used from milestone 2).
  4. Return the best cluster's path, shortened by skipping waypoints we can see past.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .mapping import FREE, OCC, UNKNOWN


@dataclass
class PlannerConfig:
    safe_radius: float = 0.35     # keep the drone center this far from known obstacles
    prefer_clearance: float = 0.9 # below this clearance, paths cost more (stay mid-corridor)
    clearance_cost: float = 3.0
    unknown_cost: float = 1.0     # extra cost next to unknown cells (they may be solid)
    min_frontier_cells: int = 4
    gain_radius: float = 2.5      # meters, area counted as "new info" around a goal
    lam: float = 0.12             # per meter, distance discount
    shortcut_clearance: float = 0.5  # straight-line shortcuts must keep this much room (path may hug less)
    claim_radius: float = 4.0     # meters, used for multi-drone deconfliction
    claim_penalty: float = 0.9    # fraction of utility removed inside another claim


@dataclass
class Costmap:
    trav: np.ndarray      # bool, cells we allow the drone center in
    weight: np.ndarray    # float, per-cell cost multiplier
    d_occ: np.ndarray     # meters to nearest known obstacle
    state: np.ndarray     # UNKNOWN / FREE / OCC


NEIGHBORS = [(0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))]


def fill_sparse_unknown(state, passes=2):
    """Lidar beams fan out, so far from the drone some free cells fall between beams and stay
    'unknown'. Those pinholes would otherwise break corridors and create fake frontiers.
    An unknown cell with at least 5 of its 8 neighbors free is treated as free for planning."""
    st = state.copy()
    k = np.ones((3, 3)); k[1, 1] = 0
    for _ in range(passes):
        nfree = ndimage.convolve((st == FREE).astype(np.int8), k.astype(np.int8), mode="constant")
        st[(st == UNKNOWN) & (nfree >= 5)] = FREE
    return st


def build_costmap(state, res, cfg: PlannerConfig, geofence=None):
    state = fill_sparse_unknown(state)
    d_occ = ndimage.distance_transform_edt(state != OCC) * res
    trav = (state == FREE) & (d_occ > cfg.safe_radius)
    if geofence is not None:
        trav &= geofence
    near_unknown = ndimage.binary_dilation(state == UNKNOWN, iterations=2)
    w = 1.0 + cfg.clearance_cost * np.clip((cfg.prefer_clearance - d_occ) / cfg.prefer_clearance, 0, 1)
    w = w + cfg.unknown_cost * near_unknown
    return Costmap(trav=trav, weight=w, d_occ=d_occ, state=state)


def _graph(cm: Costmap, res):
    H, W = cm.trav.shape
    idx = np.arange(H * W).reshape(H, W)
    rows, cols, data = [], [], []
    for di, dj, length in NEIGHBORS:
        r0, r1 = 0, H - di
        c0, c1 = max(0, -dj), W - max(0, dj)
        a = (slice(r0, r1), slice(c0, c1))
        b = (slice(r0 + di, r1 + di), slice(c0 + dj, c1 + dj))
        ok = cm.trav[a] & cm.trav[b]
        if di == 1 and dj != 0:  # no corner cutting on diagonals
            ok &= cm.trav[r0:r1, c0 + dj:c1 + dj] & cm.trav[r0 + di:r1 + di, c0:c1]
        rows.append(idx[a][ok])
        cols.append(idx[b][ok])
        data.append(length * res * 0.5 * (cm.weight[a][ok] + cm.weight[b][ok]))
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(H * W, H * W))


def nearest_trav(cm: Costmap, rc, max_cells=6):
    """The drone may sit just outside `trav` (e.g. hugging a wall). Snap to the closest trav cell."""
    r, c = rc
    if cm.trav[r, c]:
        return (r, c)
    H, W = cm.trav.shape
    r0, r1 = max(0, r - max_cells), min(H, r + max_cells + 1)
    c0, c1 = max(0, c - max_cells), min(W, c + max_cells + 1)
    cand = np.argwhere(cm.trav[r0:r1, c0:c1])
    if len(cand) == 0:
        return None
    cand = cand + [r0, c0]
    k = np.argmin(np.hypot(cand[:, 0] - r, cand[:, 1] - c))
    return tuple(cand[k])


def shortest_paths(cm: Costmap, res, start_rc):
    G = _graph(cm, res)
    W = cm.trav.shape[1]
    s = start_rc[0] * W + start_rc[1]
    dist, pred = dijkstra(G, directed=False, indices=s, return_predecessors=True)
    return dist.reshape(cm.trav.shape), pred, s


def frontier_clusters(cm: Costmap, min_cells, ignore=None):
    unknown = cm.state == UNKNOWN
    touches = ndimage.binary_dilation(unknown, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    front = cm.trav & touches
    if ignore is not None:
        front &= ~ignore
    lab, n = ndimage.label(front, structure=np.ones((3, 3)))
    clusters = []
    if n == 0:
        return clusters
    sizes = ndimage.sum(front, lab, index=np.arange(1, n + 1))
    for k in np.flatnonzero(sizes >= min_cells):
        clusters.append(np.argwhere(lab == k + 1))
    return clusters


def info_gain_map(cm: Costmap, res, radius):
    """Unknown area (m^2) within `radius` of each cell, via a box filter (fast, good enough)."""
    size = int(2 * radius / res) | 1
    return ndimage.uniform_filter((cm.state == UNKNOWN).astype(np.float32), size=size) * (size * res) ** 2


def extract_path(pred, s, goal_flat, W):
    path = []
    g = goal_flat
    while g != s and g >= 0:
        path.append(divmod(int(g), W))
        g = pred[g]
    if g < 0:
        return None
    path.append(divmod(int(s), W))
    return path[::-1]


def _segment_ok(trav, a, b):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
    rr = np.round(np.linspace(a[0], b[0], n)).astype(int)
    cc = np.round(np.linspace(a[1], b[1], n)).astype(int)
    return bool(trav[rr, cc].all())


def shortcut(path, trav):
    """Greedy line-of-sight smoothing: from each kept waypoint, jump to the farthest visible one.
    `trav` here should be a stricter mask than the planner's so shortcuts don't skim corners."""
    if len(path) <= 2:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _segment_ok(trav, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


@dataclass
class Plan:
    goal_rc: tuple
    path_xy: np.ndarray       # (N, 2) meters, starts at the drone
    utility: float
    cost: float
    cluster_size: int


def plan_exploration(state, res, pos_xy, cfg: PlannerConfig, claims=(), blacklist=(),
                     prefer=None, prefer_bonus=1.0, geofence=None, ignore=None):
    """Pick the best frontier for a drone at pos_xy. Returns Plan, or None when nothing is left.

    claims:    list of (x, y) goals other drones are flying to (their utility is discounted)
    blacklist: list of (x, y) goals that recently failed for this drone
    prefer:    the current goal; clusters near it get `prefer_bonus` so the drone doesn't dither
    ignore:    frontier cells already visited that can't be seen into (e.g. sealed rubble)
    """
    cm = build_costmap(state, res, cfg, geofence)
    rc = (int(pos_xy[1] // res), int(pos_xy[0] // res))
    start = nearest_trav(cm, rc)
    if start is None:
        return None
    dist, pred, s = shortest_paths(cm, res, start)
    clusters = frontier_clusters(cm, cfg.min_frontier_cells, ignore)
    if not clusters:
        return None
    gain = info_gain_map(cm, res, cfg.gain_radius)
    best = None
    for cl in clusters:
        d = dist[cl[:, 0], cl[:, 1]]
        if not np.isfinite(d).any():
            continue
        k = int(np.argmin(d))
        g = tuple(cl[k])
        gxy = (np.array(g[::-1]) + 0.5) * res
        if any(np.hypot(*(gxy - np.asarray(b))) < 1.0 for b in blacklist):
            continue
        u = float(gain[g]) * np.exp(-cfg.lam * d[k])
        for c in claims:
            if np.hypot(*(gxy - np.asarray(c))) < cfg.claim_radius:
                u *= (1 - cfg.claim_penalty)
        if prefer is not None and np.min(np.hypot(*((cl[:, ::-1] + 0.5) * res - np.asarray(prefer)).T)) < 1.5:
            u *= prefer_bonus
        if best is None or u > best[0]:
            best = (u, g, float(d[k]), len(cl))
    if best is None:
        return None
    u, g, d, size = best
    W = state.shape[1]
    path = extract_path(pred, s, g[0] * W + g[1], W)
    path = shortcut(path, cm.trav & (cm.d_occ > cfg.shortcut_clearance))
    path_xy = (np.array(path, float)[:, ::-1] + 0.5) * res
    path_xy = np.vstack([np.asarray(pos_xy)[None], path_xy])
    return Plan(goal_rc=g, path_xy=path_xy, utility=u, cost=d, cluster_size=size)


def plan_to(state, res, pos_xy, goal_xy, cfg: PlannerConfig, geofence=None):
    """Shortest path to a fixed point (e.g. home). Returns (N,2) array or None."""
    cm = build_costmap(state, res, cfg, geofence)
    start = nearest_trav(cm, (int(pos_xy[1] // res), int(pos_xy[0] // res)))
    goal = nearest_trav(cm, (int(goal_xy[1] // res), int(goal_xy[0] // res)))
    if start is None or goal is None:
        return None
    dist, pred, s = shortest_paths(cm, res, start)
    if not np.isfinite(dist[goal]):
        return None
    W = state.shape[1]
    path = shortcut(extract_path(pred, s, goal[0] * W + goal[1], W), cm.trav & (cm.d_occ > cfg.shortcut_clearance))
    return np.vstack([np.asarray(pos_xy)[None], (np.array(path, float)[:, ::-1] + 0.5) * res])
