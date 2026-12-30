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

import dataclasses

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .mapping import FREE, OCC, UNKNOWN


@dataclass
class PlannerConfig:
    safe_radius: float = 0.35     # preferred distance from the drone center to known obstacles
    tight_radius: float = 0.27    # hard minimum; cells between tight and safe are allowed but costly,
                                  # so a drone that drifted into a tight spot can always get out
    tight_cost: float = 20.0
    escape_radius: float = 0.22   # last resort when nothing is reachable (body radius is 0.2)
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


def build_costmap(state, res, cfg: PlannerConfig, geofence=None, visited=None):
    """visited: cells the drone's center has actually flown through. They are always allowed,
    because a drone that physically fit there can fit there again (this is what lets it back
    out of a crack whose walls the map later drew a bit too thick)."""
    state = fill_sparse_unknown(state)
    # distance from a cell center to the nearest obstacle *surface* (EDT measures center to
    # center, which overstates clearance by half a cell)
    d_occ = ndimage.distance_transform_edt(state != OCC) * res - 0.5 * res
    trav = (state == FREE) & (d_occ > cfg.tight_radius)
    if geofence is not None:
        trav &= geofence
    if visited is not None:
        trav |= visited & (state != OCC)
    near_unknown = ndimage.binary_dilation(state == UNKNOWN, iterations=2)
    w = 1.0 + cfg.clearance_cost * np.clip((cfg.prefer_clearance - d_occ) / cfg.prefer_clearance, 0, 1)
    w = w + cfg.unknown_cost * near_unknown + cfg.tight_cost * (d_occ <= cfg.safe_radius)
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
        ok = cm.trav[a] & cm.trav[b]   # diagonals allowed: both ends already keep clearance
        rows.append(idx[a][ok])
        cols.append(idx[b][ok])
        data.append(length * res * 0.5 * (cm.weight[a][ok] + cm.weight[b][ok]))
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(H * W, H * W))


def nearest_trav(cm: Costmap, rc, max_cells=15):
    """The drone may sit just outside `trav` (e.g. hugging a wall). Snap to the closest trav cell."""
    H, W = cm.trav.shape
    r, c = min(max(int(rc[0]), 0), H - 1), min(max(int(rc[1]), 0), W - 1)   # a drifted estimate can leave the grid
    if cm.trav[r, c]:
        return (r, c)
    r0, r1 = max(0, r - max_cells), min(H, r + max_cells + 1)
    c0, c1 = max(0, c - max_cells), min(W, c + max_cells + 1)
    cand = np.argwhere(cm.trav[r0:r1, c0:c1])
    if len(cand) == 0:
        return None
    cand = cand + [r0, c0]
    k = np.argmin(np.hypot(cand[:, 0] - r, cand[:, 1] - c))
    return tuple(cand[k])


def shortest_paths(cm: Costmap, res, start_rc, G=None):
    G = _graph(cm, res) if G is None else G
    W = cm.trav.shape[1]
    s = start_rc[0] * W + start_rc[1]
    dist, pred = dijkstra(G, directed=False, indices=s, return_predecessors=True)
    return dist.reshape(cm.trav.shape), pred, s


def frontier_clusters(cm: Costmap, min_cells, ignore=None, unknown=None):
    unknown = (cm.state == UNKNOWN) if unknown is None else unknown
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


def info_gain_map(cm: Costmap, res, radius, unknown=None):
    """Unknown area (m^2) within `radius` of each cell, via a box filter (fast, good enough)."""
    unknown = (cm.state == UNKNOWN) if unknown is None else unknown
    size = int(2 * radius / res) | 1
    return ndimage.uniform_filter(unknown.astype(np.float32), size=size) * (size * res) ** 2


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
                     prefer=None, prefer_bonus=1.0, geofence=None, ignore=None, searched=None,
                     visited=None, teammates=(), prior=None, _relaxed=False):
    """Pick the best frontier for a drone at pos_xy. Returns a Plan, None when no reachable
    frontier is left, or "no_start" when the drone's own position can't be routed from.

    claims:    list of (x, y) goals other drones are flying to (their utility is discounted)
    blacklist: list of (x, y) goals that recently failed for this drone
    prefer:    the current goal; clusters near it get `prefer_bonus` so the drone doesn't dither
    ignore:    frontier cells already visited that can't be seen into (e.g. sealed rubble)
    searched:  bool grid of cells the thermal camera has swept. If given, free-but-unswept cells
               count as "unknown" for frontiers and gain: the drone explores for victims, not
               just for walls (lidar sees 6 m, the thermal camera only 4 m).
    teammates: [((x, y), goal or None), ...] teammates heard from recently. If given, goals are
               chosen by a greedy auction (see `_auction`) instead of independently.
    prior:     optional float grid >= 0, how much each unknown cell is worth relative to an average
               one (from the learned victim prior). Gain becomes a weighted area.
    """
    cm = build_costmap(state, res, cfg, geofence, visited)
    rc = (int(pos_xy[1] // res), int(pos_xy[0] // res))
    start = nearest_trav(cm, rc)
    if start is None:
        return "no_start"        # drone is somewhere the costmap won't route from; caller retries
    G = _graph(cm, res)
    dist, pred, s = shortest_paths(cm, res, start, G)
    unknown = cm.state == UNKNOWN
    if searched is not None:
        unknown = unknown | ((cm.state == FREE) & ~searched)
    if geofence is not None:
        unknown = unknown & geofence     # nothing to find outside the building
    clusters = frontier_clusters(cm, cfg.min_frontier_cells, ignore, unknown)
    if not clusters:
        return None
    gain = info_gain_map(cm, res, cfg.gain_radius, unknown if prior is None else unknown * prior)
    if teammates:
        best = _auction(cm, res, G, dist, clusters, gain, teammates, cfg, blacklist, prefer, prefer_bonus)
        if best is not None:
            clusters = []                 # skip the independent scoring below
    else:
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
        if prefer is not None and np.min(np.hypot(*((cl[:, ::-1] + 0.5) * res - np.asarray(prefer)).T)) < 2.0:
            u *= prefer_bonus
        if best is None or u > best[0]:
            best = (u, g, float(d[k]), len(cl))
    if best is None:
        if not _relaxed:
            # Map noise can wall a drone into a small pocket. Before declaring "done", retry with
            # the hard minimum shrunk to just above the body radius so it can squeeze back out.
            loose = dataclasses.replace(cfg, tight_radius=cfg.escape_radius)
            return plan_exploration(state, res, pos_xy, loose, claims, blacklist, prefer,
                                    prefer_bonus, geofence, ignore, searched, visited, teammates, prior,
                                    _relaxed=True)
        return None
    u, g, d, size = best
    W = state.shape[1]
    path = extract_path(pred, s, g[0] * W + g[1], W)
    path = shortcut(path, cm.trav & (cm.d_occ > cfg.shortcut_clearance))
    path_xy = (np.array(path, float)[:, ::-1] + 0.5) * res
    path_xy = np.vstack([np.asarray(pos_xy)[None], path_xy])
    return Plan(goal_rc=g, path_xy=path_xy, utility=u, cost=d, cluster_size=size)


def _auction(cm, res, G, my_dist, clusters, gain, teammates, cfg, blacklist, prefer, prefer_bonus):
    """Greedy sequential auction over (drone, frontier cluster) pairs.

    Every drone runs the same computation on (nearly) the same shared map, so they reach the
    same answer without extra messages. Each round, the pair with the highest utility wins:
    that drone gets that cluster, both leave the auction, and clusters within `claim_radius` of
    the won goal lose most of their value (the winner will see that area anyway). It stops as
    soon as this drone (row 0) wins something. Returns (utility, goal_rc, cost, size) or None.
    """
    dists, prefs = [my_dist], [prefer]
    for xy, their_goal in teammates:
        prefs.append(their_goal)          # teammates stick to their goals too (same hysteresis)
        st = nearest_trav(cm, (int(xy[1] // res), int(xy[0] // res)))
        dists.append(shortest_paths(cm, res, st, G)[0] if st is not None else None)
    R, C = len(dists), len(clusters)
    U = np.full((R, C), -np.inf)
    goal = [[None] * C for _ in range(R)]
    cost = np.full((R, C), np.inf)
    for r, D in enumerate(dists):
        if D is None:
            continue
        for c, cl in enumerate(clusters):
            d = D[cl[:, 0], cl[:, 1]]
            if not np.isfinite(d).any():
                continue
            k = int(np.argmin(d))
            g = tuple(cl[k])
            gxy = (np.array(g[::-1]) + 0.5) * res
            u = float(gain[g]) * np.exp(-cfg.lam * d[k])
            if r == 0 and any(np.hypot(*(gxy - np.asarray(b))) < 1.0 for b in blacklist):
                continue
            pr = prefs[r]
            if pr is not None and np.min(np.hypot(*((cl[:, ::-1] + 0.5) * res - np.asarray(pr)).T)) < 2.0:
                u *= prefer_bonus
            U[r, c], goal[r][c], cost[r, c] = u, g, d[k]
    if not np.isfinite(U[0]).any():
        return None
    centers = np.array([(cl.mean(0)[::-1] + 0.5) * res for cl in clusters])
    alive_r = np.ones(R, bool)
    alive_c = np.ones(C, bool)
    W = U.copy()
    while alive_r[0] and alive_c.any():
        M = np.where(alive_r[:, None] & alive_c[None], W, -np.inf)
        if not np.isfinite(M).any():
            break
        r, c = np.unravel_index(np.argmax(M), M.shape)
        if r == 0:
            return (float(U[0, c]), goal[0][c], float(cost[0, c]), len(clusters[c]))
        alive_r[r], alive_c[c] = False, False
        near = np.linalg.norm(centers - centers[c], axis=1) < cfg.claim_radius
        W[:, near] *= (1 - cfg.claim_penalty)
    # more drones than useful frontiers: take our own best, even if a teammate has it
    c = int(np.argmax(U[0]))
    return (float(U[0, c]), goal[0][c], float(cost[0, c]), len(clusters[c]))


def plan_to(state, res, pos_xy, goal_xy, cfg: PlannerConfig, geofence=None, visited=None):
    """Shortest path to a fixed point (e.g. home). Returns (N,2) array or None."""
    for c in (cfg, dataclasses.replace(cfg, tight_radius=cfg.escape_radius)):
        cm = build_costmap(state, res, c, geofence, visited)
        start = nearest_trav(cm, (int(pos_xy[1] // res), int(pos_xy[0] // res)))
        goal = nearest_trav(cm, (int(goal_xy[1] // res), int(goal_xy[0] // res)))
        if start is None or goal is None:
            continue
        dist, pred, s = shortest_paths(cm, res, start)
        if np.isfinite(dist[goal]):
            break
    else:
        return None
    W = state.shape[1]
    path = shortcut(extract_path(pred, s, goal[0] * W + goal[1], W), cm.trav & (cm.d_occ > cfg.shortcut_clearance))
    return np.vstack([np.asarray(pos_xy)[None], (np.array(path, float)[:, ::-1] + 0.5) * res])
