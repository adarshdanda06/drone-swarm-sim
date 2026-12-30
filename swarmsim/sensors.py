"""Sensors: a 360 degree 2D lidar and a short-range thermal victim detector.

Both march along rays in half-cell steps against the ground-truth grid, which is
simple and fast enough in NumPy for tens of rays per drone.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class LidarConfig:
    n_beams: int = 180
    max_range: float = 6.0       # meters
    noise_std: float = 0.02      # meters, on returned ranges
    dropout: float = 0.02        # chance a beam returns nothing (dust, absorption)


def march(occ, res, origin, angles, max_range):
    """Cast rays from origin. Returns (range to first solid cell, hit flag) per ray."""
    H, W = occ.shape
    step = res * 0.5
    ts = np.arange(step, max_range + 1e-9, step)                     # (S,)
    if len(ts) == 0:
        return np.full(len(angles), max_range), np.zeros(len(angles), dtype=bool)
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)        # (n, 2)
    pts = origin[None, None, :] + ts[:, None, None] * dirs[None]     # (S, n, 2)
    r = np.floor(pts[..., 1] / res).astype(int)
    c = np.floor(pts[..., 0] / res).astype(int)
    outside = (r < 0) | (r >= H) | (c < 0) | (c >= W)
    solid = np.zeros_like(outside)
    solid[~outside] = occ[r[~outside], c[~outside]]
    hit = solid.any(axis=0)
    first = np.argmax(solid, axis=0)
    rng_ = np.where(hit, ts[first], max_range)
    return rng_, hit


def lidar_scan(world, pos, cfg: LidarConfig, rng):
    angles = np.linspace(0, 2 * np.pi, cfg.n_beams, endpoint=False)
    ranges, hit = march(world.occ, world.res, np.asarray(pos, float), angles, cfg.max_range)
    ranges = ranges + rng.normal(0, cfg.noise_std, size=ranges.shape) * hit
    lost = rng.random(cfg.n_beams) < cfg.dropout   # no return at all: tells us nothing
    keep = ~lost
    return angles[keep], np.clip(ranges[keep], 0.0, cfg.max_range), hit[keep]


def line_of_sight(world, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.linalg.norm(b - a)
    if d < 1e-6:
        return True
    ang = np.array([np.arctan2(b[1] - a[1], b[0] - a[0])])
    r, hit = march(world.occ, world.res, a, ang, d)
    return not (hit[0] and r[0] < d - world.res)


@dataclass
class ThermalConfig:
    max_range: float = 4.0
    p_detect_near: float = 0.6   # per scan, at zero range; falls off linearly to 0 at max_range
    loc_noise: float = 0.15      # meters, error on the reported position
    decoy_detect: float = 0.5    # decoys show up this much less often than people
    person_score: tuple = (0.72, 0.15)   # mean, std of the "looks like a person" score for a victim
    decoy_score: tuple = (0.42, 0.15)    # ... and for a warm decoy


def thermal_detect(world, pos, cfg: ThermalConfig, rng):
    """Returns list of (victim_index, reported_xy). Needs line of sight through rubble gaps."""
    out = []
    d = np.linalg.norm(world.victims - pos[None], axis=1)
    for i in np.flatnonzero(d < cfg.max_range):
        p = cfg.p_detect_near * (1 - d[i] / cfg.max_range)
        if rng.random() < p and line_of_sight(world, pos, world.victims[i]):
            out.append((int(i), world.victims[i] + rng.normal(0, cfg.loc_noise, 2)))
    return out


def thermal_blobs(world, pos, cfg: ThermalConfig, rng):
    """What a real thermal pipeline would output: warm blobs with a position and a
    "looks like a person" score, and no idea which object they came from.
    Returns list of (xy, score, truth) where truth is ("victim", i) or ("decoy", j) and is
    used ONLY by the evaluator."""
    out = []
    sources = [("victim", i, v, 1.0, cfg.person_score) for i, v in enumerate(world.victims)]
    if world.decoys is not None:
        sources += [("decoy", j, v, cfg.decoy_detect, cfg.decoy_score) for j, v in enumerate(world.decoys)]
    for kind, i, v, scale, (mu, sd) in sources:
        d = np.linalg.norm(v - pos)
        if d >= cfg.max_range:
            continue
        p = scale * cfg.p_detect_near * (1 - d / cfg.max_range)
        if rng.random() < p and line_of_sight(world, pos, v):
            out.append((v + rng.normal(0, cfg.loc_noise, 2), float(np.clip(rng.normal(mu, sd), 0, 1)), (kind, i)))
    return out
