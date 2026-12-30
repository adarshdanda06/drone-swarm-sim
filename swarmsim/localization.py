"""Milestone 4: drones no longer know exactly where they are.

Odometry (think optical flow + IMU) measures velocity with a slowly wandering bias, so the
position estimate drifts. A correlative scan matcher pulls it back: each scan's endpoints are
tried at a small grid of offsets, and the offset where they best line up with walls already
in the map wins. Heading is assumed known (a compass/IMU yaw is good enough indoors at this
scale), so only x and y are estimated.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class LocalizationConfig:
    drift: bool = False           # off = perfect localization (milestones 1-3)
    vel_noise: float = 0.05       # m/s white noise on measured velocity
    bias_walk: float = 0.01       # m/s per sqrt(s), random walk of the velocity bias
    bias_max: float = 0.08        # m/s
    scan_match: bool = True
    search: float = 0.3           # meters, +- search window
    step: float = 0.05
    min_points: int = 30          # need this many returns hitting known walls to trust a match
    gain: float = 0.7             # how much of the found correction to apply per scan


class Odometry:
    def __init__(self, cfg: LocalizationConfig, rng):
        self.cfg, self.rng = cfg, rng
        self.bias = np.zeros(2)

    def measure(self, true_vel, dt):
        c = self.cfg
        self.bias += self.rng.normal(0, c.bias_walk * np.sqrt(dt), 2)
        self.bias = np.clip(self.bias, -c.bias_max, c.bias_max)
        return true_vel + self.bias + self.rng.normal(0, c.vel_noise, 2)


def scan_match(lo, res, est, rel_pts, cfg: LocalizationConfig):
    """Return the (dx, dy) that best aligns scan endpoints (relative to the drone) with the
    occupied cells of log-odds map `lo`, or zeros if the map can't support a match."""
    if len(rel_pts) < cfg.min_points:
        return np.zeros(2), 0
    H, W = lo.shape
    occ = np.clip(lo, 0, None)                       # only evidence of walls counts
    offs = np.arange(-cfg.search, cfg.search + 1e-9, cfg.step)
    dx, dy = np.meshgrid(offs, offs)
    cand = np.stack([dx.ravel(), dy.ravel()], 1)     # (K, 2)
    pts = est[None, None] + rel_pts[None] + cand[:, None]          # (K, M, 2)
    r = np.clip((pts[..., 1] / res).astype(int), 0, H - 1)
    c = np.clip((pts[..., 0] / res).astype(int), 0, W - 1)
    score = occ[r, c].sum(1)
    base = int(np.argmin(np.abs(cand).sum(1)))                     # the zero offset
    support = int((occ[r[base], c[base]] > 0).sum())
    if support < cfg.min_points:
        return np.zeros(2), support
    # prefer small corrections when scores tie (the map is self-consistent near the estimate)
    score = score - 0.5 * np.linalg.norm(cand, axis=1)
    return cand[int(np.argmax(score))], support
