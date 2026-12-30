"""Path following: carrot-on-a-stick pursuit plus a braking layer from the latest lidar scan.

Desired velocity points at a lookahead point on the path. Its size is capped by
  * max speed,
  * the distance left to the goal (so we stop there), and
  * the free distance ahead along the velocity direction, so the drone can always stop
    before something the lidar sees: v <= sqrt(2 * a_brake * (gap - margin)).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class ControlConfig:
    lookahead: float = 0.5
    kp: float = 3.0               # velocity error -> acceleration
    a_brake: float = 2.0          # planned braking, below the physical limit
    body_radius: float = 0.2
    stop_margin: float = 0.1      # meters kept clear in front of the body
    creep_speed: float = 0.15     # always allowed while the body itself is clear
    repel_dist: float = 0.32      # emergency push away from anything this close (center to point)
    slow_dist: float = 0.8        # cap speed when anything is closer than this (center to point)
    repel_gain: float = 2.0
    goal_tol: float = 0.3


class PathFollower:
    def __init__(self, cfg: ControlConfig, max_speed):
        self.cfg = cfg
        self.max_speed = max_speed
        self.path = None
        self.seg = 0

    def set_path(self, path_xy):
        self.path = np.asarray(path_xy, float)
        self.seg = 0

    def clear(self):
        self.path = None

    def done(self, pos):
        return self.path is None or np.linalg.norm(self.path[-1] - pos) < self.cfg.goal_tol

    def _lookahead_point(self, pos):
        P = self.path
        # advance the segment index while the drone is past the segment's end
        while self.seg < len(P) - 2:
            a, b = P[self.seg], P[self.seg + 1]
            ab = b - a
            t = np.dot(pos - a, ab) / max(np.dot(ab, ab), 1e-9)
            if t < 1.0:
                break
            self.seg += 1
        # walk `lookahead` meters from the projection of pos onto the current segment
        a, b = P[self.seg], P[self.seg + 1]
        ab = b - a
        t = np.clip(np.dot(pos - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        q = a + t * ab
        left = self.cfg.lookahead
        i = self.seg
        while True:
            nxt = P[i + 1]
            d = np.linalg.norm(nxt - q)
            if d >= left or i + 1 == len(P) - 1:
                return q + (nxt - q) * min(1.0, left / max(d, 1e-9))
            left -= d
            q = nxt
            i += 1

    def command(self, pos, vel, scan_pts):
        """scan_pts: (M, 2) obstacle points from the latest lidar returns, world frame."""
        c = self.cfg
        if self.path is None or len(self.path) < 2:
            return -c.kp * vel  # hover
        target = self._lookahead_point(pos)
        to_t = target - pos
        dist_goal = np.linalg.norm(self.path[-1] - pos)
        dirn = to_t / max(np.linalg.norm(to_t), 1e-9)
        speed = min(self.max_speed, np.sqrt(2 * c.a_brake * max(dist_goal - 0.05, 0.0)) + 0.05)
        repel = np.zeros(2)
        if len(scan_pts):
            rel = scan_pts - pos[None]
            along = rel @ dirn
            lateral = np.abs(rel @ np.array([-dirn[1], dirn[0]]))
            ahead = (along > 0) & (lateral < c.body_radius + 0.02)   # points the body would sweep
            if ahead.any():
                gap = along[ahead].min() - c.body_radius - c.stop_margin
                v_stop = np.sqrt(2 * c.a_brake * max(gap, 0.0))
                speed = min(speed, max(v_stop, c.creep_speed if gap > 0 else 0.0))
            d = np.linalg.norm(rel, axis=1)
            speed = min(speed, self.max_speed * np.clip((d.min() - c.body_radius) / (c.slow_dist - c.body_radius), 0.3, 1.0))
            close = d < c.repel_dist
            if close.any():
                repel = -(rel[close] / d[close, None] * (c.repel_dist - d[close, None])).sum(0)
        v_des = dirn * speed
        return c.kp * (v_des - vel) + c.repel_gain * repel
