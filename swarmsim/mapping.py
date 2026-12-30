"""Log-odds occupancy grid built from lidar scans.

Each cell holds log(p / (1 - p)) of being solid, starting at 0 (unknown).
A beam lowers the cells it passes through and raises the cell it ends in.
"""
import numpy as np

UNKNOWN, FREE, OCC = 0, 1, 2


class OccupancyMap:
    L_FREE = -0.7
    L_OCC = 1.2
    L_MIN, L_MAX = -4.0, 4.0
    T_FREE, T_OCC = -0.5, 0.5

    def __init__(self, shape, res):
        self.res = res
        self.lo = np.zeros(shape, dtype=np.float32)

    @property
    def shape(self):
        return self.lo.shape

    def integrate_scan(self, pos, angles, ranges, hit):
        """Update from one scan taken at pos. Returns the flat indices that changed."""
        H, W = self.lo.shape
        res = self.res
        step = res * 0.5
        ts = np.arange(0.0, ranges.max() + 1e-9, step)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        # free space: samples strictly before the return
        keep = ts[:, None] < (ranges[None, :] - step)
        pts = pos[None, None] + ts[:, None, None] * dirs[None]
        free_idx = self._flat(pts[keep])
        end = pos[None] + (ranges[hit] + 0.01)[:, None] * dirs[hit]   # just past the surface, not through thin debris
        occ_idx = self._flat(end)
        free_idx = np.setdiff1d(np.unique(free_idx), occ_idx)
        occ_idx = np.unique(occ_idx)
        flat = self.lo.reshape(-1)
        flat[free_idx] = np.clip(flat[free_idx] + self.L_FREE, self.L_MIN, self.L_MAX)
        flat[occ_idx] = np.clip(flat[occ_idx] + self.L_OCC, self.L_MIN, self.L_MAX)
        return np.concatenate([free_idx, occ_idx])

    def ray_cells(self, pos, angles, ranges, max_r):
        """Flat indices of cells the beams pass through within max_r (used for the search layer)."""
        step = self.res * 0.5
        r = np.minimum(ranges, max_r)
        ts = np.arange(0.0, max_r + 1e-9, step)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        keep = ts[:, None] < r[None, :]
        pts = pos[None, None] + ts[:, None, None] * dirs[None]
        return np.unique(self._flat(pts[keep]))

    def _flat(self, xy):
        H, W = self.lo.shape
        r = np.floor(xy[:, 1] / self.res).astype(int)
        c = np.floor(xy[:, 0] / self.res).astype(int)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        return r[ok] * W + c[ok]

    def state(self):
        s = np.full(self.lo.shape, UNKNOWN, dtype=np.int8)
        s[self.lo < self.T_FREE] = FREE
        s[self.lo > self.T_OCC] = OCC
        return s

    def free(self):
        return self.lo < self.T_FREE

    def occupied(self):
        return self.lo > self.T_OCC

    def known(self):
        return (self.lo < self.T_FREE) | (self.lo > self.T_OCC)
