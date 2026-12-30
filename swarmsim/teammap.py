"""Team map: how drones share what they've seen without a central server.

Each drone only ever writes its OWN layer (log-odds from its own scans, plus the cells its
thermal camera has swept). It also keeps a copy of every teammate's layer, as fresh as the
radio has allowed. The map a drone plans on is the sum of all layers it holds.

The grid is cut into blocks (10 x 10 cells = 2 m x 2 m). Every block of every layer carries a
version number that only its owner increases. Syncing two drones is then:
    1. swap version tables (small),
    2. each sends the blocks where it holds a newer version, for any owner.
Because only the owner writes a layer, "newer version wins" can never lose information, and
blocks can arrive late, twice, out of order, or relayed through a third drone (gossip) and the
result is the same. That is what makes it safe under the radio dropouts of milestone 3.

Changing buildings (aftershocks): summing every layer assumes the world stands still. If three
drones saw a corridor free and a fourth then sees new rubble in it, the sum still says free. With
fusion="recent", every layer also carries, per cell, the time its owner last observed it. Where
the newest observation of a cell is confident (|log-odds| >= `confident`) and disagrees with the
sum, the fused map keeps only layers that observed the cell within `window` seconds of it: old
evidence is outvoted by time, not by count. Everywhere else it is the plain sum, so one noisy
glimpse can't erase a wall. It costs about 1 byte per cell sent (age in 2 s steps).
"""
import numpy as np

from .mapping import OccupancyMap


class TeamMap:
    BLOCK = 10

    def __init__(self, me, n, own: OccupancyMap, shape=None, res=None, tol=None,
                 fusion="sum", window=10.0, confident=2.0):
        """tol: publish a block only when some cell moved more than `tol` in log-odds (or newly
        got swept) since the version teammates last got. None publishes on every touch."""
        H, W = own.shape if own is not None else shape
        self.me, self.n = me, n
        self.res = own.res if own is not None else res
        self.shape = (H, W)
        self.lo = np.zeros((n, H, W), dtype=np.float32)
        self.swept = np.zeros((n, H, W), dtype=bool)
        self.fusion, self.window, self.confident = fusion, window, confident
        self.seen = np.full((n, H, W), -1.0, dtype=np.float32)   # last time each owner observed a cell
        # alias our own layer to the drone's live map so local updates are instantly visible
        if own is not None:
            self.lo[me] = own.lo
            own.lo = self.lo[me]          # the drone writes straight into its layer here
        self.own = own
        self.bh, self.bw = -(-H // self.BLOCK), -(-W // self.BLOCK)
        self.version = np.zeros((n, self.bh, self.bw), dtype=np.int64)
        self.clock = 0
        self._fused = None
        self.tol = tol
        # the snapshot of our own layer that teammates are given (only changes when we publish)
        self.pub = self.lo[me].copy()
        self.pub_swept = self.swept[me].copy()
        self.pub_seen = self.seen[me].copy()

    def touch(self, flat_idx, t):
        """Our lidar observed these cells at time t (call before mark_own)."""
        self.seen[self.me].reshape(-1)[flat_idx] = t

    # --- local updates ---------------------------------------------------
    def mark_own(self, flat_idx):
        """Our own layer changed at these cells: bump their blocks' versions."""
        if len(flat_idx) == 0:
            return
        self.clock += 1
        W, B = self.shape[1], self.BLOCK
        r, c = np.divmod(np.asarray(flat_idx), W)
        self._fused = None
        blocks = np.unique(np.stack([r // B, c // B], 1), axis=0)
        me = self.me
        for bi, bj in blocks:
            sl = (slice(bi * B, (bi + 1) * B), slice(bj * B, (bj + 1) * B))
            if self.tol is not None:
                moved = np.abs(self.lo[me][sl] - self.pub[sl]).max() > self.tol
                new_sweep = (self.swept[me][sl] & ~self.pub_swept[sl]).any()
                if not (moved or new_sweep):
                    continue                 # nothing a teammate would notice: don't publish
            self.version[me, bi, bj] = self.clock
            self.pub[sl] = self.lo[me][sl]
            self.pub_swept[sl] = self.swept[me][sl]
            self.pub_seen[sl] = self.seen[me][sl]

    # --- views ----------------------------------------------------------------
    def fused(self) -> OccupancyMap:
        if self._fused is None:
            m = OccupancyMap(self.shape, self.res)
            lo = self.lo.sum(0)
            if self.fusion == "recent":
                # the layer that looked last, and how sure it is
                k = self.seen.argmax(0)[None]
                newest = np.take_along_axis(self.seen, k, 0)[0]
                lo_new = np.take_along_axis(self.lo, k, 0)[0]
                # only when that newest look is confident AND contradicts the total does time
                # win over counting; otherwise this is the plain static-world sum
                flip = (np.abs(lo_new) >= self.confident) & (np.sign(lo_new) != np.sign(lo)) & (newest >= 0)
                if flip.any():
                    recent = np.where(self.seen >= newest[None] - self.window, self.lo, 0.0).sum(0)
                    lo = np.where(flip, recent, lo)
            m.lo = np.clip(lo, OccupancyMap.L_MIN, OccupancyMap.L_MAX)
            self._fused = m
        return self._fused

    def swept_any(self):
        return self.swept.any(0)

    # --- sync ------------------------------------------------------------------
    def blocks_newer_than(self, other_version):
        """(owner, bi, bj) of every block we hold that `other_version` hasn't seen."""
        return np.argwhere(self.version > other_version)

    def packet(self, blocks):
        B = self.BLOCK
        out = []
        for o, bi, bj in blocks:
            sl = (slice(bi * B, (bi + 1) * B), slice(bj * B, (bj + 1) * B))
            lo, sw, se = (self.pub, self.pub_swept, self.pub_seen) if o == self.me else \
                (self.lo[o], self.swept[o], self.seen[o])
            out.append((int(o), int(bi), int(bj), int(self.version[o, bi, bj]), lo[sl].copy(), sw[sl].copy(),
                        self._quantize_seen(se[sl]) if self.fusion == "recent" else None))
        return out

    def apply(self, packet):
        B = self.BLOCK
        changed = False
        for o, bi, bj, ver, lo, sw, *rest in packet:
            if o == self.me or ver <= self.version[o, bi, bj]:
                continue
            sl = (slice(bi * B, (bi + 1) * B), slice(bj * B, (bj + 1) * B))
            self.lo[o][sl] = lo
            self.swept[o][sl] = sw
            if rest and rest[0] is not None:
                self.seen[o][sl] = rest[0]
            self.version[o, bi, bj] = ver
            changed = True
        if changed:
            self._fused = None
        return changed

    @staticmethod
    def _quantize_seen(se):
        """What the radio actually carries: one float time per block, and per cell one byte of
        age in 2 s steps (255 = never seen). Ages past ~8 minutes saturate, which only makes very
        old evidence look a little newer than it is."""
        base = float(se.max())
        never = se < 0
        age = np.clip(np.round((base - se) / 2.0), 0, 254)
        q = (base - 2.0 * age).astype(np.float32)
        q[never] = -1.0
        return q

    @staticmethod
    def packet_bytes(packet):
        # header 4 x int32, log-odds as int8 (enough precision), swept as bits,
        # observation times (if sent): a 4-byte block time plus one byte of age per cell
        return sum(16 + p[4].size + (p[5].size + 7) // 8 + (4 + p[6].size if len(p) > 6 and p[6] is not None else 0)
                   for p in packet)


def sync_pair(a: TeamMap, b: TeamMap, a_thinks_b=None, b_thinks_a=None):
    """Anti-entropy exchange between two nodes in radio contact. Returns (bytes, records).

    Each side first sends the entries of its version table that changed since the other last
    heard it (a_thinks_b is a's record of b's table, None on first contact = full table).
    Then each sends exactly the blocks the other is missing. No block is sent twice to the
    same node, even when it already arrived through a third drone.
    """
    first = a_thinks_b is None
    n_diff_b = b.version.size if first else int((b.version != a_thinks_b).sum())
    n_diff_a = a.version.size if first else int((a.version != b_thinks_a).sum())
    pa = a.packet(a.blocks_newer_than(b.version))
    pb = b.packet(b.blocks_newer_than(a.version))
    b.apply(pa)
    a.apply(pb)
    a_thinks_b = b.version.copy()
    b_thinks_a = a.version.copy()
    table = 6 * (n_diff_a + n_diff_b) + 16        # (block id, version) per changed entry
    return TeamMap.packet_bytes(pa) + TeamMap.packet_bytes(pb) + table, a_thinks_b, b_thinks_a
