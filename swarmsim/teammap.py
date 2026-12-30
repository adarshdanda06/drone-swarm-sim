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
"""
import numpy as np

from .mapping import OccupancyMap


class TeamMap:
    BLOCK = 10

    def __init__(self, me, n, own: OccupancyMap, shape=None, res=None, tol=None):
        """tol: publish a block only when some cell moved more than `tol` in log-odds (or newly
        got swept) since the version teammates last got. None publishes on every touch."""
        H, W = own.shape if own is not None else shape
        self.me, self.n = me, n
        self.res = own.res if own is not None else res
        self.shape = (H, W)
        self.lo = np.zeros((n, H, W), dtype=np.float32)
        self.swept = np.zeros((n, H, W), dtype=bool)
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

    # --- views ----------------------------------------------------------------
    def fused(self) -> OccupancyMap:
        if self._fused is None:
            m = OccupancyMap(self.shape, self.res)
            m.lo = np.clip(self.lo.sum(0), OccupancyMap.L_MIN, OccupancyMap.L_MAX)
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
            lo, sw = (self.pub, self.pub_swept) if o == self.me else (self.lo[o], self.swept[o])
            out.append((int(o), int(bi), int(bj), int(self.version[o, bi, bj]), lo[sl].copy(), sw[sl].copy()))
        return out

    def apply(self, packet):
        B = self.BLOCK
        changed = False
        for o, bi, bj, ver, lo, sw in packet:
            if o == self.me or ver <= self.version[o, bi, bj]:
                continue
            sl = (slice(bi * B, (bi + 1) * B), slice(bj * B, (bj + 1) * B))
            self.lo[o][sl] = lo
            self.swept[o][sl] = sw
            self.version[o, bi, bj] = ver
            changed = True
        if changed:
            self._fused = None
        return changed

    @staticmethod
    def packet_bytes(packet):
        # header 4 x int32, log-odds as int8 (enough precision), swept as bits
        return sum(16 + lo.size + (sw.size + 7) // 8 for _, _, _, _, lo, sw in packet)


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
