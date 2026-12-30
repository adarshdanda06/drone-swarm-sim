"""Property tests for map sharing: however messages are delayed, duplicated, reordered or lost,
once nodes can talk again every node ends up with exactly every owner's latest layer.
python -m pytest -q tests"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarmsim.mapping import OccupancyMap
from swarmsim.teammap import TeamMap, sync_pair


def run_scenario(seed, n=4, steps=300, shape=(30, 40), tol=None):
    rng = np.random.default_rng(seed)
    maps = [OccupancyMap(shape, 0.2) for _ in range(n)]
    T = [TeamMap(i, n, maps[i], tol=tol) for i in range(n)]
    inflight = []                                  # (receiver, packet) messages on the "air"
    for _ in range(steps):
        ev = rng.random()
        if ev < 0.45:                              # an owner observes something
            i = int(rng.integers(n))
            k = int(rng.integers(1, 20))
            r, c = rng.integers(0, shape[0], k), rng.integers(0, shape[1], k)
            maps[i].lo[r, c] = rng.normal(0, 2, k).astype(np.float32)
            T[i].swept[i][r, c] = True
            T[i].mark_own(r * shape[1] + c)
        elif ev < 0.8:                             # someone sends what it thinks a peer lacks
            a, b = rng.choice(n, 2, replace=False)
            blocks = T[a].blocks_newer_than(T[b].version if rng.random() < 0.5 else np.zeros_like(T[b].version))
            if len(blocks):
                keep = rng.random(len(blocks)) < 0.7   # lossy link: some blocks never arrive
                inflight.append((b, T[a].packet(blocks[keep])))
        else:                                      # deliver a random in-flight message (any order)
            if inflight:
                j = int(rng.integers(len(inflight)))
                b, pk = inflight[j]
                T[b].apply(pk)
                if rng.random() < 0.3:             # duplicate delivery
                    T[b].apply(pk)
                else:
                    inflight.pop(j)
    # stale messages from long ago arrive after newer data: must be ignored
    for b, pk in inflight:
        T[b].apply(pk)
    # the radio comes back: a few rounds of anti-entropy over a chain (no all-to-all needed)
    for _ in range(n):
        for i in range(n - 1):
            sync_pair(T[i], T[i + 1])
    return maps, T


def test_all_nodes_converge_to_every_owners_latest_layer():
    for seed in range(25):
        maps, T = run_scenario(seed, tol=None if seed % 2 else 0.5)
        if seed % 2:                               # publishing on every touch: published == live
            for o in range(len(T)):
                assert np.array_equal(T[o].pub, maps[o].lo)
        for node in T:
            for owner in range(len(T)):
                if owner == node.me:
                    continue
                # everyone ends with exactly what the owner last published
                assert np.array_equal(node.lo[owner], T[owner].pub), (seed, node.me, owner)
                assert np.array_equal(node.swept[owner], T[owner].pub_swept), (seed, node.me, owner)
            assert np.array_equal(node.version, T[0].version)


def test_fused_maps_identical_after_convergence():
    maps, T = run_scenario(7, n=5)                 # tol None: everyone ends with the same live data
    f0 = T[0].fused().lo
    for node in T[1:]:
        assert np.array_equal(node.fused().lo, f0)


def test_publish_threshold_skips_tiny_changes():
    m = OccupancyMap((20, 20), 0.2)
    t = TeamMap(0, 2, m, tol=0.5)
    m.lo[3, 3] = 0.3
    t.mark_own([3 * 20 + 3])
    assert t.version[0].max() == 0                 # below threshold: not published
    m.lo[3, 3] = 0.9
    t.mark_own([3 * 20 + 3])
    assert t.version[0, 0, 0] > 0 and t.pub[3, 3] == np.float32(0.9)
