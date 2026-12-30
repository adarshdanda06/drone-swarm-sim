"""Victim report tracking and battery logic.  python -m pytest -q tests"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarmsim.tracks import TrackConfig, TrackSet, score_reports


def test_track_needs_several_consistent_views():
    ts = TrackSet(TrackConfig(min_hits=3, score_threshold=0.55), 0)
    ts.add(np.array([5.0, 5.0]), 0.8, 1.0)
    ts.add(np.array([5.1, 5.0]), 0.8, 1.1)
    assert ts.confirmed() == []
    ts.add(np.array([4.9, 5.1]), 0.8, 1.2)
    assert len(ts.confirmed()) == 1 and ts.confirmed()[0]["t_confirm"] == 1.2


def test_low_score_blob_is_never_confirmed():
    ts = TrackSet(TrackConfig(min_hits=3, score_threshold=0.55), 0)
    for k in range(10):
        ts.add(np.array([1.0, 1.0]), 0.4, float(k))
    assert ts.confirmed() == []


def test_merging_the_same_track_twice_does_not_double_count():
    a, b = TrackSet(TrackConfig(), 0), TrackSet(TrackConfig(), 1)
    for k in range(4):
        a.add(np.array([2.0, 2.0]), 0.7, float(k))
    b.merge_from(a, 5.0)
    b.merge_from(a, 6.0)
    assert len(b.tracks) == 1 and b.tracks[0]["n"] == 4


def test_scoring_counts_false_reports():
    class W:
        victims = np.array([[1.0, 1.0], [10.0, 10.0]])
    trs = [{"xy": np.array([1.2, 1.0]), "t_confirm": 1.0}, {"xy": np.array([5.0, 5.0]), "t_confirm": 2.0}]
    s = score_reports(trs, W())
    assert s["tp"] == 1 and s["fp"] == 1 and s["recall"] == 0.5 and s["precision"] == 0.5


def test_battery_drone_turns_back_and_never_dies_in_a_short_mission():
    from swarmsim.world import WorldConfig
    from swarmsim.sim import SimConfig, run_episode
    from swarmsim.agent import DroneConfig, BatteryConfig
    r = run_episode(WorldConfig(seed=1), SimConfig(n_drones=1, seed=1, t_max=200),
                    DroneConfig(battery=BatteryConfig(enabled=True, endurance=90, swap_time=None)))
    m = r["metrics"]
    assert m["battery_returns"] == 1 and m["battery_deaths"] == 0 and m["all_landed"]
