"""Turning warm blobs into victim reports, without knowing which blob is which object.

Each detection either joins the nearest track within `gate` meters (its position is averaged
in) or starts a new track. A track becomes a confirmed victim report once it has been seen
`min_hits` times and its average person score is above `score_threshold`. One glimpse of a
warm pipe should not send rescuers digging; three consistent views of a person-shaped heat
source should.

Tracks are shared over the radio like everything else: two tracks closer than `gate` are the
same object and get merged (weighted by hits). Every track keeps the ids of the detections in
it so merging the same track twice never double counts.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackConfig:
    gate: float = 1.0
    min_hits: int = 3
    score_threshold: float = 0.55


class TrackSet:
    def __init__(self, cfg: TrackConfig, owner):
        self.cfg = cfg
        self.owner = owner
        self.tracks = []          # dicts: xy, n, score_sum, t_first, t_confirm, dets(set)
        self._det = 0

    def add(self, xy, score, t, truth=None):
        self._det += 1
        did = (self.owner, self._det)
        tr = self._nearest(xy)
        if tr is None:
            tr = {"xy": np.array(xy, float), "n": 0, "score_sum": 0.0, "t_first": t, "t_confirm": None,
                  "dets": set()}
            self.tracks.append(tr)
        tr["xy"] = (tr["xy"] * tr["n"] + xy) / (tr["n"] + 1)
        tr["n"] += 1
        tr["score_sum"] += score
        tr["dets"].add(did)
        self._check(tr, t)

    def _nearest(self, xy):
        best, bd = None, self.cfg.gate
        for tr in self.tracks:
            d = np.linalg.norm(tr["xy"] - xy)
            if d < bd:
                best, bd = tr, d
        return best

    def _check(self, tr, t):
        if tr["t_confirm"] is None and tr["n"] >= self.cfg.min_hits \
                and tr["score_sum"] / tr["n"] >= self.cfg.score_threshold:
            tr["t_confirm"] = t

    def merge_from(self, other: "TrackSet", t):
        for o in other.tracks:
            tr = self._nearest(o["xy"])
            if tr is None:
                self.tracks.append({"xy": o["xy"].copy(), "n": o["n"], "score_sum": o["score_sum"],
                                    "t_first": o["t_first"], "t_confirm": o["t_confirm"],
                                    "dets": set(o["dets"])})
                continue
            new = o["dets"] - tr["dets"]
            if not new:
                continue
            # add only the detections this track hasn't counted yet (approximate by share)
            share = len(new) / max(1, len(o["dets"]))
            k = o["n"] * share
            tr["xy"] = (tr["xy"] * tr["n"] + o["xy"] * k) / (tr["n"] + k)
            tr["n"] += k
            tr["score_sum"] += o["score_sum"] * share
            tr["dets"] |= new
            if o["t_confirm"] is not None and (tr["t_confirm"] is None or o["t_confirm"] < tr["t_confirm"]):
                tr["t_confirm"] = o["t_confirm"]
            self._check(tr, t)
        self.consolidate()

    def consolidate(self):
        """Fold together tracks that drifted within `gate` of each other (same object reached
        through different relays)."""
        i = 0
        while i < len(self.tracks):
            a = self.tracks[i]
            j = i + 1
            while j < len(self.tracks):
                b = self.tracks[j]
                if np.linalg.norm(a["xy"] - b["xy"]) < self.cfg.gate:
                    new = b["dets"] - a["dets"]
                    share = len(new) / max(1, len(b["dets"]))
                    k = b["n"] * share
                    if k > 0:
                        a["xy"] = (a["xy"] * a["n"] + b["xy"] * k) / (a["n"] + k)
                        a["n"] += k
                        a["score_sum"] += b["score_sum"] * share
                    a["dets"] |= b["dets"]
                    for key in ("t_first", "t_confirm"):
                        if b[key] is not None and (a[key] is None or b[key] < a[key]):
                            a[key] = b[key]
                    self.tracks.pop(j)
                else:
                    j += 1
            i += 1

    def confirmed(self):
        return [tr for tr in self.tracks if tr["t_confirm"] is not None]


def score_reports(tracks, world, match_radius=1.0):
    """Greedy match confirmed tracks to true victims. Returns dict of TP, FP, recall, precision."""
    conf = sorted(tracks, key=lambda tr: tr["t_confirm"])
    used = set()
    tp = fp = 0
    for tr in conf:
        d = np.linalg.norm(world.victims - tr["xy"], axis=1)
        cand = [i for i in np.argsort(d) if d[i] < match_radius and i not in used]
        if cand:
            used.add(cand[0]); tp += 1
        else:
            fp += 1
    nv = len(world.victims)
    return {"tp": tp, "fp": fp, "recall": tp / nv if nv else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 1.0}
