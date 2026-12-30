"""Learned victim prior: where on a partial map are people likely to be?

A tiny neural net (one hidden layer, pure NumPy) looks at the neighborhood of each cell in the
team's map and outputs the probability that a victim is within `label_radius` of it. The planner
then weights unexplored area by that probability, so drones look in the likely places first.

Features are cheap filters over the map, at a few scales:
  occupied / free / unknown density at 0.6, 1.2 and 2.4 m, distance to the nearest obstacle,
  and "clutter" (obstacle cells that aren't part of a straight wall, so mostly debris).

Train it with scripts/train_prior.py, which records maps from real exploration runs on training
buildings and tests on held-out ones.

Honest caveat: the world generator hides victims near rubble (as rescuers expect, people shelter
in voids next to debris). The net learns that rule from partial maps; the interesting parts are
whether it learns it from what drones actually see, and how much the search speeds up.
"""
import os
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .mapping import UNKNOWN, FREE, OCC

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "victim_prior.npz")
SCALES = (0.6, 1.2, 2.4, 4.8)
FEATURE_NAMES = [f"{k}@{s}m" for s in SCALES for k in ("occ", "free", "unknown")] + \
                ["dist_to_obstacle"] + [f"clutter@{s}m" for s in SCALES]


def features(state: np.ndarray, res: float) -> np.ndarray:
    """(H, W, F) float32 features of a map state grid (UNKNOWN / FREE / OCC)."""
    occ = (state == OCC).astype(np.float32)
    free = (state == FREE).astype(np.float32)
    unk = (state == UNKNOWN).astype(np.float32)
    out = []
    for s in SCALES:
        k = int(round(2 * s / res)) | 1
        out += [ndimage.uniform_filter(occ, k), ndimage.uniform_filter(free, k), ndimage.uniform_filter(unk, k)]
    d = ndimage.distance_transform_edt(occ == 0) * res if occ.any() else np.full(occ.shape, 5.0, np.float32)
    out.append(np.minimum(d, 3.0).astype(np.float32) / 3.0)
    # clutter: obstacle cells that are not part of a long straight run. Walls in these buildings
    # are straight and axis-aligned, so what is left after removing straight runs is mostly
    # debris (and wall ends, which matter less).
    run = int(round(1.4 / res))
    straight = ndimage.binary_opening(occ > 0, np.ones((1, run), bool)) | \
        ndimage.binary_opening(occ > 0, np.ones((run, 1), bool))
    clutter = ((occ > 0) & ~straight).astype(np.float32)
    for s in SCALES:
        k = int(round(2 * s / res)) | 1
        out.append(ndimage.uniform_filter(clutter, k))
    return np.stack(out, -1).astype(np.float32)


def victim_labels(shape, res, victims_xy, radius):
    """Bool grid: cell is within `radius` m of a victim."""
    lab = np.zeros(shape, bool)
    if len(victims_xy):
        rc = (np.asarray(victims_xy)[:, ::-1] / res).astype(int)
        lab[rc[:, 0].clip(0, shape[0] - 1), rc[:, 1].clip(0, shape[1] - 1)] = True
        lab = ndimage.distance_transform_edt(~lab) * res <= radius
    return lab


@dataclass
class MLP:
    """F -> H (tanh) -> 1 (sigmoid). Inputs are standardized with the training mean and std."""
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    @classmethod
    def init(cls, n_in, n_hidden, rng, mu, sd):
        return cls(rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hidden)).astype(np.float32),
                   np.zeros(n_hidden, np.float32),
                   rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, 1)).astype(np.float32),
                   np.zeros(1, np.float32), mu.astype(np.float32), sd.astype(np.float32))

    def forward(self, X):
        Z = (X - self.mu) / self.sd
        H = np.tanh(Z @ self.W1 + self.b1)
        return Z, H, 1 / (1 + np.exp(-(H @ self.W2 + self.b2)[..., 0]))

    def predict(self, X):
        return self.forward(X)[2]

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, mu=self.mu, sd=self.sd)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(*(z[k] for k in ("W1", "b1", "W2", "b2", "mu", "sd")))


def train(X, y, n_hidden=16, epochs=60, lr=3e-3, batch=512, l2=1e-4, seed=0, log=print):
    """Plain minibatch Adam on binary cross-entropy, positives up-weighted to balance the classes."""
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = MLP.init(X.shape[1], n_hidden, rng, mu, sd)
    pos_w = (len(y) - y.sum()) / max(1, y.sum())
    m = [np.zeros_like(p) for p in net.params()]
    v = [np.zeros_like(p) for p in net.params()]
    step = 0
    for ep in range(epochs):
        idx = rng.permutation(len(y))
        tot = 0.0
        for s in range(0, len(y), batch):
            b = idx[s:s + batch]
            Z, H, p = net.forward(X[b])
            w = np.where(y[b], pos_w, 1.0)
            tot += float(-(w * (y[b] * np.log(p + 1e-7) + (1 - y[b]) * np.log(1 - p + 1e-7))).sum())
            g = (w * (p - y[b]))[:, None] / len(b)          # dLoss/dlogit
            gW2 = H.T @ g + l2 * net.W2
            gb2 = g.sum(0)
            dH = (g @ net.W2.T) * (1 - H ** 2)
            gW1 = Z.T @ dH + l2 * net.W1
            gb1 = dH.sum(0)
            step += 1
            for i, (p_, g_) in enumerate(zip(net.params(), (gW1, gb1, gW2, gb2))):
                m[i] = 0.9 * m[i] + 0.1 * g_
                v[i] = 0.999 * v[i] + 0.001 * g_ ** 2
                p_ -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        if log and (ep % 10 == 0 or ep == epochs - 1):
            log(f"epoch {ep:3d} loss {tot / len(y):.4f}")
    return net


def auc(score, y):
    """Area under the ROC curve (rank statistic, ties averaged)."""
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks over ties
    s_sorted = score[order]
    _, start, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    for st, c in zip(start, counts):
        if c > 1:
            ranks[order[st:st + c]] = st + (c + 1) / 2
    npos = y.sum()
    nneg = len(y) - npos
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


class VictimPrior:
    """What the planner calls: a probability map over the grid for the current team map."""

    def __init__(self, net: MLP, res):
        self.net, self.res = net, res

    @classmethod
    def load(cls, res, path=MODEL_PATH):
        return cls(MLP.load(path), res)

    def __call__(self, state):
        F = features(state, self.res)
        p = self.net.predict(F.reshape(-1, F.shape[-1])).reshape(state.shape)
        p[state == OCC] = 0.0
        return p
