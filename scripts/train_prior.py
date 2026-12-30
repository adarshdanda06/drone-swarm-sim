"""Train the victim prior from maps that drones actually built.

  python scripts/train_prior.py [--train 1000-1039] [--test 2000-2011] [--drones 2] [--t-max 150]

1. Fly a short mission in each training building (no prior), recording the team map every 10 s.
2. At each snapshot, sample cells the thermal camera hasn't swept yet. Label each one 1 if a
   victim is within 1.5 m. Those are the cells the prior has to rank.
3. Train the MLP, then score it on held-out buildings with ROC AUC, against two hand-made
   baselines: "near obstacles" (occupied density) and "near clutter" (corner density).
Writes swarmsim/models/victim_prior.npz and docs/prior_eval.json.
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarmsim.world import WorldConfig
from swarmsim.sim import SimConfig, run_episode, team_state
from swarmsim.agent import DroneConfig
from swarmsim.mapping import OCC, UNKNOWN
from scipy import ndimage
from swarmsim import prior as P

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="1000-1039")
ap.add_argument("--test", default="2000-2011")
ap.add_argument("--drones", type=int, default=2)
ap.add_argument("--t-max", type=float, default=150)
ap.add_argument("--every", type=float, default=10.0)
ap.add_argument("--neg-per-snap", type=int, default=400)
ap.add_argument("--label-radius", type=float, default=1.5)
ap.add_argument("--hidden", type=int, default=16)
ap.add_argument("--cache", action="store_true", help="reuse collected maps from /tmp")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--band", type=float, default=2.0, help="m beyond the mapped area that counts as a candidate")
a = ap.parse_args()


def seeds(s):
    lo, hi = map(int, s.split("-"))
    return list(range(lo, hi + 1))


def collect(seed):
    """Run one mission and return sampled (features, label) rows from its snapshots."""
    rng = np.random.default_rng([seed, 77])
    Xs, ys = [], []
    nxt = [a.every]

    def hook(t, drones, world):
        if t < nxt[0]:
            return
        nxt[0] += a.every
        state = team_state(drones).state()
        swept = np.logical_or.reduce([d.team.swept_any() for d in drones])
        # the cells a planner actually has to rank: unswept, but near what the team has mapped
        # (deep unknown has no evidence either way, and the prior can't help there)
        known = state != UNKNOWN
        near_known = ndimage.binary_dilation(known, iterations=int(a.band / world.res))
        cand = world.footprint & (state != OCC) & ~swept & near_known
        lab = P.victim_labels(state.shape, world.res, world.victims, a.label_radius)
        F = P.features(state, world.res)
        pos = np.argwhere(cand & lab)
        neg = np.argwhere(cand & ~lab)
        if len(pos) == 0 or len(neg) == 0:
            return
        neg = neg[rng.choice(len(neg), min(a.neg_per_snap, len(neg)), replace=False)]
        pos = pos[rng.choice(len(pos), min(len(pos), a.neg_per_snap // 4), replace=False)]
        rc = np.concatenate([pos, neg])
        Xs.append(F[rc[:, 0], rc[:, 1]])
        ys.append(np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)])

    run_episode(WorldConfig(seed=seed), SimConfig(n_drones=a.drones, t_max=a.t_max, seed=seed),
                DroneConfig(), hook=hook)
    if not Xs:
        return np.zeros((0, len(P.FEATURE_NAMES)), np.float32), np.zeros(0, bool)
    return np.concatenate(Xs), np.concatenate(ys)


def gather(ss):
    with Pool(4) as p:
        parts = p.map(collect, ss)
    return np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts])


if __name__ == "__main__":
    t0 = time.time()
    cache = f"/tmp/prior_data_{a.train}_{a.test}_{a.drones}_{a.t_max}_{a.band}.npz"
    if a.cache and os.path.exists(cache):
        z = np.load(cache)
        Xtr, ytr, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]
    else:
        Xtr, ytr = gather(seeds(a.train))
        Xte, yte = gather(seeds(a.test))
        np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    print(f"train {len(ytr)} cells ({ytr.mean():.1%} positive), test {len(yte)} ({yte.mean():.1%}), "
          f"collected in {time.time() - t0:.0f} s", flush=True)
    net = P.train(Xtr, ytr, n_hidden=a.hidden, epochs=a.epochs)
    names = P.FEATURE_NAMES
    res = {
        "mlp": P.auc(net.predict(Xte), yte),
        "baseline_near_obstacles": P.auc(Xte[:, names.index("occ@1.2m")], yte),
        "baseline_near_clutter": P.auc(Xte[:, names.index("clutter@1.2m")], yte),
        "baseline_random": 0.5,
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "train_seeds": a.train, "test_seeds": a.test, "label_radius_m": a.label_radius,
        "hidden": a.hidden, "drones": a.drones, "t_max": a.t_max,
    }
    # one-feature-dropped importance: how much test AUC falls when a feature is replaced by its mean
    imp = {}
    for i, n in enumerate(names):
        X2 = Xte.copy()
        X2[:, i] = Xtr[:, i].mean()
        imp[n] = round(res["mlp"] - P.auc(net.predict(X2), yte), 4)
    res["feature_importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    for k in ("mlp", "baseline_near_obstacles", "baseline_near_clutter"):
        res[k] = round(res[k], 4)
    net.save(P.MODEL_PATH)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json.dump(res, open(os.path.join(root, "docs", "prior_eval.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
