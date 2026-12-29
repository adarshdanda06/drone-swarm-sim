"""Milestone 1: one drone explores one rubble world.

  python scripts/run_single.py --seed 0 --collapse 0.5 --video
"""
import argparse, csv, dataclasses, os

from common import new_run, save_json, index_add
from swarmsim.world import WorldConfig
from swarmsim.sim import SimConfig, run_episode
from swarmsim.render import summary_png, video

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--collapse", type=float, default=0.5)
ap.add_argument("--drones", type=int, default=1)
ap.add_argument("--t-max", type=float, default=600)
ap.add_argument("--video", action="store_true")
a = ap.parse_args()

wc = WorldConfig(seed=a.seed, collapse=a.collapse)
sc = SimConfig(n_drones=a.drones, t_max=a.t_max, seed=a.seed)
run_id, path = new_run("single" if a.drones == 1 else f"team{a.drones}",
                       {"world": dataclasses.asdict(wc), "sim": dataclasses.asdict(sc)})
res = run_episode(wc, sc, record=a.video, progress=True)
save_json(os.path.join(path, "metrics.json"), res["metrics"])
with open(os.path.join(path, "series.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "coverage", "victims", "collisions", "distance"])
    for r in res["series"]:
        w.writerow([r["t"], r["coverage"], r["victims"], r["collisions"], r["distance"]])
summary_png(res, os.path.join(path, "summary.png"))
if a.video:
    video(res, os.path.join(path, "demo.mp4"))
index_add({"run_id": run_id, **res["metrics"]})
print(run_id)
for k, v in res["metrics"].items():
    print(f"  {k}: {v}")
