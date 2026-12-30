"""Record a demo video of one mission.

  python scripts/demo.py --seed 3 --drones 4 --comms radio --report --fail 1:80 --drift
"""
import argparse, dataclasses, os

from common import new_run, save_json, index_add
from swarmsim.world import WorldConfig
from swarmsim.sim import SimConfig, run_episode
from swarmsim.agent import DroneConfig, BatteryConfig
from swarmsim.comms import CommsConfig
from swarmsim.localization import LocalizationConfig
from swarmsim.render import summary_png, video

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--drones", type=int, default=4)
ap.add_argument("--comms", default="radio")
ap.add_argument("--report", action="store_true")
ap.add_argument("--fail", action="append", default=[], help="drone:time, e.g. 1:80")
ap.add_argument("--drift", action="store_true")
ap.add_argument("--relays", type=int, default=0)
ap.add_argument("--battery", type=float, default=None)
ap.add_argument("--auction", action="store_true")
ap.add_argument("--fps", type=int, default=20)
a = ap.parse_args()

fails = tuple((int(x.split(":")[0]), float(x.split(":")[1])) for x in a.fail)
wc = WorldConfig(seed=a.seed)
sc = SimConfig(n_drones=a.drones, seed=a.seed, comms=CommsConfig(model=a.comms), failures=fails, n_relays=a.relays)
dc = DroneConfig(report_policy="return" if a.report else "none", loc=LocalizationConfig(drift=a.drift),
                 allocation="auction" if a.auction else "claims",
                 battery=BatteryConfig(enabled=a.battery is not None, endurance=a.battery or 300.0))
run_id, path = new_run(f"demo-d{a.drones}-{a.comms}", {"world": dataclasses.asdict(wc), "sim": dataclasses.asdict(sc),
                                                       "report": a.report, "drift": a.drift})
res = run_episode(wc, sc, dc, record=True, progress=True)
save_json(os.path.join(path, "metrics.json"), res["metrics"])
summary_png(res, os.path.join(path, "summary.png"))
video(res, os.path.join(path, "demo.mp4"), fps=a.fps)
index_add({"run_id": run_id, **res["metrics"]})
print(run_id, res["metrics"])
