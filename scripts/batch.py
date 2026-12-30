"""Run many seeds in parallel and summarize.  python scripts/batch.py --seeds 0-7 --drones 1 [--lidar-only]"""
import argparse, dataclasses, json, os, statistics as st, sys
from multiprocessing import Pool

from common import new_run, save_json, index_add
from swarmsim.world import WorldConfig
from swarmsim.sim import SimConfig, run_episode
from swarmsim.agent import DroneConfig, BatteryConfig
from swarmsim.tracks import TrackConfig
from swarmsim.comms import CommsConfig
from swarmsim.localization import LocalizationConfig

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0-7")
ap.add_argument("--drones", type=int, default=1)
ap.add_argument("--collapse", type=float, default=0.5)
ap.add_argument("--t-max", type=float, default=600)
ap.add_argument("--lidar-only", action="store_true", help="frontiers from the lidar map only (ablation)")
ap.add_argument("--comms", default="perfect", choices=["perfect", "none", "radio"])
ap.add_argument("--no-coord", action="store_true", help="share maps but not goals (ablation)")
ap.add_argument("--auction", action="store_true", help="greedy auction instead of goal claims")
ap.add_argument("--report", action="store_true", help="fly back toward the base to deliver victim reports")
ap.add_argument("--fail-k", type=int, default=0, help="this many drones fail at random times in 30-150 s")
ap.add_argument("--wall-db", type=float, default=None, help="radio loss per wall crossed")
ap.add_argument("--drift", action="store_true", help="odometry drift (milestone 4)")
ap.add_argument("--no-match", action="store_true", help="with --drift: turn scan matching off")
ap.add_argument("--bias", type=float, default=None, help="with --drift: max odometry velocity bias (m/s)")
ap.add_argument("--battery", type=float, default=None, help="pack endurance in seconds (battery model on)")
ap.add_argument("--no-safe-return", action="store_true", help="with --battery: no turn-back rule (ablation)")
ap.add_argument("--no-swap", action="store_true", help="with --battery: no pack swap and relaunch")
ap.add_argument("--min-hits", type=int, default=None, help="detections needed to confirm a victim report")
ap.add_argument("--score-th", type=float, default=None, help="mean person score needed to confirm")
ap.add_argument("--relays", type=int, default=0, help="how many of the drones act as radio relays")
ap.add_argument("--width", type=float, default=40.0, help="building site width in meters")
ap.add_argument("--height", type=float, default=30.0)
ap.add_argument("--victims", type=int, default=8)
ap.add_argument("--min-reach", type=float, default=0.35, help="reject worlds with less reachable floor")
ap.add_argument("--sync-tol", default="0.5", help="publish a map block only when a cell moved this much; 'none' = every touch")
ap.add_argument("--aftershock", default="", help="comma-separated times (s) of aftershocks, e.g. 90,180")
ap.add_argument("--piles", type=int, default=6, help="rubble piles per aftershock")
ap.add_argument("--static-map", action="store_true", help="with --aftershock: keep the static-world map merge")
ap.add_argument("--no-replan-block", action="store_true", help="with --aftershock: don't replan when the path gets blocked")
ap.add_argument("--oracle-prior", action="store_true", help="with --prior: use the true victim spots (upper bound)")
ap.add_argument("--prior", type=float, default=0.0, help="weight of the learned victim prior (0 = off)")
ap.add_argument("--skip-bad", action="store_true", help="skip seeds whose building can't be generated")
ap.add_argument("--name", default=None)
a = ap.parse_args()
lo, hi = map(int, a.seeds.split("-"))
seeds = list(range(lo, hi + 1))
if a.skip_bad:
    from swarmsim.world import WorldConfig as _WC, generate_world as _gen
    def _ok(sd):
        try:
            _gen(_WC(seed=sd, collapse=a.collapse, width=a.width, height=a.height,
                     n_victims=a.victims, min_reachable=a.min_reach))
            return True
        except RuntimeError:
            print(f"seed {sd}: no connected world, skipped", file=sys.stderr)
            return False
    seeds = [sd for sd in seeds if _ok(sd)]


def one(seed):
    import numpy as np
    lc = LocalizationConfig(drift=a.drift, scan_match=not a.no_match)
    if a.bias is not None:
        lc.bias_max = a.bias
    dc = DroneConfig(search_aware=not a.lidar_only, coordinate=not a.no_coord,
                     allocation="auction" if a.auction else "claims",
                     report_policy="return" if a.report else "none", loc=lc,
                     battery=BatteryConfig(enabled=a.battery is not None, endurance=a.battery or 300.0,
                                           safe_return=not a.no_safe_return,
                                           swap_time=None if a.no_swap else 45.0))
    dc.prior_beta = a.prior
    dc.prior_source = "oracle" if a.oracle_prior else "learned"
    if a.aftershock:
        dc.fusion = "sum" if a.static_map else "recent"
        dc.replan_on_block = not a.no_replan_block
    dc.sync_tol = None if a.sync_tol == "none" else float(a.sync_tol)
    if a.min_hits is not None:
        dc.tracks.min_hits = a.min_hits
    if a.score_th is not None:
        dc.tracks.score_threshold = a.score_th
    cc = CommsConfig(model=a.comms)
    if a.wall_db is not None:
        cc.wall_dB = a.wall_db
    frng = np.random.default_rng([seed, 4242])
    who = frng.choice(a.drones, size=min(a.fail_k, a.drones), replace=False)
    fails = tuple((int(i), float(frng.uniform(30, 150))) for i in who)
    r = run_episode(WorldConfig(seed=seed, collapse=a.collapse, width=a.width, height=a.height,
                                n_victims=a.victims, min_reachable=a.min_reach),
                    SimConfig(n_drones=a.drones, t_max=a.t_max, seed=seed, comms=cc, failures=fails,
                              n_relays=a.relays,
                              aftershocks=tuple(float(x) for x in a.aftershock.split(",") if x),
                              aftershock_piles=a.piles), dc)
    ser = r["series"][::5]                    # every 5 s, for mean curves
    curves = {k: [row[k] for row in ser] for k in ("t", "coverage", "base_coverage", "victims", "victims_at_base", "stale_free")
              if k in ser[0]}
    return {"seed": seed, **r["metrics"], "curves": curves}


if __name__ == "__main__":
    cfg = vars(a)
    tag = (f"batch-d{a.drones}-{a.comms}{'-nocoord' if a.no_coord else ''}{'-auction' if a.auction else ''}{'-lidaronly' if a.lidar_only else ''}"
           f"{'-report' if a.report else ''}{f'-fail{a.fail_k}' if a.fail_k else ''}"
           f"{f'-wall{a.wall_db:g}' if a.wall_db is not None else ''}"
           f"{(f'-batt{a.battery:g}' + ('-nosafe' if a.no_safe_return else '') + ('-noswap' if a.no_swap else '')) if a.battery else ''}"
           f"{f'-hits{a.min_hits}' if a.min_hits is not None else ''}{f'-th{a.score_th:g}' if a.score_th is not None else ''}"
           f"{f'-relays{a.relays}' if a.relays else ''}{f'-prior{a.prior:g}' if a.prior else ''}{'-oracle' if a.oracle_prior else ''}"
           f"{('-shock' + a.aftershock.replace(',', '_') + f'p{a.piles}' + ('-static' if a.static_map else '') + ('-noblock' if a.no_replan_block else '')) if a.aftershock else ''}"
           f"{('-drift' + ('-nomatch' if a.no_match else '') + (f'-bias{a.bias:g}' if a.bias is not None else '')) if a.drift else ''}")
    run_id, path = new_run(a.name or tag, cfg)
    with Pool(min(4, len(seeds))) as p:
        rows = p.map(one, seeds)
    with open(os.path.join(path, "episodes.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    def agg(k):
        v = [r[k] for r in rows if r[k] is not None]
        return {"mean": round(st.mean(v), 3) if v else None, "n": len(v),
                "sem": round(st.stdev(v) / len(v) ** 0.5, 3) if len(v) > 1 else None}
    summ = {k: agg(k) for k in ["final_coverage", "final_searched", "final_base_coverage", "victims_found",
                                 "victims_at_base", "t_cov50", "t_cov90", "t_base90", "t_vic50", "t_vic75", "t_all_victims",
                                 "t_all_at_base", "collisions", "crash_events", "drone_conflict_steps", "distance_m",
                                 "radio_kB", "report_trips", "mean_links", "victim_delivery_delay",
                                 "battery_returns", "relaunches", "battery_deaths",
                                 "reports_recall", "reports_precision", "base_reports_recall",
                                 "base_reports_precision", "base_false_reports",
                                 "pose_err_mean", "pose_err_max", "stale_free_final", "stale_free_peak", "stale_seen_final", "rubble_seen_final", "path_blocked_replans", "map_false_occ", "victim_loc_err",
                                 "sim_time", "wall_time_s"]}
    summ["config"] = a.name or tag
    summ["victim_recall"] = round(sum(r["victims_found"] for r in rows) / sum(r["victims_total"] for r in rows), 3)
    summ["recall_at_base"] = round(sum(r["victims_at_base"] for r in rows) / sum(r["victims_total"] for r in rows), 3)
    summ["landed_rate"] = round(sum(r["all_landed"] for r in rows) / len(rows), 3)
    save_json(os.path.join(path, "summary.json"), summ)
    index_add({"run_id": run_id, "summary": summ})
    print(run_id)
    for r in rows:
        print(f"seed {r['seed']}: cov {r['final_coverage']:.3f} swept {r['final_searched']:.3f} "
              f"victims {r['victims_found']}/{r['victims_total']} coll {r['collisions']} "
              f"t {r['sim_time']} landed {r['all_landed']} wall {r['wall_time_s']}s")
    print(json.dumps(summ, indent=1))
