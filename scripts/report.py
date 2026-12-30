"""Collect every batch run into docs/results.md and plots in docs/.  python scripts/report.py"""
import glob, json, os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")


def load():
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "2026*"))):
        sp, ep = os.path.join(d, "summary.json"), os.path.join(d, "episodes.jsonl")
        if not (os.path.exists(sp) and os.path.exists(ep)):
            continue
        s = json.load(open(sp))
        rows = [json.loads(l) for l in open(ep)]
        out[s.get("config", os.path.basename(d))] = {"summary": s, "rows": rows, "dir": os.path.basename(d)}
    return out          # later runs of the same config overwrite earlier ones


def mean_curve(rows, key, t_max=600, step=5):
    ts = np.arange(0, t_max + 1, step)
    ys = []
    for r in rows:
        c = r.get("curves")
        if not c:
            return None, None
        t, y = np.array(c["t"]), np.array(c[key], float)
        # after the mission ends the value stays where it was
        ys.append(np.interp(ts, t, y, right=y[-1]))
    return ts, np.mean(ys, 0)


def fmt(v, pct=False, unit=""):
    if v is None:
        return "n/a"
    return f"{100 * v:.1f}%" if pct else f"{v:.0f}{unit}"


def row(name, R):
    s, rows = R["summary"], R["rows"]
    g = lambda k: s[k]["mean"] if isinstance(s.get(k), dict) else s.get(k)
    n90 = s["t_cov90"]["n"] if "t_cov90" in s else 0
    return (f"| {name} | {fmt(g('final_coverage'), True)} | {fmt(g('final_base_coverage'), True)} | "
            f"{fmt(s['victim_recall'], True)} | {fmt(s.get('recall_at_base'), True)} | "
            f"{fmt(g('t_cov90'), unit=' s')} ({n90}/{len(rows)}) | {fmt(g('t_base90'), unit=' s')} | "
            f"{fmt(g('victim_delivery_delay'), unit=' s')} | {g('collisions')} | {fmt(g('radio_kB') / 1024 if g('radio_kB') else None, unit=' MB')} |")


DRIFT_HEAD = ("| Setup | Coverage | Victims found | Position error (mean / max) | False walls in map | "
              "Victim position error | Crashes |\n|---|---|---|---|---|---|---|")


def drift_row(name, R):
    s = R["summary"]
    g = lambda k: s[k]["mean"] if isinstance(s.get(k), dict) else s.get(k)
    return (f"| {name} | {fmt(g('final_coverage'), True)} | {fmt(s['victim_recall'], True)} | "
            f"{g('pose_err_mean') or 0:.2f} / {g('pose_err_max') or 0:.2f} m | {fmt(g('map_false_occ'), True)} | "
            f"{(g('victim_loc_err') or 0):.2f} m | {g('collisions')} |")


HEAD = ("| Setup | Coverage | Base map | Victims found | Victims at base | 90% coverage | Base 90% | "
        "Report delay | Crashes | Radio |\n|---|---|---|---|---|---|---|---|---|---|")


ALLOC_HEAD = ("| Team | Shared maps only | + goal claims | + greedy auction |\n|---|---|---|---|")


def ms(R, key):
    if key not in R:
        return "n/a"
    v = R[key]["summary"]["t_cov90"]
    return f"{v['mean']:.0f} s +- {v['sem']:.0f}" if v.get("sem") is not None else f"{v['mean']:.0f} s"


def conflicts(R, key):
    return f"{R[key]['summary']['drone_conflict_steps']['mean']:.0f}" if key in R else "n/a"


def main():
    R = load()
    lines = ["# Results", "", "Each row is the mean over 8 seeded worlds (collapse 0.5, 10-minute limit) unless noted.",
             "'Base' is what the responders at the entry actually received over the radio.", ""]
    groups = [
        ("Team size (perfect radio, shared maps + shared goals)",
         [(f"{n} drone{'s' if n > 1 else ''}", f"batch-d{n}-perfect") for n in (1, 2, 4, 6)]),
        ("Coordination ablation (perfect radio)",
         [(f"{n} drones, {lab}", f"batch-d{n}-{tag}") for n in (2, 4, 6)
          for lab, tag in (("independent, no radio", "none"), ("shared maps only", "perfect-nocoord"),
                           ("shared maps + goals", "perfect"))]),
        ("Realistic radio through rubble (4 drones)",
         [("perfect radio", "batch-d4-perfect"), ("radio, explore only", "batch-d4-radio"),
          ("radio + fly back to report", "batch-d4-radio-report"),
          ("no radio, fly back to report", "batch-d4-none-report")]),
        ("Drone failures (4 drones, radio)",
         [("no failures", "batch-d4-radio-report"), ("1 fails, explore only", "batch-d4-radio-fail1"),
          ("1 fails + report trips", "batch-d4-radio-report-fail1"), ("2 fail, explore only", "batch-d4-radio-fail2"),
          ("2 fail + report trips", "batch-d4-radio-report-fail2")]),
        ("Radio harshness, loss per wall (4 drones)",
         [(f"{w} dB/wall{', report' if r else ''}", f"batch-d4-radio{'-report' if r else ''}" + (f"-wall{w}" if w != 12 else ""))
          for w in (8, 12, 16) for r in (False, True)]),
        ("Position drift (perfect radio unless noted)",
         [(f"{n} drone{'s' if n > 1 else ''}, {lab}", f"batch-d{n}-perfect{tag}") for n in (1, 4)
          for lab, tag in (("exact position", ""), ("drift, no scan matching", "-drift-nomatch"),
                           ("drift + scan matching", "-drift"), ("2x drift + scan matching", "-drift-bias0.15"))]
         + [("4 drones, radio + report, 2x drift + matching", "batch-d4-radio-report-drift-bias0.15")]),
        ("Relay drones vs report trips (radio, 12 dB per wall)",
         [("4 explorers", "relay-4e-0r"), ("4 explorers + report trips", "relay-4e-0r-report"),
          ("5 explorers + report trips", "relay-5e-0r-report"), ("4 explorers + 1 relay", "relay-4e-1r"),
          ("4 explorers + 2 relays", "relay-4e-2r")]),
        ("Single-drone search target ablation (16 worlds)",
         [("lidar map frontiers", "batch-d1-m1-lidaronly"), ("thermal-sweep frontiers", "batch-d1-m1-thermal")]),
    ]
    for title, items in groups:
        present = [(n, R[k]) for n, k in items if k in R]
        if not present:
            continue
        if title.startswith("Position drift"):
            lines += [f"## {title}", "", DRIFT_HEAD] + [drift_row(n, r) for n, r in present] + [""]
        else:
            lines += [f"## {title}", "", HEAD] + [row(n, r) for n, r in present] + [""]
    batt = [(e, R.get(f"batch-d4-perfect-batt{e}"), R.get(f"batch-d4-perfect-batt{e}-nosafe-noswap")) for e in (120, 180, 300)]
    if any(b for _, b, _ in batt):
        lines += ["## Battery limits (4 drones, perfect radio, 8 worlds)", "",
                  "With the rule, a drone turns back while the trip home still fits in its pack, gets a fresh pack at the entry (45 s) and relaunches. Without it, drones fly until empty.", "",
                  "| Pack | Coverage, with rule | Drones lost, with rule | Trips home | Coverage, no rule | Drones lost, no rule |",
                  "|---|---|---|---|---|---|"]
        for e, a, b in batt:
            ga = lambda k: a["summary"][k]["mean"] if a else None
            gb = lambda k: b["summary"][k]["mean"] if b else None
            f1 = lambda v: f"{v:.1f}" if v is not None else "n/a"
            lines.append(f"| {e} s | {fmt(ga('final_coverage'), True)} | {f1(ga('battery_deaths'))} of 4 | "
                         f"{f1(ga('battery_returns'))} | {fmt(gb('final_coverage'), True)} | {f1(gb('battery_deaths'))} of 4 |")
        lines.append("")
    rep = [(lab, R.get(k)) for lab, k in (("every warm blob counts (1 view, no score check)", "batch-d4-radio-hits1-th0"),
                                          ("3 views, no score check", "batch-d4-radio-hits3-th0"),
                                          ("3 views + person score above 0.55 (default)", "batch-d4-radio-hits3-th0.55"))]
    if any(r for _, r in rep):
        lines += ["## Victim reports without ground-truth ids (4 drones, radio, 8 worlds, 4 warm decoys per world)", "",
                  "| Confirmation rule | Recall at base | Precision at base | False reports per mission |", "|---|---|---|---|"]
        for lab, r in rep:
            if r:
                g = lambda k: r["summary"][k]["mean"]
                lines.append(f"| {lab} | {fmt(g('base_reports_recall'), True)} | {fmt(g('base_reports_precision'), True)} | {g('base_false_reports'):.2f} |")
        lines.append("")
    sc = [(n, R.get(f"scale-d{n}-perfect")) for n in (2, 4, 6, 8, 10)]
    if any(r for _, r in sc):
        lines += ["## Scaling (60 m x 45 m building, 14 victims, greedy auction, perfect radio, 8 worlds)", "",
                  "| Drones | 90% coverage | Victims found | Radio traffic | Traffic per drone | Wall time per mission |",
                  "|---|---|---|---|---|---|"]
        for n, r in sc:
            if r:
                g = lambda k: r["summary"][k]["mean"]
                mb = g("radio_kB") / 1024
                lines.append(f"| {n} | {g('t_cov90'):.0f} s | {fmt(r['summary']['victim_recall'], True)} | {mb:.0f} MB | "
                             f"{mb / n:.1f} MB | {g('wall_time_s'):.0f} s |")
        ch = R.get("scale-d8-perfect-changed")
        if ch:
            g = lambda k: ch["summary"][k]["mean"]
            lines += ["", f"With the publish threshold, 8 drones on this building send {g('radio_kB') / 1024:.0f} MB "
                          f"(90% coverage in {g('t_cov90'):.0f} s)."]
        lines.append("")
    bw = [(n, R.get(f"bw-d{n}-touch"), R.get(f"bw-d{n}-changed")) for n in (2, 4, 6)]
    if any(a or b for _, a, b in bw):
        lines += ["## Radio traffic: publish on every touch vs only real changes (40 m x 30 m, auction, 8 worlds)", "",
                  "| Drones | Traffic, every touch | Traffic, changed > 0.5 | Saved | 90% coverage (touch / changed) |",
                  "|---|---|---|---|---|"]
        for n, a, b in bw:
            if a and b:
                ga = lambda k: a["summary"][k]["mean"]
                gb = lambda k: b["summary"][k]["mean"]
                lines.append(f"| {n} | {ga('radio_kB') / 1024:.1f} MB | {gb('radio_kB') / 1024:.1f} MB | "
                             f"{100 * (1 - gb('radio_kB') / ga('radio_kB')):.0f}% | {ga('t_cov90'):.0f} s / {gb('t_cov90'):.0f} s |")
        lines.append("")
    if any(k.startswith("alloc-") for k in R):
        lines += ["## Task allocation (24 worlds, perfect radio): time to 90% coverage, mean +- standard error", "",
                  ALLOC_HEAD]
        for n in (2, 4, 6):
            lines.append(f"| {n} drones | {ms(R, f'alloc-d{n}-nocoord')} | {ms(R, f'alloc-d{n}-claims')} | "
                         f"{ms(R, f'alloc-d{n}-auction')} |")
        lines += ["", "Drone-to-drone close calls (sim steps with two drones under 0.45 m apart), same runs:", "",
                  ALLOC_HEAD]
        for n in (2, 4, 6):
            lines.append(f"| {n} drones | {conflicts(R, f'alloc-d{n}-nocoord')} | {conflicts(R, f'alloc-d{n}-claims')} | "
                         f"{conflicts(R, f'alloc-d{n}-auction')} |")
        lines.append("")
    # learned victim prior (paired over the same held-out buildings)
    pr = [(n, R.get(f"prior-d{n}-b0"), R.get(f"prior-d{n}-b3"), R.get(f"prior-d{n}-b3-oracle")) for n in (2, 4)]
    if any(b and c for _, b, c, _ in pr):
        lines += ["## Learned victim prior (24 held-out buildings, perfect radio): mean +- paired standard error", "",
                  "Seconds until half / three quarters / all of the victims are found. Differences are paired by building.", "",
                  "| Drones | Prior | Half found | 75% found | All found | 90% coverage |", "|---|---|---|---|---|---|"]
        for n, base, lp, orc in pr:
            if not (base and lp):
                continue
            for lab, run in (("none", base), ("learned (weight 3)", lp), ("perfect knowledge (upper bound)", orc)):
                if not run:
                    continue
                cells = []
                for k in ("t_vic50", "t_vic75", "t_all_victims", "t_cov90"):
                    bx = {r["seed"]: r[k] for r in base["rows"] if r.get(k) is not None}
                    rx = {r["seed"]: r[k] for r in run["rows"] if r.get(k) is not None}
                    common = sorted(set(bx) & set(rx))
                    if not common:
                        cells.append("n/a")
                        continue
                    m = np.mean([rx[c] for c in common])
                    if run is base:
                        cells.append(f"{m:.0f} s")
                    else:
                        d = np.array([rx[c] - bx[c] for c in common])
                        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
                        cells.append(f"{m:.0f} s ({d.mean():+.0f} +- {se:.0f})")
                lines.append(f"| {n} | {lab} | " + " | ".join(cells) + " |")
        tb = R.get("tight-d4-b0")
        if tb:
            lines += ["", "Big building (60 m x 45 m, 14 victims), 4 drones, only 150 s: not enough time to search it all.", "",
                      "| Prior | Victims found (of 14) | Area searched |", "|---|---|---|"]
            for lab, k in (("none", "tight-d4-b0"), ("learned (weight 1)", "tight-d4-b1"),
                           ("perfect knowledge (weight 1)", "tight-d4-b1-oracle")):
                if k not in R:
                    continue
                bx = {r["seed"]: r for r in tb["rows"]}
                rx = {r["seed"]: r for r in R[k]["rows"]}
                common = sorted(set(bx) & set(rx))
                v = np.mean([rx[c]["victims_found"] for c in common])
                a = np.mean([rx[c]["final_searched"] for c in common])
                if k == "tight-d4-b0":
                    lines.append(f"| {lab} | {v:.2f} | {100 * a:.0f}% |")
                else:
                    d = np.array([rx[c]["victims_found"] - bx[c]["victims_found"] for c in common])
                    lines.append(f"| {lab} | {v:.2f} ({d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f}) | {100 * a:.0f}% |")
            lines += ["", f"{len(common)} buildings (the rest of seeds 3000-3015 can't be generated at this size)."]
        ev = os.path.join(DOCS, "prior_eval.json")
        if os.path.exists(ev):
            e = json.load(open(ev))
            lines += ["", f"Ranking unswept cells near the mapped area on held-out buildings (ROC AUC): learned net "
                          f"{e['mlp']:.2f}, 'near clutter' feature alone {e['baseline_near_clutter']:.2f}, "
                          f"'near obstacles' {e['baseline_near_obstacles']:.2f}, random 0.50."]
        lines.append("")
    # aftershocks
    sh = [("No aftershock", "shock-d4-none"), ("Static map merge, replan on timer", "shock-d4-static-noblock"),
          ("Static merge + replan when the path is blocked", "shock-d4-static-block"),
          ("Time-aware merge, replan on timer", "shock-d4-recent-noblock"),
          ("Time-aware merge + replan when blocked", "shock-d4-recent-block")]
    if any(k in R for _, k in sh[1:]):
        lines += ["## Aftershocks (4 drones, perfect radio, 8 rubble piles fall at 90 s and 180 s, 25 buildings)", "",
                  "'Seen but still free' counts surface cells of new rubble that some drone's lidar has seen since "
                  "they fell, yet the merged team map still calls free at the end (the team had the evidence and "
                  "ignored it). 'Never re-seen' are the rest: no one flew back past them.", "",
                  "| Setup | Coverage | Victims found | Missions with an impact | Impacts (steps in contact) | Seen but still free | Never re-seen, shown free | All drones home | Radio |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for lab, k in sh:
            if k not in R:
                continue
            S = R[k]["summary"]
            g = lambda f: S[f]["mean"] if S.get(f) and S[f]["mean"] is not None else 0
            seen = g('stale_seen_final')
            tot = g('rubble_seen_final')
            lines.append(f"| {lab} | {100 * g('final_coverage'):.1f}% | {100 * S['victim_recall']:.1f}% | "
                         f"{sum(r.get('crash_events', 0) > 0 for r in R[k]['rows'])} of {len(R[k]['rows'])} | "
                         f"{g('crash_events'):.2f} ({g('collisions'):.1f}) | {seen:.1f} of {tot:.1f} cells ({100 * seen / max(tot, 1e-9):.0f}%) | "
                         f"{g('stale_free_final') - seen:.0f} | {100 * S['landed_rate']:.0f}% | {g('radio_kB') / 1024:.0f} MB |")
        lines.append("")
    open(os.path.join(DOCS, "results.md"), "w").write("\n".join(lines))

    # plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for n in (1, 2, 4, 6):
        k = f"batch-d{n}-perfect"
        if k in R:
            ts, y = mean_curve(R[k]["rows"], "coverage")
            if ts is not None:
                axes[0].plot(ts, y, label=f"{n} drone{'s' if n > 1 else ''}")
            ts, y = mean_curve(R[k]["rows"], "victims")
            if ts is not None:
                axes[1].plot(ts, y / 8, label=f"{n} drone{'s' if n > 1 else ''}")
    axes[0].set(title="Coverage vs time (perfect radio)", xlabel="time (s)", ylabel="share of reachable area", ylim=(0, 1.02))
    axes[1].set(title="Victims found vs time", xlabel="time (s)", ylabel="share of victims", ylim=(0, 1.02))
    for a in axes:
        a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(DOCS, "team_size.png"), dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for lab, k in (("perfect radio", "batch-d4-perfect"), ("radio, explore only", "batch-d4-radio"),
                   ("radio + report trips", "batch-d4-radio-report"), ("no radio + report trips", "batch-d4-none-report"),
                   ("radio, 2 failures + report trips", "batch-d4-radio-report-fail2"),
                   ("radio + 2 relay drones", "relay-4e-2r")):
        if k in R:
            ts, y = mean_curve(R[k]["rows"], "base_coverage")
            if ts is not None:
                axes[0].plot(ts, y, label=lab)
            ts, y = mean_curve(R[k]["rows"], "victims_at_base")
            if ts is not None:
                axes[1].plot(ts, y / 8, label=lab)
    axes[0].set(title="Map the responders have (4 drones)", xlabel="time (s)", ylabel="base map coverage", ylim=(0, 1.02))
    axes[1].set(title="Victims reported to the responders", xlabel="time (s)", ylabel="share of victims", ylim=(0, 1.02))
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(DOCS, "comms.png"), dpi=110); plt.close(fig)
    print(open(os.path.join(DOCS, "results.md")).read())


if __name__ == "__main__":
    main()
