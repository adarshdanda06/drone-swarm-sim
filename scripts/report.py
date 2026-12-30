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
                   ("radio, 2 failures + report trips", "batch-d4-radio-report-fail2")):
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
