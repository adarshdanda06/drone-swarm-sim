"""Draw episodes: a static summary PNG and an MP4/GIF of the team map filling in."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter

from .mapping import FREE, OCC, UNKNOWN

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def _map_rgb(state, world):
    img = np.full(state.shape + (3,), 0.55)          # unknown: mid gray
    img[state == FREE] = 0.97
    img[state == OCC] = 0.1
    ghost = world.occ & (state == UNKNOWN)            # faint truth under unknown, for the viewer
    img[ghost] = 0.42
    return img


def draw_world(world, ax=None, title=None):
    ax = ax or plt.gca()
    img = np.ones(world.shape + (3,))
    img[world.occ] = 0.15
    img[world.rubble] = [0.45, 0.33, 0.22]
    img[world.reachable & ~world.occ] = [0.85, 0.93, 1.0]
    ext = [0, world.shape[1] * world.res, 0, world.shape[0] * world.res]
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
    ax.scatter(*world.victims.T, marker="X", s=80, c="red", edgecolors="k", label="victims")
    ax.scatter(*world.starts.T, marker="^", s=50, c="lime", edgecolors="k", label="take-off")
    ax.set_title(title or f"rubble world (seed {world.cfg.seed}, collapse {world.cfg.collapse})")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", fontsize=7)
    return ax


def summary_png(result, path):
    world, drones, series = result["world"], result["drones"], result["series"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    from .sim import team_state
    st = team_state(drones).state()
    ext = [0, world.shape[1] * world.res, 0, world.shape[0] * world.res]
    ax.imshow(_map_rgb(st, world), origin="lower", extent=ext, interpolation="nearest")
    for d in drones:
        tr = np.array(d.trail)
        ax.plot(*tr.T, lw=1.2, color=COLORS[d.id % len(COLORS)], label=f"drone {d.id}")
        if not d.alive:
            ax.plot(*d.pos, "kx", ms=12, mew=3)
    found = set(result["metrics"]["victim_times"])
    for i, v in enumerate(world.victims):
        ax.scatter(*v, marker="X", s=90, c="red" if i in found else "white", edgecolors="k", zorder=5)
    ax.set_title("team map at mission end (red X = found, white X = missed)")
    ax.legend(loc="upper right", fontsize=7)
    ax2 = axes[1]
    ts = [r["t"] for r in series]
    ax2.plot(ts, [r["coverage"] for r in series], label="coverage")
    ax2.set_ylim(0, 1.02); ax2.set_xlabel("time (s)"); ax2.set_ylabel("coverage of reachable area")
    ax3 = ax2.twinx()
    ax3.step(ts, [r["victims"] for r in series], color="red", where="post", label="victims found")
    ax3.set_ylabel("victims found"); ax3.set_ylim(0, len(world.victims) + 0.5)
    m = result["metrics"]
    ax2.set_title(f"{m['n_drones']} drone(s): {m['final_coverage']:.0%} covered, "
                  f"{m['victims_found']}/{m['victims_total']} victims, {m['collisions']} collisions")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def video(result, path, fps=20):
    world, frames = result["world"], result["frames"]
    ext = [0, world.shape[1] * world.res, 0, world.shape[0] * world.res]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    im = ax.imshow(_map_rgb(frames[0].map_state, world), origin="lower", extent=ext, interpolation="nearest")
    n = len(frames[0].modes)
    col = lambda i: COLORS[i % len(COLORS)]
    trails = [ax.plot([], [], "-", lw=0.8, alpha=0.6, color=col(i))[0] for i in range(n)]
    dots = [ax.plot([], [], "o", ms=7, color=col(i), mec="k", zorder=6)[0] for i in range(n)]
    lines = [ax.plot([], [], "--", lw=1, color=col(i))[0] for i in range(n)]
    base = frames[0].poses[-1]
    ax.plot(*base, "s", ms=9, color="gold", mec="k", zorder=6, label="base")
    vic = ax.scatter(*world.victims.T, marker="X", s=80, c=["white"] * len(world.victims), edgecolors="k", zorder=5)
    link_lines = []
    txt = ax.set_title("")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    hist = [[] for _ in range(n)]
    writer = FFMpegWriter(fps=fps, bitrate=1800) if path.endswith(".mp4") else PillowWriter(fps=fps)
    with writer.saving(fig, path, dpi=90):
        for f in frames:
            im.set_data(_map_rgb(f.map_state, world))
            for i in range(n):
                alive = f.modes[i] not in ("dead",)
                if f.modes[i] not in ("waiting",):
                    hist[i].append(f.poses[i])
                h = np.array(hist[i]) if hist[i] else np.zeros((0, 2))
                trails[i].set_data(h[:, 0], h[:, 1])
                dots[i].set_data([f.poses[i, 0]], [f.poses[i, 1]])
                dots[i].set_marker("o" if alive else "x")
                p = f.paths[i] if f.modes[i] in ("explore", "return", "report", "relay") else None
                lines[i].set_data(*(p.T if p is not None else ([], [])))
            for ln in link_lines:
                ln.remove()
            link_lines = [ax.plot(*np.array([f.poses[i], f.poses[j]]).T, ":", lw=1.6, color="#00b050",
                                  alpha=0.9, zorder=4)[0] for i, j in (f.links or [])]
            vic.set_facecolors(["red" if i in f.found else "white" for i in range(len(world.victims))])
            txt.set_text(f"t = {f.t:5.1f} s   {n} drone(s)   victims found {len(f.found)}/{len(world.victims)}")
            writer.grab_frame()
    plt.close(fig)
