"""Quadrotor motion at a fixed altitude.

We model the horizontal motion of a small quadrotor that holds altitude: the
inner attitude loop turns an acceleration command into tilt within ~0.1 s, so
the outer behavior is a first-order lag on acceleration, plus linear drag and
random gusts. This is the standard "outer loop" model used for planning.

    a_dot = (a_cmd - a) / tau
    v_dot = a - drag * v + gust
    p_dot = v
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class QuadConfig:
    radius: float = 0.2          # body radius, meters (props included)
    max_speed: float = 1.5       # m/s, slow indoors on purpose
    max_accel: float = 3.0       # m/s^2, ~17 degrees of tilt
    tau: float = 0.12            # attitude response, seconds
    drag: float = 0.3            # 1/s
    gust_std: float = 0.15       # m/s^2


@dataclass
class QuadState:
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray


def step_quad(state: QuadState, a_cmd, cfg: QuadConfig, dt, world, rng):
    """Integrate one step. Returns (new_state, collided). On collision the drone stops."""
    a_cmd = np.asarray(a_cmd, float)
    n = np.linalg.norm(a_cmd)
    if n > cfg.max_accel:
        a_cmd = a_cmd * (cfg.max_accel / n)
    acc = state.acc + (a_cmd - state.acc) * min(1.0, dt / cfg.tau)
    vel = state.vel + (acc - cfg.drag * state.vel + rng.normal(0, cfg.gust_std, 2)) * dt
    sp = np.linalg.norm(vel)
    if sp > cfg.max_speed:
        vel = vel * (cfg.max_speed / sp)
    pos = state.pos + vel * dt
    if body_hits(world, pos, cfg.radius):
        return QuadState(state.pos.copy(), -0.2 * state.vel, np.zeros(2)), True
    return QuadState(pos, vel, acc), False


def body_hits(world, pos, radius):
    res = world.res
    H, W = world.occ.shape
    k = int(np.ceil(radius / res)) + 1
    r0, c0 = int(pos[1] // res), int(pos[0] // res)
    for r in range(r0 - k, r0 + k + 1):
        for c in range(c0 - k, c0 + k + 1):
            if r < 0 or c < 0 or r >= H or c >= W:
                continue
            if not world.occ[r, c]:
                continue
            # closest point of the cell square to pos
            qx = min(max(pos[0], c * res), (c + 1) * res)
            qy = min(max(pos[1], r * res), (r + 1) * res)
            if (qx - pos[0]) ** 2 + (qy - pos[1]) ** 2 < radius ** 2:
                return True
    return False
