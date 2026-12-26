"""Module 10 - Which way is each road user FACING? (stable heading for the 3D view)

The old renderer turned each model toward its RELATIVE velocity (vx, vz). That is wrong in
three ways, which is why trucks showed up sideways or backwards:
  * relative velocity mixes in our own motion: a truck parked by the road "moves" toward
    us at our speed when we drive, and an oncoming truck looks the same as a slow one;
  * monocular lateral jitter (a big truck's box grows as it enters the frame) produced
    fake sideways velocity -> trucks spun around;
  * nothing could ever face us, so oncoming traffic drove backwards.

Here we use ABSOLUTE velocity (relative + ego motion, see egomotion.py):
        vx_abs = vx + w*z          vz_abs = vz + v_ego - w*x       (w = ego yaw rate)
Smooth the ground velocity before inferring a travel axis. A wide box alone
cannot establish direction. Keep front/back separate so a change in estimated
direction never spins the model through a sideways pose.

Heading convention: 0 = same direction as the ego car, +pi/2 = moving to the right,
pi = coming toward us.
"""
from __future__ import annotations

import math

from dataclasses import dataclass

ROAD_VEHICLES = {"car", "truck", "bus", "auto-rickshaw", "motorcycle", "bicycle"}
MOVE_THRESH = {"person": 0.6, "cattle": 0.5, "dog": 0.6}     # m/s, default 2.0 for vehicles


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class _Heading:
    yaw: float = 0.0
    vx: float = 0.0
    vz: float = 0.0
    moving_t: float = 0.0
    reverse_t: float = 0.0
    reversed: bool = False
    known: bool = False


class HeadingEstimator:
    def __init__(self):
        self.h: dict[int, _Heading] = {}

    def reset(self):
        self.h.clear()

    def forget(self, alive):
        for k in [k for k in self.h if k not in alive]:
            del self.h[k]

    def update(self, tid, cls, x, z, vx_abs, vz_abs, dt, metric_w=None, hits=99, reliable=True):
        st = self.h.setdefault(tid, _Heading())
        dt = max(0.0, min(dt, 0.2))
        alpha = 1 - math.exp(-dt / 0.36)
        st.vx += alpha * (vx_abs - st.vx)
        st.vz += alpha * (vz_abs - st.vz)
        speed = math.hypot(st.vx, st.vz)
        moving = reliable and hits >= 4 and speed > MOVE_THRESH.get(cls, 2.0)
        st.moving_t = st.moving_t + dt if moving else 0.0
        if st.moving_t < 0.25:
            st.reverse_t = 0
            st.known = False
            return st.yaw, moving

        road_user = cls in ROAD_VEHICLES
        if road_user:
            longitudinal = abs(st.vz) > max(1.8, abs(st.vx))
            opposite = (st.vz < 0) != st.reversed
            st.reverse_t = st.reverse_t + dt if longitudinal and opposite else 0.0
            if st.reverse_t >= 0.8:
                st.reversed = not st.reversed
                st.reverse_t = 0.0
            st.known = longitudinal and (st.vz < 0) == st.reversed
            # Road vehicles travel along the road; clamp steering angle unless truly crossing laterally.
            crossing = abs(st.vx) > 3.2 and abs(st.vz) < 1.2
            if abs(st.vz) < 1.2 and not crossing:
                target = 0.0
            else:
                fwd = abs(st.vz) if not crossing else st.vz
                raw_angle = math.atan2(st.vx, fwd)
                target = raw_angle if crossing else max(-0.30, min(0.30, raw_angle))
            diff = _wrap(target - st.yaw)
            if not st.known and abs(st.vx) < 2.5:
                diff = 0.0
        else:
            target = math.atan2(st.vx, st.vz)
            diff = _wrap(target - st.yaw)
        limit = math.radians(35 if road_user else 100) * dt
        st.yaw = _wrap(st.yaw + max(-limit, min(limit, diff * alpha)))
        return st.yaw, moving
