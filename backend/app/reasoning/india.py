"""Module 7 - India-specific scene reasoning.

Western driver-assist systems assume lane discipline, marked lanes and vehicles only.
Indian roads break all three. This module adds:

* ROAD CHAOS INDEX (0-100): one number describing how unstructured the traffic is, built
  from four measurable cues:
      density    - road users within 30 m
      diversity  - Shannon entropy of the class mix (cars + autos + bikes + people + cattle)
      weaving    - mean lateral speed |vx| (a proxy for lane discipline)
      vulnerable - share of pedestrians / two-wheelers / animals
* VIRTUAL LANE: when there are no lane markings, plan the safest corridor through the
  obstacles (max clearance, smooth), and report how wide the gap is.
* TWO-WHEELER SQUEEZE: bikes filtering past within ~1 m of the car's side.
* VIOLATIONS: triple riding (3+ people on a two-wheeler).
"""
from __future__ import annotations

import math
from collections import Counter

VRU = {"person", "bicycle", "motorcycle", "cattle", "dog"}
HALF_WIDTH = {"car": 0.9, "truck": 1.25, "bus": 1.3, "auto-rickshaw": 0.7, "motorcycle": 0.45,
              "bicycle": 0.35, "person": 0.3, "cattle": 0.6, "dog": 0.25}
EGO_HALF = 0.95


def chaos_index(objects: list[dict]) -> dict:
    near = [o for o in objects if 0 < o["z"] < 30 and abs(o["x"]) < 10]
    n = len(near)
    density = min(n / 14, 1.0)
    counts = Counter(o["cls"] for o in near)
    if n > 1 and len(counts) > 1:
        ent = -sum((c / n) * math.log(c / n) for c in counts.values())
        diversity = min(ent / math.log(5), 1.0)
    else:
        diversity = 0.0
    weaving = min(sum(abs(o["vx"]) for o in near) / max(n, 1) / 1.2, 1.0)
    vulnerable = sum(o["cls"] in VRU for o in near) / max(n, 1)
    score = 100 * (0.35 * density + 0.25 * diversity + 0.2 * weaving + 0.2 * vulnerable)
    label = "calm" if score < 25 else "busy" if score < 50 else "chaotic" if score < 75 else "extreme"
    return {"score": round(score, 1), "label": label,
            "components": {"density": round(density, 2), "diversity": round(diversity, 2),
                           "weaving": round(weaving, 2), "vulnerable": round(vulnerable, 2)},
            "count": n, "mix": dict(counts)}


def virtual_lane(objects: list[dict], z_max=30.0, step=2.5):
    """Greedy max-clearance corridor: at each depth pick the lateral position that keeps the
    car farthest from obstacles, with a penalty for swerving."""
    obstacles = [(o["x"], o["z"], HALF_WIDTH.get(o["cls"], 0.6)) for o in objects if -2 < o["z"] < z_max + 4]
    # Without a road map, measure the local gap around the camera only.
    candidates = [c / 10 for c in range(-10, 11, 2)]
    pts, prev, min_gap, pinch = [], 0.0, 99.0, None
    z = 3.0
    while z <= z_max:
        best_c, best_cost, best_clear = 0.0, 1e9, 99.0
        for c in candidates:
            clear = 3.0
            for ox, oz, hw in obstacles:
                if abs(oz - z) < 3.5:
                    clear = min(clear, abs(ox - c) - hw - EGO_HALF)
            cost = -clear + 0.9 * abs(c - prev) + 0.15 * abs(c)
            if cost < best_cost:
                best_c, best_cost, best_clear = c, cost, clear
        prev = 0.6 * prev + 0.4 * best_c
        pts.append([round(prev, 2), round(z, 2)])
        gap = 2 * (EGO_HALF + max(best_clear, 0))   # free width available to the car
        if best_clear < 3.0 and gap < min_gap:
            min_gap, pinch = gap, z
        z += step
    return {"points": pts, "min_gap": None if min_gap > 50 else round(min_gap, 2),
            "pinch_z": pinch}


def squeeze_alerts(objects: list[dict], ego_moving: bool = True) -> list[dict]:
    out = []
    for o in objects:
        # a bike merely standing beside us at a signal is not "filtering past"
        if not ego_moving and o.get("state", "moving") != "moving":
            continue
        if o["cls"] in ("motorcycle", "bicycle", "auto-rickshaw") and -3 < o["z"] < 6 and 0.8 < abs(o["x"]) < 2.4:
            side = "left" if o["x"] < 0 else "right"
            out.append({"id": o["id"], "level": "caution", "cls": f"{o['cls']} squeeze",
                        "reason": f"{o['cls']} filtering past on your {side} · {abs(o['x']) - EGO_HALF:.1f} m from the car",
                        "risk": 0.45})
    return out


def violations(objects: list[dict]) -> list[dict]:
    return [{"id": o["id"], "type": "triple riding", "riders": o["riders"],
             "text": f"{o['cls']} #{o['id']} carrying {o['riders']} people"}
            for o in objects if o.get("riders", 0) >= 3]


def _locate(lanes, x, z):
    """Return lane / permitted direction only inside a supported footprint."""
    road = (lanes or {}).get("road_directions")
    if road:
        for lane in road["lanes"]:
            if (lane["left"] + 0.15 < x < lane["right"] - 0.15 and
                    lane["polygon"][0][1] <= z <= lane["polygon"][2][1]):
                return lane["id"], lane["direction"]
    elif lanes and lanes.get("left") and lanes.get("right") and lanes.get("fresh", True):
        # Monocular edges establish only a relative region, never opposing traffic.
        left, right = lanes["left"], lanes["right"]
        for i in range(1, min(len(left), len(right))):
            z0, z1 = left[i - 1][1], left[i][1]
            if z0 <= z <= z1 and z1 > z0:
                t = (z - z0) / (z1 - z0)
                a, b = [side[i - 1][0] * (1 - t) + side[i][0] * t for side in (left, right)]
                if b - a > 2.4 and min(abs(a - x), abs(b - x)) > 0.2:
                    return ("LEFT" if x < a else "RIGHT" if x > b else "EGO"), None
                break
    return None, None


def _assign(objects, lanes, history, now):
    alerts = []
    active = {o["id"] for o in objects}
    for tid in list(history):
        if tid not in active:
            del history[tid]
    for o in objects:
        st = history.setdefault(o["id"], {})
        if now is None or not 0 <= now - st.get("time", now) <= 0.5:
            st.clear()
        st["time"] = now
        lane, direction = _locate(lanes, o["x"], o["z"])
        if o.get("predicted"):
            lane = direction = None
        if st.get("candidate") != lane:
            st.update(candidate=lane, since=now)
            st.pop("wrong_since", None)
        # Mark a crossing as uncertain until the contact point settles.
        if lane and now is not None and now - st["since"] >= 0.15:
            st["lane"] = lane
        stable = bool(lane and lane == st.get("lane"))
        o.update(lane_id=lane if stable and direction else None, road_side="UNKNOWN",
                 region=lane if stable else None, direction_status="UNKNOWN", wrong_way=False)
        if stable and direction:
            o.update(road_side="same-direction" if direction > 0 else "oncoming",
                     lane_number=int(lane[1:]))
        speed = o.get("vz_abs")
        if (not stable or not direction or now is None or speed is None or
                o.get("category") != "vehicle" or abs(speed) <= 1.5 or
                not math.isfinite(speed) or not o.get("heading_known", True)):
            st.pop("wrong_since", None)
            continue
        if speed * direction > 0:
            st.pop("wrong_since", None)
            o["direction_status"] = "ALIGNED"
        elif now - st.setdefault("wrong_since", now) >= 1.0:
            o.update(wrong_way=True, direction_status="WRONG WAY")
            if 0 < o["z"] < 65:
                alerts.append({"id": o["id"], "level": "danger", "cls": f"wrong-way {o['cls']}",
                               "reason": f"{o['cls']} travelling against traffic in lane {lane}", "risk": 0.95})
    return alerts


def overtaking_assist(objects: list[dict], lanes: dict | None, ego: dict | None = None,
                      coverage: dict | None = None) -> dict:
    """Safety-gated overtaking assist for left-hand traffic (overtake on the right).

    Refuses to recommend overtaking when lane geometry is uncertain or when a large
    vehicle blocks the forward view without overhead/right roadside camera coverage.
    """
    active_cams = set((coverage or {}).get("active") or [])
    fused = bool(active_cams & {"overhead", "left", "right"})
    road = (lanes or {}).get("road_directions")
    has_real_lanes = bool(lanes and lanes.get("left") and lanes.get("right") and lanes.get("fresh", True))

    if not road and not has_real_lanes:
        return {
            "status": "UNAVAILABLE", "side": None,
            "reason": "Lane boundaries uncertain — overtaking assist disabled",
            "confidence": "low", "fused": fused,
        }

    # Closest slower vehicle ahead in our ego corridor
    leads = [
        o for o in objects
        if o.get("category") == "vehicle" and 0.5 < o["z"] < 42.0 and abs(o["x"]) < 1.75
        and o.get("road_side") != "oncoming" and (o.get("vz_abs") is None or o["vz_abs"] > -1.0)
    ]
    lead = min(leads, key=lambda o: o["z"], default=None)
    if lead is None:
        return {
            "status": "CLEAR", "side": None,
            "reason": "No slower lead vehicle ahead in ego lane",
            "confidence": "high" if (fused or road) else "medium", "fused": fused,
        }

    # Occlusion gate: large vehicle ahead without overhead/right camera coverage
    if lead["cls"] in ("bus", "truck") and lead["z"] < 28.0 and not (active_cams & {"overhead", "right"}):
        return {
            "status": "UNSAFE", "side": "right",
            "reason": f"Blind spot behind {lead['cls']} #{lead['id']} at {lead['z']:.0f} m (no overhead/right camera)",
            "confidence": "low", "fused": False, "lead_id": lead["id"],
        }

    # Determine target overtaking lane on the right
    target_x, lane_label, is_oncoming = 3.4, "RIGHT", True
    if road:
        same_right = [
            ln for ln in road.get("lanes", [])
            if ln["direction"] == 1 and (ln["left"] + ln["right"]) / 2 > 1.5
        ]
        if same_right:
            ln = min(same_right, key=lambda l: (l["left"] + l["right"]) / 2)
            target_x = (ln["left"] + ln["right"]) / 2
            lane_label, is_oncoming = ln["id"], False
        else:
            opp = [
                ln for ln in road.get("lanes", [])
                if ln["direction"] == -1 and 1.5 < (ln["left"] + ln["right"]) / 2 < 6.0
            ]
            if not opp:
                return {
                    "status": "UNAVAILABLE", "side": None,
                    "reason": "No adjacent right lane available for overtaking",
                    "confidence": "medium", "fused": fused, "lead_id": lead["id"],
                }
            ln = min(opp, key=lambda l: (l["left"] + l["right"]) / 2)
            target_x = (ln["left"] + ln["right"]) / 2
            lane_label, is_oncoming = ln["id"], True

    # Check overtaking corridor for blockers or oncoming traffic
    max_z = 75.0 if is_oncoming else max(45.0, lead["z"] + 18.0)
    blockers = [
        o for o in objects
        if o["id"] != lead["id"] and -6.0 < o["z"] < max_z
        and (abs(o["x"] - target_x) < 2.1 or (0.8 < o["x"] < target_x + 1.8 and o["z"] < lead["z"] + 12.0))
    ]
    if blockers:
        blk = min(blockers, key=lambda o: abs(o["z"]))
        cam_note = " (verified via roadside+dashcam fusion)" if fused else ""
        return {
            "status": "UNSAFE", "side": "right",
            "reason": f"{blk['cls']} #{blk['id']} in {lane_label} at {blk['z']:.0f} m{cam_note}",
            "confidence": "high" if fused else "medium", "fused": fused,
            "lead_id": lead["id"], "blocker_id": blk["id"],
        }

    if lead.get("vz", 0.0) > 1.5:
        return {
            "status": "CAUTION", "side": "right",
            "reason": f"{lead['cls']} #{lead['id']} ahead is pulling away",
            "confidence": "high" if fused else "medium", "fused": fused, "lead_id": lead["id"],
        }

    if is_oncoming and not fused:
        return {
            "status": "CAUTION", "side": "right",
            "reason": f"Oncoming lane {lane_label} looks clear past {lead['cls']} #{lead['id']} — dashcam only",
            "confidence": "medium", "fused": False, "lead_id": lead["id"],
        }

    cam_note = "Overhead + roadside fusion active" if fused else "Dashcam lane clear"
    return {
        "status": "SAFE", "side": "right",
        "reason": f"Right lane {lane_label} clear past {lead['cls']} #{lead['id']} ({lead['z']:.0f} m) · {cam_note}",
        "confidence": "high" if fused else "medium", "fused": fused, "lead_id": lead["id"],
    }


def analyse(objects: list[dict], lanes: dict | None, ego: dict | None = None,
            gap_state: dict | None = None, timestamp: float | None = None,
            coverage: dict | None = None) -> tuple[dict, list[dict]]:
    """Returns (india block for the scene JSON, extra alerts)."""
    moving = True if ego is None else bool(ego.get("moving"))
    history = gap_state.setdefault("lanes", {}) if gap_state is not None else {}
    wrong_way = _assign(objects, lanes, history, timestamp)
    has_lanes = bool(lanes and lanes.get("left") and lanes.get("right"))
    vl = None if has_lanes else virtual_lane(objects)
    alerts = squeeze_alerts(objects, moving) + wrong_way
    # a narrow gap only matters if we are about to drive through it
    narrow = bool(moving and vl and vl["min_gap"] is not None and vl["min_gap"] < 2.4
                  and vl.get("pinch_z") is not None and vl["pinch_z"] <= 15.0)
    if gap_state is not None:
        gap_state["streak"] = gap_state.get("streak", 0) + 1 if narrow else 0
    persistent = gap_state is None or gap_state.get("streak", 0) >= 3
    if narrow and persistent:
        alerts.append({"id": None, "level": "caution" if vl["min_gap"] > 2.0 else "danger",
                       "cls": "narrow gap",
                       "reason": f"only {vl['min_gap']:.1f} m free at {vl['pinch_z']:.0f} m ahead (car needs ~1.9 m)",
                       "risk": 0.5 if vl["min_gap"] > 2.0 else 0.7})
    overtaking = overtaking_assist(objects, lanes, ego, coverage)
    return {"chaos": chaos_index(objects), "virtual_lane": vl, "violations": violations(objects),
            "road_directions": lanes.get("road_directions") if lanes else None,
            "overtaking": overtaking}, alerts
