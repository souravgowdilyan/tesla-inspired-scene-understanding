# SMART 3D View Live Assist: Multi-Camera 3D Scene Understanding & Overtaking Assist

**Theme:** Intelligent Scene Understanding, V2I Roadside Fusion & Indian-Road Driver Assistance

An end-to-end 3D driving perception and safety-assist system built around a **monocular dashcam pipeline + roadside/overhead banner camera fusion**. The system detects and tracks road users, projects them into metric 3D coordinates, estimates velocities with an outlier-gated Kalman filter, evaluates collision & dashing risk, gates overtaking decisions for left-hand traffic, and renders a live Three.js 3D digital twin with a GLSL predictive risk field.

```
Dashcam + Overhead/Left/Right Cams ─► YOLO11 + ByteTrack ─► 3D Geometry + Kalman ─► Risk / Dashing / Overtaking ─► WebSocket ─► Three.js 3D Twin
                                      (class + ID)           (x, z, vx, vz)          (safety-gated alerts)        (JSON)      + GLSL Risk Field
```

---

## Key Capabilities

1. **Monocular 3D Localization & Self-Calibration** (`backend/app/perception/geometry.py`, `lanes.py`)
   - Fuses ground-plane projection (`Z = f·h / dy`) and class size-priors (`Z = f·H_real / H_px`) into metric `(x, z)` coordinates.
   - Self-calibrates the horizon row live from the detected lane vanishing point.
2. **Kalman Tracking & Stable Vehicle Orientation** (`backend/app/perception/kalman.py`, `orientation.py`)
   - Constant-velocity `[x, z, vx, vz]` Kalman filter with 99% Mahalanobis chi-square outlier gating.
   - Road-axis heading stabilization separates `reverse_facing` (oncoming traffic) from steering yaw (`±17°` clamp), preventing sideways spin in slow or crowded traffic.
3. **Safety-Gated Overtaking Assist (Indian Left-Hand Traffic)** (`backend/app/reasoning/india.py`)
   - Evaluates adjacent right-side same-direction (`L2`/`L3`) and oncoming (`R1`) lanes.
   - **Lane certainty gate**: disables overtaking (`UNAVAILABLE`) when lane geometry is uncertain.
   - **Blind-spot occlusion gate**: blocks overtaking (`UNSAFE`) behind a `bus` or `truck` when no `overhead` or `right` roadside camera is active.
4. **Road-Safety Multi-Camera Fusion & Feed Import** (`backend/app/pipeline.py`, `backend/app/server.py`)
   - Combines the ego dashcam (`front`) with **Overhead Banner Gantry**, **Left Roadside**, and **Right Roadside** camera feeds.
   - Supports live video feed import (`POST /api/cameras/upload`) for each roadside role, plus periodic 80 m banner-gantry coverage zones that fall back to dashcam-only in uncovered gaps.
5. **Dashing Hazard Warnings & Emergency Braking** (`backend/app/reasoning/risk.py`, `pipeline.py`)
   - Detects fast lateral cut-ins (`|vx| >= 0.8 m/s` toward the ego corridor) and escalates them as `DASHING` alerts in the banner, alert list, and 3D labels.
   - Simulation ego vehicle dynamically brakes (`7.5 m/s²` decel) for in-lane hazards and prevents vehicles from passing through the ego car.
6. **Articulated 3D Digital Twin** (`frontend/src/models.js`, `world.js`, `riskField.js`)
   - Realistic vehicle models (grilles, plates, mirrors, spinning wheels, brake lights).
   - Articulated Roblox-style R6 human rigs and quadruped animal rigs (cattle, dogs) with distinct **idle**, **walk**, **dash/sprint**, **grazing**, and **seated rider** animations.
   - GLSL fragment-shader predictive risk field, inverse-perspective road projection (`P`), and 3D overhead gantry rig.
7. **Weather & Night Vision** (`backend/app/pipeline.py`, `config.py`, `frontend/src/environment.js`)
   - `day` / `night` / `rain` / `fog` modes scale TTC and braking thresholds (`night ×1.3`, `rain ×1.5`, `fog ×1.7`) and adjust 3D headlights, tail lights, fog, and GPU rain.
   - **Night Vision** (`N` key / top-bar toggle) applies real-time `gamma = 0.62` LUT + LAB `CLAHE` enhancement before lane and object detection on dark dashcam clips.

---

## Run & Demo (Windows)

```powershell
cd tesla-inspired-scene-understanding\backend
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.server:app --host 127.0.0.1 --port 8001
```

Open **http://127.0.0.1:8001** in Chrome or Edge.
- **Controls:** `Space` Play/Pause · `1` Chase · `2` Top · `3` Orbit · `4` Driver · `R` Risk field · `P` Road projection · `L` Labels · `N` Night vision · `Esc` Deselect.
- **Tests:** `python -m pytest backend/tests -q`

---

## Project Structure & Modification Guide

| File | Responsibility | How to Modify |
| :--- | :--- | :--- |
| `backend/app/config.py` | Camera intrinsics, YOLO thresholds, `SIZE_PRIORS`, `RiskConfig`, `WEATHER_FACTORS` | Tune TTC/distance limits, weather multipliers, or camera FOV/height. |
| `backend/app/perception/orientation.py` | Road-vehicle heading & reverse-facing hysteresis | Adjust steering angle clamp (`0.30 rad`) or speed threshold (`1.2 m/s`). |
| `backend/app/perception/kalman.py` | `[x, z, vx, vz]` Kalman filter & outlier gate | Change `GATE` (chi-square) or process noise `q`. |
| `backend/app/reasoning/risk.py` | TTC, braking demand, `dashing` detection, risk score | Adjust `dashing` lateral speed threshold (`0.8 m/s`) or `near_danger_m`. |
| `backend/app/reasoning/india.py` | Chaos Index, Virtual Lane, Squeeze, Violations, `overtaking_assist` | Customize overtaking corridor bounds or occlusion rules. |
| `backend/app/pipeline.py` | `VideoSource`, `SimSource`, `IndiaSimSource`, `enhance_low_light`, `_fuse_roadside` | Tune CLAHE/gamma, gantry spacing (`80 m`), or aux-camera projection. |
| `backend/app/server.py` | FastAPI HTTP + `/ws` WebSocket + `/api/cameras/upload` | Add new REST endpoints, camera roles, or hardware stream inputs. |
| `frontend/src/models.js` | Procedural 3D vehicles, Roblox-style human & quadruped rigs | Edit colors, body proportions, or add new road-user models. |
| `frontend/src/world.js` | Three.js scene, pose smoothing, `_animateRig`, `_createGantry` | Tune animation cadence, gantry geometry, or camera angles. |
| `frontend/src/hud.js` & `index.html` | Overtaking Assist card, Camera Fusion UI, Alerts, Inspector | Add/restyle HUD cards, controls, or keyboard shortcuts. |

---

## Production Hardware Roadmap (Prototype → Real Vehicle)

1. **In-Vehicle**: GMSL2 120 dB HDR or stereo camera (`ZED 2i`) + 77 GHz front/corner radar + GNSS-RTK/IMU + CAN-FD speed/steering on **NVIDIA Jetson Orin NX/AGX** (TensorRT FP16, `< 30 ms/frame`).
2. **Roadside / Banner Gantries**: IP67 Starvis-2 overhead & side-pole cameras (+ optional traffic radar/LiDAR) running local homography on **Jetson Orin Nano**, broadcasting **ETSI CPM** object lists over **5.9 GHz C-V2X / 5G** with GNSS/PTP time sync.

---

## PPT / Presentation Outline (10 Slides)

1. **Title**: Multi-Camera 3D Scene Understanding & Safety-Gated Overtaking Assist for Unstructured Roads.
2. **Problem Statement**: Monocular blind spots behind large vehicles, unmarked/mixed Indian traffic, and unreliable naive overtaking prompts.
3. **System Architecture**: End-to-end pipeline diagram (Dashcam + Overhead/Left/Right Cams → YOLO11 + ByteTrack → 3D + Kalman → Risk/Overtaking → Three.js).
4. **3D Localization & Kalman Tracking**: Ground-plane + size-prior fusion, Mahalanobis outlier gating, and stabilized road-axis heading (zero sideways spin).
5. **Indian-Road Reasoning Layer**: Road Chaos Index, Virtual Lane, Two-Wheeler Squeeze, Triple-Riding Detection, and Dashing Warnings.
6. **Road-Safety Camera Fusion (V2I)**: Overhead banner gantry + left/right roadside fusion, live feed import, and seamless dashcam fallback in gaps.
7. **Safety-Gated Overtaking Assist**: Left-hand traffic right-lane check, lane certainty gate, and blind-spot occlusion block behind trucks/buses.
8. **3D Digital Twin & Night Vision**: Articulated human/animal rigs, GLSL predictive risk field, emergency braking simulation, and CLAHE/gamma Night Vision.
9. **Benchmarks & Verification**: 37+ unit tests, 200-frame yaw stability (`<= 0.28 rad`), 300-frame zero pass-through, and synthetic/KITTI depth benchmarks.
10. **Hardware Deployment & Future Work**: Jetson Orin + 77 GHz radar + C-V2X gantry nodes, India-trained weights (IDD/BDD100K), and ASIL-D actuation isolation.
