// The 3D world: renderer, lights, road, ego car, tracked objects, planned path.
// Road coordinates from the backend: x = metres right, z = metres ahead.
// Three.js mapping:                  (x, 0, -z)
//
// Visual language (modelled on production autopilot visualisations):
//  * calm grey road users, our car in white, the vehicle we follow ("lead") in blue,
//    caution / danger as amber / red tints, parked vehicles dimmed;
//  * a blue planned-path ribbon in front of the car that bends with the road;
//  * the world only moves when WE move (road scroll = measured ego speed), wheels spin
//    with ground speed, brake lights glow on stopped traffic;
//  * objects fade in and out instead of popping, and are placed by their NEAR face.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { makeModel, makeCar, PALETTE } from './models.js';
import { createRiskField } from './riskField.js';
import { createCameraProjection } from './cameraProjection.js';
import { Environment } from './environment.js';

const LEVEL_COLOR = { safe: 0x3ddc84, caution: 0xffb020, danger: 0xff4d4f };
const PATH_BLUE = 0x3e7bff;
const toV3 = (x, z, y = 0) => new THREE.Vector3(x, y, -z);
const VEHICLES = new Set(['car', 'truck', 'bus', 'auto-rickshaw', 'motorcycle', 'bicycle']);
const ROAD_LEN = 240, ROAD_SEG = 120, ROAD_Z0 = -15;   // road mesh covers 15 m behind .. 225 m ahead
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

function asphaltTexture() {
  // Canvas texture: fine asphalt grain, darker dusty shoulders and faint road-edge lines.
  // Scrolled by the measured ego speed (22 m of road per texture repeat).
  const c = document.createElement('canvas');
  c.width = 512; c.height = 512;
  const g = c.getContext('2d');
  g.fillStyle = '#2b2f36'; g.fillRect(0, 0, 512, 512);
  const px = (m) => 256 + m * (512 / 24);     // 24 m wide strip
  g.fillStyle = '#1d2026';
  g.fillRect(0, 0, px(-5.8), 512); g.fillRect(px(5.8), 0, 512, 512);
  for (let i = 0; i < 2600; i++) {             // grain + patches (makes motion visible)
    const v = Math.random() < 0.5 ? 58 : 26;
    g.fillStyle = `rgba(${v},${v + 2},${v + 6},${0.25 + Math.random() * 0.35})`;
    g.fillRect(Math.random() * 512, Math.random() * 512, 1 + Math.random() * 3, 1 + Math.random() * 6);
  }
  g.fillStyle = 'rgba(170,178,190,0.45)';
  for (const m of [-5.6, 5.6]) g.fillRect(px(m) - 1.5, 0, 3, 512);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = THREE.ClampToEdgeWrapping; t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(1, ROAD_LEN / 22);
  t.anisotropy = 8;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function fadeTexture() {
  // planned-path ribbon: bright near the car, fading out ahead, soft edges
  const c = document.createElement('canvas');
  c.width = 64; c.height = 256;
  const g = c.getContext('2d');
  const along = g.createLinearGradient(0, 256, 0, 0);
  along.addColorStop(0, 'rgba(255,255,255,0.0)');
  along.addColorStop(0.06, 'rgba(255,255,255,0.75)');
  along.addColorStop(0.6, 'rgba(255,255,255,0.45)');
  along.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = along; g.fillRect(0, 0, 64, 256);
  g.globalCompositeOperation = 'destination-in';
  const across = g.createLinearGradient(0, 0, 64, 0);
  across.addColorStop(0, 'rgba(0,0,0,0.25)'); across.addColorStop(0.18, 'rgba(0,0,0,1)');
  across.addColorStop(0.82, 'rgba(0,0,0,1)'); across.addColorStop(1, 'rgba(0,0,0,0.25)');
  g.fillStyle = across; g.fillRect(0, 0, 64, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class World {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.25;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0d1014);
    this.scene.fog = new THREE.Fog(0x0d1014, 45, 110);

    this.camera = new THREE.PerspectiveCamera(50, 1, 0.1, 400);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enabled = false;
    this.view = 'chase';

    this.hemi = new THREE.HemisphereLight(0xdfe6ff, 0x14171c, 1.1);
    this.scene.add(this.hemi);
    const sun = (this.sun = new THREE.DirectionalLight(0xffffff, 1.6));
    sun.position.set(-12, 30, 10);
    sun.target.position.set(0, 0, -20);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0005;
    Object.assign(sun.shadow.camera, { left: -25, right: 25, top: 45, bottom: -45, near: 1, far: 100 });
    this.scene.add(sun, sun.target);

    // road: many segments along its length so it can BEND with the road curvature
    this.roadTex = asphaltTexture();
    this.roadMat = new THREE.MeshStandardMaterial({ map: this.roadTex, roughness: 0.95 });
    const roadGeo = new THREE.PlaneGeometry(24, ROAD_LEN, 1, ROAD_SEG).rotateX(-Math.PI / 2);
    roadGeo.translate(0, 0, -(ROAD_Z0 + ROAD_LEN / 2));
    this.roadBase = roadGeo.attributes.position.array.slice();
    const road = (this.road = new THREE.Mesh(roadGeo, this.roadMat));
    road.receiveShadow = true;
    this.scene.add(road);
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(500, 500).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0x0f1216, roughness: 1 }),
    );
    ground.position.y = -0.02;
    ground.receiveShadow = true;
    this.scene.add(ground);
    this.curv = 0;      // smoothed road curvature (1/m), + = bending right

    // planned path ("where we are going"): a fading blue ribbon
    this.pathMat = new THREE.MeshBasicMaterial({ color: PATH_BLUE, map: fadeTexture(), transparent: true,
      depthWrite: false, side: THREE.DoubleSide });
    this.planned = new THREE.Mesh(new THREE.BufferGeometry(), this.pathMat);
    this.planned.renderOrder = 2;
    this.scene.add(this.planned);

    // risk field (custom shader)
    this.riskField = createRiskField();
    this.riskField.mesh.visible = false;
    this.scene.add(this.riskField.mesh);

    // live camera image projected onto the road (inverse perspective mapping)
    this.projection = createCameraProjection(document.getElementById('frame'));
    this.scene.add(this.projection.mesh);

    // detected lane boundaries (ribbons rebuilt from back-projected points)
    this.laneMeshes = ['left', 'right'].map(() => {
      const m = new THREE.Mesh(new THREE.BufferGeometry(),
        new THREE.MeshBasicMaterial({ color: 0xe8ecf2, transparent: true, opacity: 0.85, depthWrite: false, side: THREE.DoubleSide }));
      m.renderOrder = 3;
      m.visible = false;
      this.scene.add(m);
      return m;
    });
    this.laneDividerMeshes = Array.from({ length: 5 }, (_, i) => {
      const mesh = new THREE.Mesh(new THREE.BufferGeometry(),
        new THREE.MeshBasicMaterial({ color: i === 2 ? 0xffd166 : 0xe8ecf2,
          transparent: true, opacity: i === 2 ? 0.85 : 0.45, depthWrite: false, side: THREE.DoubleSide }));
      mesh.renderOrder = 3;
      mesh.visible = false;
      this.scene.add(mesh);
      return mesh;
    });

    // ego car
    this.ego = makeCar({ ego: true, color: PALETTE.ego });
    this.ego.position.z = this.ego.userData.length / 2;   // our front bumper at z = 0
    this.scene.add(this.ego);
    this.egoState = { speed: 0, kmh: 0, yaw_rate: 0, moving: false };
    this.egoSpeed = 0;
    // soft aura under our car (blue = fine, amber / red follow the threat level, like a production cluster)
    const ac = document.createElement('canvas'); ac.width = ac.height = 128;
    const ag = ac.getContext('2d'), grad = ag.createRadialGradient(64, 64, 4, 64, 64, 62);
    grad.addColorStop(0, 'rgba(255,255,255,0.55)'); grad.addColorStop(0.55, 'rgba(255,255,255,0.18)'); grad.addColorStop(1, 'rgba(255,255,255,0)');
    ag.fillStyle = grad; ag.fillRect(0, 0, 128, 128);
    this.aura = new THREE.Mesh(new THREE.PlaneGeometry(8.5, 11).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(ac), color: PATH_BLUE, transparent: true, opacity: 0.55,
        depthWrite: false, blending: THREE.AdditiveBlending }));
    this.aura.position.set(0, 0.03, -this.ego.userData.length / 2 + 0.5);
    this.aura.renderOrder = 1;
    this.scene.add(this.aura);

    this.env = new Environment(this);

    // Overhead banner gantry + left/right roadside camera rig
    this.gantry = this._createGantry();
    this.gantry.visible = false;
    this.scene.add(this.gantry);

    this.entities = new Map();   // id -> entity
    this.selectedId = null;
    this.leadId = null;
    this.showPaths = true;
    this.showLabels = false;
    this.showV2V = false;
    this.raycaster = new THREE.Raycaster();
    this.onSelect = () => {};

    this.renderer.domElement.addEventListener('click', (e) => this._pick(e));
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    this.setView('chase');
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.container;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setView(v) {
    this.view = v;
    this.controls.enabled = v === 'orbit';
    document.getElementById('driverView').hidden = v !== 'driver';
    if (v === 'orbit') {
      this.camera.position.set(-18, 16, 14);
      this.controls.target.set(0, 0, -15);
      this.controls.update();
    }
    if (v === 'driver') this.camera.position.set(0, 5.2, 10.5);
  }

  // ---- data in ------------------------------------------------------------
  applyScene(scene) {
    const road = scene.lanes?.road_directions;
    if (this.source !== scene.source || scene.t < this.lastT || this.roadLayout !== road?.lanes_each_way) {
      for (const e of this.entities.values()) this._removeEntity(e);
      this.curv = 0;
    }
    this.source = scene.source;
    this.lastT = scene.t;
    this.egoState = scene.ego || { speed: 0, kmh: 0, yaw_rate: 0, moving: false };
    const seen = new Set();
    const simulatedV2V = { id: -900001, cls: 'car', category: 'vehicle', x: road?.lanes_each_way === 1 ? 0 : 3.4, z: 24,
      yaw: 0, vx_abs: 0, vz_abs: 0, conf: 1, level: 'safe', risk: 0, path: [],
      movement: 'SIMULATED V2V', state: 'stationary', simulated: true };
    const renderObjects = this.showV2V ? [...scene.objects, simulatedV2V] : scene.objects;
    for (const o of renderObjects) {
      seen.add(o.id);
      let e = this.entities.get(o.id);
      // class can change after a few frames (e.g. car -> auto-rickshaw verdict, rider count)
      if (e && (e.data.cls !== o.cls || (e.data.riders || 0) !== (o.riders || 0))) {
        const { fade, reverse } = e;
        const keepPos = e.model.position.clone(), keepYaw = e.model.rotation.y;
        this._removeEntity(e, true);
        e = this._createEntity(o);
        e.model.position.copy(keepPos);
        e.model.rotation.y = keepYaw;
        e.fade = fade;
        e.reverse = reverse;
      }
      if (!e) e = this._createEntity(o);
      e.data = o;
      const rawYaw = o.yaw ?? 0;
      e.yaw = VEHICLES.has(o.cls) ? Math.max(-0.32, Math.min(0.32, rawYaw)) : rawYaw;
      // the backend gives the NEAR point; shift the model back by its half extent along z
      const { length: L = 1, width: W = 1 } = e.model.userData;
      const ez = (L / 2) * Math.abs(Math.cos(e.yaw)) + (W / 2) * Math.abs(Math.sin(e.yaw));
      e.target.copy(toV3(o.x, o.z + ez));
      if (!e.fade) {
        e.model.position.copy(e.target);
        e.reverse = !!o.reverse_facing;
        e.model.rotation.y = -e.yaw + (e.reverse ? Math.PI : 0);
      }
      e.missing = false;
      this._updatePath(e);
    }
    for (const [id, e] of this.entities) if (!seen.has(id)) e.missing = true;
    this.leadId = this._findLead(scene.objects);
    this.level = scene.summary.level;
    this._updateLanes(scene.lanes);
    this._updateCoverage(scene.coverage);
    this.projection.update(scene.camera);
    this._updatePlannedPath(scene);
  }

  _createGantry() {
    const g = new THREE.Group();
    const poleMat = new THREE.MeshStandardMaterial({ color: 0x3b4454, metalness: 0.5, roughness: 0.4 });
    const beamMat = new THREE.MeshStandardMaterial({ color: 0x1e2633, metalness: 0.4, roughness: 0.5 });
    for (const sx of [-1, 1]) {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 6.4, 12), poleMat);
      pole.position.set(sx * 8.2, 3.2, 0);
      g.add(pole);
    }
    const beam = new THREE.Mesh(new THREE.BoxGeometry(17.2, 0.75, 0.35), beamMat);
    beam.position.set(0, 6.2, 0);
    g.add(beam);

    const pods = {};
    const podGeo = new THREE.BoxGeometry(0.55, 0.35, 0.45);
    for (const [role, x, y] of [['overhead', 0, 5.7], ['left', -7.8, 4.4], ['right', 7.8, 4.4]]) {
      const mat = new THREE.MeshStandardMaterial({ color: 0x566275, emissive: 0x000000 });
      const pod = new THREE.Mesh(podGeo, mat);
      pod.position.set(x, y, 0);
      g.add(pod);
      pods[role] = mat;
    }
    const zoneMat = new THREE.MeshBasicMaterial({
      color: 0x2fd4c0, transparent: true, opacity: 0.11, depthWrite: false, side: THREE.DoubleSide,
    });
    const zone = new THREE.Mesh(new THREE.PlaneGeometry(16.5, 44).rotateX(-Math.PI / 2), zoneMat);
    zone.position.y = 0.025;
    zone.renderOrder = 1;
    g.add(zone);
    g.userData = { pods, zoneMat };
    return g;
  }

  _updateCoverage(cov) {
    if (!cov || cov.z == null || cov.z < -15 || cov.z > 78) {
      this.gantry.visible = false;
      return;
    }
    this.gantry.visible = true;
    this.gantry.position.z = -cov.z;
    const active = new Set(cov.active || []);
    const { pods, zoneMat } = this.gantry.userData;
    for (const [role, mat] of Object.entries(pods)) {
      const on = active.has(role);
      mat.color.setHex(on ? 0x2fd4c0 : 0x454f5e);
      mat.emissive.setHex(on ? 0x168a7a : 0x000000);
    }
    zoneMat.opacity = active.size ? 0.12 : 0.03;
  }

  // The HUD uses this same set as the 3D renderer, including entities that are
  // still visible during their fade-out grace period.
  displayedObjects() {
    return [...this.entities.values()].filter((e) => !e.data.simulated && (!e.missing || e.fade > 0)).map((e) => e.data);
  }

  /** The vehicle we are following: closest road user ahead inside our corridor. */
  _findLead(objects) {
    let best = null;
    for (const o of objects) {
      if (!VEHICLES.has(o.cls) || o.z < 1 || o.z > 60 || Math.abs(o.x) > 1.7) continue;
      if (o.vz_abs != null && o.vz_abs < -1.5) continue;     // oncoming, not a lead
      if (!best || o.z < best.z) best = o;
    }
    return best ? best.id : null;
  }

  /** Flat ribbon mesh along a polyline of road points [[x, z], ...]. */
  _ribbon(geo, pts, half, y, withUv = false) {
    const pos = [], idx = [], uv = [];
    let acc = 0;
    const total = pts.reduce((s, p, k) => (k ? s + Math.hypot(p[0] - pts[k - 1][0], p[1] - pts[k - 1][1]) : 0), 0) || 1;
    pts.forEach(([x, z], k) => {
      const [x2, z2] = pts[Math.min(k + 1, pts.length - 1)];
      const [x0, z0] = pts[Math.max(k - 1, 0)];
      if (k) acc += Math.hypot(x - pts[k - 1][0], z - pts[k - 1][1]);
      let dx = x2 - x0, dz = z2 - z0;
      const len = Math.hypot(dx, dz) || 1;
      dx /= len; dz /= len;
      const nx = -dz * half, nz = dx * half;
      pos.push(x + nx, y, -(z + nz), x - nx, y, -(z - nz));
      uv.push(1, acc / total, 0, acc / total);
      if (k < pts.length - 1) idx.push(2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 1, 2 * k + 3, 2 * k + 2);
    });
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    if (withUv) geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeBoundingSphere();
  }

  /** Planned path + road curvature, from (in order of trust): detected lanes, the
   *  virtual lane through traffic (unmarked Indian roads), or our own yaw rate. */
  _updatePlannedPath(scene) {
    const v = this.egoState.speed || 0;
    const reach = Math.min(Math.max(10 + v * 2.6, 12), 48);       // look further ahead when faster
    let pts = null, curv = null;
    const L = scene.lanes;
    if (scene.source === 'video' && !(L?.left && L?.right)) {
      this.planned.visible = false;
      this.curvTarget = 0;
      this.aura.material.color.setHex(LEVEL_COLOR[this.level] || PATH_BLUE);
      return;
    }
    if (L?.left && L?.right) {
      const n = Math.min(L.left.length, L.right.length);
      pts = [];
      for (let i = 0; i < n; i++) pts.push([(L.left[i][0] + L.right[i][0]) / 2, (L.left[i][1] + L.right[i][1]) / 2]);
      pts.sort((a, b) => a[1] - b[1]);
      curv = this._fitCurvature(pts);
    } else if (scene.india?.virtual_lane?.points?.length > 1) {
      pts = [[0, 0], ...scene.india.virtual_lane.points];
    }
    if (curv == null) curv = this.egoState.moving ? (this.egoState.yaw_rate || 0) / Math.max(v, 3) : 0;
    this.curvTarget = Math.max(-0.02, Math.min(0.02, curv));
    if (!pts) {   // no lanes, no virtual lane: follow our own turning arc
      pts = [];
      for (let z = 0; z <= reach; z += 2) pts.push([this.curvTarget * z * z / 2, z]);
    }
    pts = pts.filter((p) => p[1] <= reach);
    if (pts.length < 2) { this.planned.visible = false; return; }
    if (pts[0][1] > 0.5) pts.unshift([0, 0]);
    this._ribbon(this.planned.geometry, pts, 0.95, 0.03, true);
    this.planned.visible = true;
    const lvl = this.level;
    const vl = scene.india?.virtual_lane;
    const tight = vl?.min_gap != null && vl.min_gap < 2.4;
    this.aura.material.color.setHex(lvl === 'danger' ? LEVEL_COLOR.danger : lvl === 'caution' ? LEVEL_COLOR.caution : PATH_BLUE);
    this.aura.material.opacity = lvl === 'danger' ? 0.75 : 0.5;
    this.pathMat.color.setHex(lvl === 'danger' ? LEVEL_COLOR.danger : lvl === 'caution' || tight ? LEVEL_COLOR.caution : PATH_BLUE);
  }

  _fitCurvature(pts) {
    // least squares x = a + b z + c z^2 -> curvature ~ 2c
    let S = [0, 0, 0, 0, 0], T = [0, 0, 0];
    for (const [x, z] of pts) {
      const z2 = z * z;
      S[0] += 1; S[1] += z; S[2] += z2; S[3] += z2 * z; S[4] += z2 * z2;
      T[0] += x; T[1] += x * z; T[2] += x * z2;
    }
    const M = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]];
    const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(M);
    if (Math.abs(D) < 1e-9) return null;
    const Mc = M.map((r, i) => [r[0], r[1], T[i]]);
    return 2 * det(Mc) / D;
  }

  _updateLanes(lanes) {
    ['left', 'right'].forEach((side, i) => {
      const mesh = this.laneMeshes[i];
      const pts = lanes?.[side];
      if (!pts || pts.length < 2) { mesh.visible = false; return; }
      this._ribbon(mesh.geometry, pts, 0.07, 0.05);
      mesh.material.color.setHex(lanes.departure === side ? 0xff4d4f : 0xe8ecf2);
      mesh.visible = true;
    });
    this.laneDividerMeshes.forEach((mesh, i) => {
      const pts = lanes?.dividers?.[i];
      if (!pts || pts.length < 2) { mesh.visible = false; return; }
      this._ribbon(mesh.geometry, pts, i === 2 ? 0.10 : 0.055, 0.05);
      mesh.visible = true;
    });
  }

  _createEntity(o) {
    const model = makeModel(o.cls, o.riders);
    model.position.copy(toV3(o.x, o.z));
    model.rotation.y = -(o.yaw ?? 0) + (o.reverse_facing ? Math.PI : 0);
    model.userData.id = o.id;
    model.traverse((m) => (m.userData.id = o.id));
    model.add((model.userData.label = this._label(o)));

    // ground halo: only shown for hazards and the selected object
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(1.0, 1.18, 48).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: LEVEL_COLOR.safe, transparent: true, opacity: 0.8, depthWrite: false }),
    );
    const r = Math.max(model.userData.length || 1, model.userData.width || 1) * 0.55 + 0.3;
    ring.scale.setScalar(r);
    ring.position.y = 0.04;
    model.add(ring);

    const mats = new Set();
    model.traverse((m) => { if (m.isMesh && m !== ring) mats.add(m.material); });
    const body = model.userData.body;

    const pathGeo = new THREE.BufferGeometry();
    const path = new THREE.Line(pathGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 }));
    const dots = new THREE.Points(pathGeo, new THREE.PointsMaterial({
      color: 0xffffff, size: 0.4, map: this._dotTexture(), alphaTest: 0.5, transparent: true, opacity: 0.85 }));
    this.scene.add(model, path, dots);

    const e = {
      id: o.id, model, ring, path, dots, target: model.position.clone(), data: o, yaw: o.yaw ?? 0,
      mats: [...mats], fade: 0, baseColor: body?.color?.clone(), absSpeed: Math.hypot(o.vx_abs ?? 0, o.vz_abs ?? 0),
      accel: 0, reverse: !!o.reverse_facing, missing: false,
    };
    this._setOpacity(e, 0);
    this.entities.set(o.id, e);
    return e;
  }

  _setOpacity(e, a) {
    const transparent = a < 0.999;
    for (const m of e.mats) {
      if (m.transparent !== transparent) { m.transparent = transparent; m.needsUpdate = true; }
      m.opacity = a;
      m.depthWrite = !transparent || a > 0.6;
    }
    if (e.model.userData.label) e.model.userData.label.material.opacity = a;
  }

  _dotTexture() {
    if (!this._dotTex) {
      const c = document.createElement('canvas');
      c.width = c.height = 32;
      const g = c.getContext('2d');
      g.fillStyle = '#fff';
      g.beginPath(); g.arc(16, 16, 14, 0, Math.PI * 2); g.fill();
      this._dotTex = new THREE.CanvasTexture(c);
    }
    return this._dotTex;
  }

  _updatePath(e) {
    const pts = [toV3(e.data.x, e.data.z, 0.15), ...e.data.path.map(([x, z]) => toV3(x, z, 0.15))];
    e.path.geometry.setFromPoints(pts);
    const c = LEVEL_COLOR[e.data.level];
    e.path.material.color.setHex(c);
    e.dots.material.color.setHex(c);
  }

  _removeEntity(e, replacing = false) {
    this.scene.remove(e.model, e.path, e.dots);
    e.path.geometry.dispose();
    this.entities.delete(e.id);
    if (!replacing && this.selectedId === e.id) this.select(null);
  }

  /** Floating text label (sprite) above an object, e.g. "auto-rickshaw" or "bike ×3". */
  _label(o) {
    const speed = Math.hypot(o.vx_abs ?? 0, o.vz_abs ?? 0) * 3.6;
    const head = o.simulated ? 'SIMULATED V2V' : o.riders >= 2 ? `${o.cls} ×${o.riders}` : `${o.cls} #${o.id}`;
    const movement = o.movement || o.state || 'motion unknown';
    const violation = o.riders >= 3;
    const c = document.createElement('canvas');
    c.width = 360; c.height = 112;
    const g = c.getContext('2d');
    g.font = '700 23px "Segoe UI", system-ui, sans-serif';
    const w = Math.min(Math.max(g.measureText(head).width, 205) + 24, 350);
    g.fillStyle = violation ? 'rgba(120,40,160,0.92)' : 'rgba(11,13,16,0.78)';
    g.beginPath(); g.roundRect((360 - w) / 2, 4, w, 100, 14); g.fill();
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillStyle = '#fff'; g.font = '700 23px "Segoe UI", system-ui, sans-serif'; g.fillText(head, 180, 25);
    g.fillStyle = '#c9d5e8'; g.font = '600 18px "Segoe UI", system-ui, sans-serif'; g.fillText(movement, 180, 55);
    g.fillStyle = '#9fb3ce'; g.font = '500 16px "Segoe UI", system-ui, sans-serif';
    g.fillText(`${speed.toFixed(0)} km/h · ${o.z.toFixed(0)} m · ${o.level}`, 180, 82);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
    s.scale.set(4.5, 1.4, 1);
    s.position.y = o.cls === 'bus' || o.cls === 'truck' ? 4.3 : 2.6;
    s.renderOrder = 10;
    s.raycast = () => {};       // labels shouldn't steal clicks
    return s;
  }

  select(id) {
    this.selectedId = id;
    this.onSelect(id);
  }

  _pick(ev) {
    if (this.view === 'orbit' && ev.detail === 0) return;
    const r = this.renderer.domElement.getBoundingClientRect();
    const p = new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(p, this.camera);
    const hits = this.raycaster.intersectObjects([...this.entities.values()].map((e) => e.model), true);
    this.select(hits.length ? hits[0].object.userData.id : null);
  }

  // ---- per-frame animation -------------------------------------------------
  tick(dt, time) {
    const k = 1 - Math.exp(-dt * 11);   // frame-rate independent smoothing
    const fieldSources = [];
    let removed = false;
    const tailBase = this.env.tailBase ?? 0.35;

    for (const e of [...this.entities.values()]) {
      const d = e.data;
      // The tracker already predicts for half a second. A confirmed change of
      // facing is a correction to the pose, never an animated U-turn.
      const correcting = e.reverse !== !!d.reverse_facing;
      const fadeRate = e.missing ? -4 : correcting ? -6 : 5;
      e.fade = Math.max(0, Math.min(1, e.fade + fadeRate * dt));
      if (e.fade === 0) {
        if (e.missing) { this._removeEntity(e); removed = true; continue; }
        e.reverse = !!d.reverse_facing;
        e.model.rotation.y = -e.yaw + (e.reverse ? Math.PI : 0);
      }
      this._setOpacity(e, e.fade);
      const p0 = e.model.position;
      const step = (delta, rate) => Math.sign(delta) * Math.min(Math.abs(delta) * k, rate * dt);
      p0.x += step(e.target.x - p0.x, 6);
      p0.z += step(e.target.z - p0.z, Math.max(22, Math.abs(d.vz || 0) + 10));
      const diff = wrapAngle(-e.yaw + (e.reverse ? Math.PI : 0) - e.model.rotation.y);
      const limit = (VEHICLES.has(d.cls) ? 45 : 110) * Math.PI / 180 * dt;
      e.model.rotation.y += Math.max(-limit, Math.min(limit, diff * (1 - Math.exp(-dt * 7))));

      const sel = e.id === this.selectedId;
      const lead = e.id === this.leadId;
      // ground speed -> wheel spin, brake lights from deceleration / standing in traffic
      const speed = Math.hypot(d.vx_abs ?? 0, d.vz_abs ?? 0);
      e.accel += (((speed - e.absSpeed) / Math.max(dt, 1e-3)) - e.accel) * (1 - Math.exp(-dt * 3));
      e.absSpeed += (speed - e.absSpeed) * (1 - Math.exp(-dt * 6));
      for (const w of e.model.userData.wheels || []) w.rotation.x -= (e.absSpeed * dt) / (w.userData.r || 0.3);
      this._animateRig(e, time);
      const braking = d.state === 'stopped' || e.accel < -1.2;
      if (e.model.userData.tail) e.model.userData.tail.emissiveIntensity = braking ? 2.6 : tailBase;

      // colour: risk > selection > lead > parked
      const body = e.model.userData.body;
      if (body && e.baseColor) {
        const parked = d.state === 'parked';
        body.color.copy(e.baseColor).multiplyScalar(parked ? 0.7 : 1);
        const glow = d.level === 'danger' ? 0x7a1214 : d.level === 'caution' ? 0x4a3006 : sel ? 0x0d2a55 : lead ? 0x123c8c : 0x000000;
        body.emissive?.setHex(glow);
      }
      const hazard = d.level !== 'safe' || d.riders >= 3;
      e.ring.visible = sel || hazard;
      e.ring.material.color.setHex(d.riders >= 3 ? 0xb05cff : sel && !hazard ? 0x3e8bff : LEVEL_COLOR[d.level]);
      e.ring.material.opacity = (e.missing ? 0.3 : 0.85) * e.fade;
      e.ring.rotation.y = 0;
      const pulse = sel ? 1 + Math.sin(time * 6) * 0.06 : 1;
      e.ring.scale.x = e.ring.scale.z = (Math.max(e.model.userData.length || 1, e.model.userData.width || 1) * 0.55 + 0.3) * pulse;
      e.path.visible = e.dots.visible = this.showPaths && !d.simulated && (this.view !== 'driver' || sel) && e.fade > 0.5;
      const label = e.model.userData.label;
      if (label) {
        label.visible = (d.simulated || this.showLabels || sel || d.riders >= 3) && -e.model.position.z < 75;
        if (label.visible) {
          const speedKmh = Math.hypot(d.vx_abs ?? 0, d.vz_abs ?? 0) * 3.6;
          const movement = d.dashing ? `DASHING · ${d.movement || d.state || ''}` : (d.movement || d.state || 'motion unknown');
          const srcTag = (d.sources && d.sources.some((s) => s !== 'front'))
            ? ` [${d.sources.map((s) => s[0].toUpperCase()).join('+')}]` : '';
          const head = d.simulated ? 'SIMULATED V2V' : (d.riders >= 2 ? `${d.cls} ×${d.riders}` : `${d.cls} #${d.id}`) + srcTag;
          const ctx = label.material.map.image.getContext('2d');
          ctx.clearRect(0, 0, 360, 112);
          const width = Math.min(Math.max(ctx.measureText(head).width, 205) + 24, 350);
          ctx.fillStyle = d.riders >= 3 ? 'rgba(120,40,160,0.92)' : 'rgba(11,13,16,0.82)';
          ctx.beginPath(); ctx.roundRect((360 - width) / 2, 4, width, 100, 14); ctx.fill();
          ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
          ctx.fillStyle = '#fff'; ctx.font = '700 23px "Segoe UI", system-ui, sans-serif'; ctx.fillText(head, 180, 25);
          ctx.fillStyle = '#c9d5e8'; ctx.font = '600 18px "Segoe UI", system-ui, sans-serif'; ctx.fillText(movement, 180, 55);
          ctx.fillStyle = '#9fb3ce'; ctx.font = '500 16px "Segoe UI", system-ui, sans-serif';
          ctx.fillText(d.simulated ? 'DEMO ONLY · NOT A DETECTION' : `${speedKmh.toFixed(0)} km/h · ${d.z.toFixed(0)} m · ${d.level}`, 180, 82);
          label.material.map.needsUpdate = true;
        }
      }

      const p = e.model.position;
      if (!d.simulated) fieldSources.push({ x: p.x, z: -p.z, vx: d.vx, vz: d.vz, risk: d.risk });
    }
    if (removed) this.onRemoved?.();
    fieldSources.sort((a, b) => b.risk - a.risk);
    this.riskField.update(fieldSources, time);

    // our own motion: road scrolls and wheels spin only when WE move
    this.egoSpeed += ((this.egoState.speed || 0) - this.egoSpeed) * (1 - Math.exp(-dt * 3));
    this.roadTex.offset.y = (this.roadTex.offset.y + (this.egoSpeed * dt) / 22) % 1;
    for (const w of this.ego.userData.wheels) w.rotation.x -= (this.egoSpeed * dt) / w.userData.r;
    this._bendRoad(dt);
    this.env.tick(dt, this.egoSpeed);

    this._updateCamera(dt);
    this.renderer.render(this.scene, this.camera);
  }

  _animateRig(e, time) {
    const rig = e.model.userData.rig;
    if (!rig || rig.seated) return;
    const d = e.data;
    const speed = e.absSpeed || 0;
    const phase0 = (e.id || 0) * 1.37;
    if (rig.kind === 'human') {
      if (d.dashing || speed > 2.2) {
        const s = Math.sin(time * 13 + phase0);
        rig.leftLeg.rotation.x = s * 0.95;
        rig.rightLeg.rotation.x = -s * 0.95;
        rig.leftArm.rotation.x = -s * 1.0;
        rig.rightArm.rotation.x = s * 1.0;
        rig.torso.rotation.x = -0.24;
        rig.torso.position.y = 0.76 + Math.abs(Math.cos(time * 13 + phase0)) * 0.06;
        rig.head.rotation.y = 0;
      } else if (speed > 0.35) {
        const freq = 4.5 + speed * 2.4;
        const amp = Math.min(0.7, 0.28 + speed * 0.22);
        const s = Math.sin(time * freq + phase0);
        rig.leftLeg.rotation.x = s * amp;
        rig.rightLeg.rotation.x = -s * amp;
        rig.leftArm.rotation.x = -s * amp * 0.9;
        rig.rightArm.rotation.x = s * amp * 0.9;
        rig.torso.rotation.x = -0.06;
        rig.torso.position.y = 0.76 + Math.abs(Math.cos(time * freq + phase0)) * 0.03;
        rig.head.rotation.y = 0;
      } else {
        const b = Math.sin(time * 1.8 + phase0);
        rig.leftLeg.rotation.x = 0;
        rig.rightLeg.rotation.x = 0;
        rig.leftArm.rotation.x = b * 0.06;
        rig.rightArm.rotation.x = -b * 0.06;
        rig.torso.rotation.x = 0;
        rig.torso.position.y = 0.76;
        rig.head.rotation.y = Math.sin(time * 1.1 + phase0) * 0.22;
      }
    } else if (rig.kind === 'quadruped') {
      if (d.dashing || speed > 1.8) {
        const s = Math.sin(time * 11 + phase0);
        rig.fl.rotation.x = s * 0.68;
        rig.rr.rotation.x = s * 0.68;
        rig.fr.rotation.x = -s * 0.68;
        rig.rl.rotation.x = -s * 0.68;
        rig.head.rotation.x = -0.1;
        rig.tail.rotation.z = Math.sin(time * 8 + phase0) * 0.35;
      } else if (speed > 0.25) {
        const freq = 4.0 + speed * 2.5;
        const s = Math.sin(time * freq + phase0);
        rig.fl.rotation.x = s * 0.42;
        rig.rr.rotation.x = s * 0.42;
        rig.fr.rotation.x = -s * 0.42;
        rig.rl.rotation.x = -s * 0.42;
        rig.head.rotation.x = Math.sin(time * freq * 0.5 + phase0) * 0.06;
        rig.tail.rotation.z = Math.sin(time * 4 + phase0) * 0.22;
      } else {
        rig.fl.rotation.x = rig.fr.rotation.x = rig.rl.rotation.x = rig.rr.rotation.x = 0;
        rig.head.rotation.x = -0.18 + Math.sin(time * 1.3 + phase0) * 0.12;
        rig.tail.rotation.z = Math.sin(time * 3.2 + phase0) * 0.28;
      }
    }
  }

  /** Bend the road mesh along a circular arc: x(d) = curvature * d^2 / 2. */
  _bendRoad(dt) {
    const target = this.curvTarget || 0;
    const next = this.curv + (target - this.curv) * (1 - Math.exp(-dt * 2));
    if (Math.abs(next - this.curv) < 1e-6 && this._bent) return;
    this.curv = next;
    this._bent = true;
    const pos = this.road.geometry.attributes.position;
    const a = pos.array, b = this.roadBase;
    for (let i = 0; i < a.length; i += 3) {
      const ahead = Math.max(-b[i + 2], 0);
      a[i] = b[i] + this.curv * ahead * ahead / 2;
    }
    pos.needsUpdate = true;
    this.road.geometry.computeBoundingSphere();
  }

  _updateCamera(dt) {
    if (this.view === 'orbit') { this.controls.update(); return; }
    let pos, look;
    const sel = this.selectedId != null && this.entities.get(this.selectedId);
    if (this.view === 'top') {
      pos = new THREE.Vector3(0, 58, -19); look = new THREE.Vector3(0, 0, -20);
    } else if (this.view === 'driver') {
      pos = new THREE.Vector3(0, 7, 12); look = new THREE.Vector3(0, 0, -14);
    } else {
      // low chase camera behind our car, looking down the road
      pos = new THREE.Vector3(0, 7.2, 15.5); look = new THREE.Vector3(0, 0, -16);
      look.x += this.curv * 18 * 18 / 2 * 0.6;     // glance into the bend
      if (sel) look.lerp(sel.model.position, 0.35);   // gently glance toward the inspected object
    }
    const k = 1 - Math.exp(-dt * 4);
    this.camera.position.lerp(pos, k);
    this._look = (this._look || look.clone()).lerp(look, k);
    if (this.view === 'top') this.camera.up.set(0, 0, -1); else this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this._look);
  }
}
