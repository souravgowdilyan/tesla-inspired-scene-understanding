// Procedural low-poly models in a clean "autopilot visualisation" style (no external assets).
//
// Every model is built facing -Z (forward) with its centre at the origin. Each model gets
// its OWN material instances so it can fade in/out, be tinted by risk and light up its own
// brake lights. userData carries what the world needs:
//   body      : material tinted by risk / selection
//   tail      : brake-light material (emissive)
//   wheels    : meshes spun by ground speed
//   length/width : footprint, used to place the model by its NEAR face
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

export const PALETTE = {
  vehicle: 0xc9ced6,     // other road users: light matte grey
  ego: 0xf4f6f9,         // our car: white
  glass: 0x2e3a4a,
  tyre: 0x121418,
};

const mat = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.1, ...o });
const glassMat = () => mat(PALETTE.glass, { roughness: 0.18, metalness: 0.35 });
const headMat = () => new THREE.MeshStandardMaterial({ color: 0xdfe8f5, emissive: 0xcfe0ff, emissiveIntensity: 0.55 });

/** Car bodies narrow toward the top ("tumblehome"); without it they look like boxes. */
function taper(geo, y0, y1, amount) {
  const p = geo.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const t = Math.min(Math.max((p.getY(i) - y0) / (y1 - y0), 0), 1);
    p.setX(i, p.getX(i) * (1 - amount * t));
  }
  geo.computeVertexNormals();
  return geo;
}

function headLights(g, W, y, z, size = [0.38, 0.1]) {
  const m = headMat();
  for (const sx of [-1, 1]) {
    const t = new THREE.Mesh(new THREE.BoxGeometry(size[0], size[1], 0.04), m);
    t.position.set(sx * (W / 2 - size[0] / 2 - 0.08), y, z);
    g.add(t);
  }
}
const tyreMat = () => mat(PALETTE.tyre, { roughness: 0.9 });
const tailMatNew = () => new THREE.MeshStandardMaterial({ color: 0x3a0000, emissive: 0xff1a1a, emissiveIntensity: 0.35 });

/** Extrude a side profile [(along, up), ...] across the width. +along = front. */
function profile(points, width, bevel = 0.06) {
  const s = new THREE.Shape(points.map(([a, y]) => new THREE.Vector2(a, y)));
  const g = new THREE.ExtrudeGeometry(s, { depth: width - 2 * bevel, bevelEnabled: true, bevelSize: bevel,
    bevelThickness: bevel, bevelSegments: 3, curveSegments: 8 });
  g.translate(0, 0, -(width - 2 * bevel) / 2);
  g.rotateY(Math.PI / 2);                      // shape +x (front) -> world -z, extrude -> world x
  g.computeVertexNormals();
  return g;
}

function addWheels(g, positions, r, w) {
  const geo = new THREE.CylinderGeometry(r, r, w, 22).rotateZ(Math.PI / 2);
  const hubGeo = new THREE.CylinderGeometry(r * 0.55, r * 0.55, w + 0.01, 14).rotateZ(Math.PI / 2);
  const tm = tyreMat(), hm = mat(0x8a929e, { metalness: 0.6, roughness: 0.35 });
  g.userData.wheels = [];
  for (const [x, z] of positions) {
    const wheel = new THREE.Group();
    wheel.add(new THREE.Mesh(geo, tm), new THREE.Mesh(hubGeo, hm));
    // a spoke so the spin is visible
    const spoke = new THREE.Mesh(new THREE.BoxGeometry(w + 0.02, r * 0.9, 0.07), mat(0x2a2f37));
    wheel.add(spoke);
    wheel.position.set(x, r, z);
    wheel.userData.r = r;
    g.add(wheel);
    g.userData.wheels.push(wheel);
  }
}

function tailLights(g, W, y, z, size = [0.42, 0.1]) {
  const m = tailMatNew();
  for (const sx of [-1, 1]) {
    const t = new THREE.Mesh(new THREE.BoxGeometry(size[0], size[1], 0.04), m);
    t.position.set(sx * (W / 2 - size[0] / 2 - 0.05), y, z);
    g.add(t);
  }
  g.userData.tail = m;
}

function shadows(g) {
  g.traverse((m) => { if (m.isMesh) { m.castShadow = true; } });
}

/** Sedan / SUV / ego. */
export function makeCar({ color = PALETTE.vehicle, ego = false, suv = false } = {}) {
  const L = ego ? 4.7 : suv ? 4.5 : 4.4, W = ego ? 1.92 : 1.82;
  const g = new THREE.Group();
  const body = mat(color, ego ? { roughness: 0.3, metalness: 0.35 } : {});
  const h = L / 2;
  const belt = suv ? 1.05 : 0.92;
  // lower body (bumpers, hood, trunk) up to the belt line
  const lower = profile([
    [h, 0.32], [h, 0.62], [h - 0.15, belt - 0.12], [h - 1.1, belt], [-h + 0.55, belt], [-h + 0.05, belt - 0.12],
    [-h, 0.62], [-h, 0.32],
  ], W, 0.1);
  g.add(new THREE.Mesh(taper(lower, 0.3, belt, 0.06), body));
  // greenhouse (glass) with a body-coloured roof strip
  const roofY = suv ? 1.75 : ego ? 1.42 : 1.48;
  const gh = profile([
    [h - 1.1, belt - 0.02], [0.35 + (suv ? 0.2 : 0), roofY - 0.04], [-1.05 - (suv ? 0.5 : 0), roofY - 0.04],
    [-h + (suv ? 0.25 : 0.6), belt - 0.02],
  ], W - 0.2, 0.06);
  g.add(new THREE.Mesh(taper(gh, belt, roofY, 0.24), glassMat()));
  // body-coloured roof panel (glass roof on our own car) sits on the narrowed greenhouse
  const roof = new THREE.Mesh(new RoundedBoxGeometry((W - 0.2) * 0.74, 0.05, suv ? 1.6 : 1.15, 2, 0.02), ego ? glassMat() : body);
  roof.position.set(0, roofY + 0.005, suv ? 0.07 : 0.33);
  g.add(roof);
  headLights(g, W, belt - 0.2, -h - 0.005);
  // Front grille, license plates & side-view mirrors for realistic silhouette
  const darkTrim = mat(0x1b1f26, { roughness: 0.5, metalness: 0.4 });
  const grille = new THREE.Mesh(new RoundedBoxGeometry(W * 0.48, 0.2, 0.05, 2, 0.02), darkTrim);
  grille.position.set(0, 0.52, -h - 0.01);
  const plateF = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.11, 0.03), mat(0xeef2f7));
  plateF.position.set(0, 0.42, -h - 0.02);
  const plateR = plateF.clone();
  plateR.position.set(0, 0.55, h + 0.02);
  g.add(grille, plateF, plateR);
  for (const sx of [-1, 1]) {
    const mirror = new THREE.Mesh(new RoundedBoxGeometry(0.18, 0.1, 0.12, 2, 0.03), body);
    mirror.position.set(sx * (W / 2 + 0.08), belt + 0.05, -h + 1.15);
    g.add(mirror);
  }
  addWheels(g, [[-W / 2 + 0.12, -h + 0.9], [W / 2 - 0.12, -h + 0.9], [-W / 2 + 0.12, h - 0.85], [W / 2 - 0.12, h - 0.85]], 0.34, 0.24);
  tailLights(g, W, belt - 0.15, h + 0.005);
  shadows(g);
  Object.assign(g.userData, { body, length: L, width: W });
  return g;
}

/** Lorry: separate cab at the FRONT + cargo box, so its direction is obvious. */
export function makeTruck(color = PALETTE.vehicle) {
  const L = 8.0, W = 2.45;
  const g = new THREE.Group();
  const body = mat(color);
  const cargo = mat(0x9aa1ab, { roughness: 0.7 });
  const cabL = 2.0;
  const cab = new THREE.Mesh(new RoundedBoxGeometry(W, 2.35, cabL, 3, 0.18), body);
  cab.position.set(0, 0.45 + 2.35 / 2, -L / 2 + cabL / 2);
  const ws = new THREE.Mesh(new THREE.BoxGeometry(W - 0.25, 0.85, 0.05), glassMat());
  ws.position.set(0, 2.15, -L / 2 - 0.005);
  const box = new THREE.Mesh(new RoundedBoxGeometry(W, 2.9, L - cabL - 0.15, 2, 0.08), cargo);
  box.position.set(0, 0.55 + 2.9 / 2, -L / 2 + cabL + 0.15 + (L - cabL - 0.15) / 2);
  const chassis = new THREE.Mesh(new THREE.BoxGeometry(W - 0.3, 0.3, L - 0.2), mat(0x2a2e35));
  chassis.position.y = 0.55;
  g.add(cab, ws, box, chassis);
  headLights(g, W, 0.85, -L / 2 - 0.005, [0.35, 0.16]);
  addWheels(g, [[-W / 2 + 0.15, -L / 2 + 1.1], [W / 2 - 0.15, -L / 2 + 1.1], [-W / 2 + 0.15, L / 2 - 1.6],
    [W / 2 - 0.15, L / 2 - 1.6], [-W / 2 + 0.15, L / 2 - 0.6], [W / 2 - 0.15, L / 2 - 0.6]], 0.48, 0.32);
  tailLights(g, W, 0.75, L / 2 + 0.005, [0.35, 0.16]);
  shadows(g);
  Object.assign(g.userData, { body, length: L, width: W });
  return g;
}

export function makeBus(color = PALETTE.vehicle) {
  const L = 11.0, W = 2.55, H = 2.9;
  const g = new THREE.Group();
  const body = mat(color);
  const shell = new THREE.Mesh(new RoundedBoxGeometry(W, H, L, 3, 0.22), body);
  shell.position.y = 0.4 + H / 2;
  const band = new THREE.Mesh(new THREE.BoxGeometry(W + 0.02, 0.9, L - 1.2), glassMat());
  band.position.set(0, 0.4 + H * 0.68, 0.3);
  const ws = new THREE.Mesh(new THREE.BoxGeometry(W - 0.2, 1.3, 0.05), glassMat());
  ws.position.set(0, 0.4 + H * 0.62, -L / 2 - 0.01);
  g.add(shell, band, ws);
  headLights(g, W, 0.8, -L / 2 - 0.01, [0.3, 0.18]);
  addWheels(g, [[-W / 2 + 0.15, -L / 2 + 2.2], [W / 2 - 0.15, -L / 2 + 2.2], [-W / 2 + 0.15, L / 2 - 2.6], [W / 2 - 0.15, L / 2 - 2.6]], 0.5, 0.32);
  tailLights(g, W, 0.95, L / 2 + 0.005, [0.3, 0.3]);
  shadows(g);
  Object.assign(g.userData, { body, length: L, width: W });
  return g;
}

export function makePerson(color = PALETTE.vehicle, seated = false) {
  const g = new THREE.Group();
  const skin = mat(0xe8be96, { roughness: 0.65 });
  const shirt = mat(color === PALETTE.vehicle ? 0x3b6ea5 : color, { roughness: 0.6 });
  const pants = mat(0x283244, { roughness: 0.75 });
  const shoe = mat(0x16181d, { roughness: 0.85 });

  // Torso (Roblox R6 blocky-beveled proportions)
  const torso = new THREE.Group();
  torso.position.set(0, 0.76, 0);
  const chest = new THREE.Mesh(new RoundedBoxGeometry(0.46, 0.56, 0.24, 2, 0.04), shirt);
  chest.position.y = 0.28;
  torso.add(chest);

  // Head + face
  const head = new THREE.Group();
  head.position.set(0, 0.60, 0);
  const skull = new THREE.Mesh(new RoundedBoxGeometry(0.32, 0.34, 0.30, 3, 0.08), skin);
  skull.position.y = 0.17;
  const hair = new THREE.Mesh(new RoundedBoxGeometry(0.34, 0.12, 0.32, 2, 0.04), mat(0x1d1b1a, { roughness: 0.8 }));
  hair.position.set(0, 0.31, 0.01);
  head.add(skull, hair);
  for (const sx of [-1, 1]) {
    const eye = new THREE.Mesh(new THREE.BoxGeometry(0.045, 0.055, 0.02), mat(0x111317));
    eye.position.set(sx * 0.075, 0.19, -0.15);
    head.add(eye);
  }
  torso.add(head);

  // Articulated arms pivoted at shoulders
  const makeLimb = (w, h, d, m, footMat = null) => {
    const pivot = new THREE.Group();
    const mesh = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 2, 0.03), m);
    mesh.position.y = -h / 2;
    pivot.add(mesh);
    if (footMat) {
      const f = new THREE.Mesh(new RoundedBoxGeometry(w + 0.02, 0.11, d + 0.07, 2, 0.02), footMat);
      f.position.set(0, -h + 0.05, -0.03);
      pivot.add(f);
    }
    return pivot;
  };

  const leftArm = makeLimb(0.18, 0.54, 0.20, skin);
  leftArm.position.set(-0.33, 0.52, 0);
  const leftSleeve = new THREE.Mesh(new RoundedBoxGeometry(0.19, 0.22, 0.21, 2, 0.03), shirt);
  leftSleeve.position.y = -0.11;
  leftArm.add(leftSleeve);

  const rightArm = makeLimb(0.18, 0.54, 0.20, skin);
  rightArm.position.set(0.33, 0.52, 0);
  const rightSleeve = new THREE.Mesh(new RoundedBoxGeometry(0.19, 0.22, 0.21, 2, 0.03), shirt);
  rightSleeve.position.y = -0.11;
  rightArm.add(rightSleeve);

  torso.add(leftArm, rightArm);

  // Articulated legs pivoted at hips
  const leftLeg = makeLimb(0.20, 0.72, 0.22, pants, shoe);
  leftLeg.position.set(-0.12, 0.76, 0);
  const rightLeg = makeLimb(0.20, 0.72, 0.22, pants, shoe);
  rightLeg.position.set(0.12, 0.76, 0);

  if (seated) {
    leftLeg.rotation.x = 1.05;
    rightLeg.rotation.x = 1.05;
    leftArm.rotation.x = 0.85;
    rightArm.rotation.x = 0.85;
    torso.rotation.x = -0.15;
  }

  g.add(torso, leftLeg, rightLeg);
  shadows(g);
  Object.assign(g.userData, {
    body: shirt, length: 0.55, width: 0.55,
    rig: { kind: 'human', torso, head, leftArm, rightArm, leftLeg, rightLeg, seated },
  });
  return g;
}

/** Two-wheeler with N riders one behind the other (rider fusion output). */
export function makeBike(riders = 1, color = PALETTE.vehicle) {
  const g = new THREE.Group();
  const m = mat(color, { metalness: 0.28, roughness: 0.38 });
  const rubber = tyreMat();
  const steel = mat(0x343a43, { metalness: 0.72, roughness: 0.28 });
  const seat = mat(0x17191d, { roughness: 0.72 });
  const frame = new THREE.Mesh(new RoundedBoxGeometry(0.22, 0.3, 1.25, 3, 0.08), m);
  frame.position.set(0, 0.58, 0);
  const tank = new THREE.Mesh(new THREE.SphereGeometry(0.25, 16, 12), m);
  tank.scale.set(0.74, 0.72, 1.25); tank.position.set(0, 0.83, -0.12);
  const seatMesh = new THREE.Mesh(new RoundedBoxGeometry(0.34, 0.15, 0.65, 3, 0.06), seat);
  seatMesh.position.set(0, 0.91, 0.45);
  const fork = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.06, 0.82, 10), steel);
  fork.position.set(0, 0.58, -0.56); fork.rotation.x = -0.2;
  const handle = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.7, 10), steel);
  handle.rotation.z = Math.PI / 2; handle.position.set(0, 1.0, -0.55);
  const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.115, 12, 8), headMat());
  lamp.scale.set(1, 0.82, 0.7); lamp.position.set(0, 0.83, -0.71);
  g.add(frame, tank, seatMesh, fork, handle, lamp);
  const n = Math.max(1, Math.min(riders || 1, 4));
  for (let i = 0; i < n; i++) {
    const p = makePerson(color, true);
    p.scale.setScalar(0.82);
    p.position.set(0, 0.34, -0.15 + i * 0.36);
    g.add(p);
  }
  g.userData.wheels = [];
  const wg = new THREE.TorusGeometry(0.31, 0.075, 10, 24).rotateY(Math.PI / 2);
  for (const z of [-0.68, 0.68]) {
    const w = new THREE.Group();
    w.add(new THREE.Mesh(wg, rubber));
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 0.13, 12).rotateZ(Math.PI / 2), steel);
    w.add(hub);
    w.position.set(0, 0.32, z);
    w.userData.r = 0.32;
    g.add(w);
    g.userData.wheels.push(w);
  }
  tailLights(g, 0.3, 0.75, 0.72, [0.14, 0.08]);
  shadows(g);
  Object.assign(g.userData, { body: m, length: 1.9, width: 0.7 });
  return g;
}

/** Indian auto-rickshaw: three wheels, yellow body, black canopy. */
export function makeAuto() {
  const g = new THREE.Group();
  const body = mat(0xf2c230, { roughness: 0.45 });
  const green = mat(0x2f7d3a, { roughness: 0.5 });
  const canopy = mat(0x1a1c20, { roughness: 0.8 });
  const base = new THREE.Mesh(new RoundedBoxGeometry(1.3, 0.5, 2.6, 3, 0.15), green);
  base.position.y = 0.55;
  const cab = new THREE.Mesh(new RoundedBoxGeometry(1.3, 0.7, 2.1, 3, 0.2), body);
  cab.position.set(0, 1.12, 0.2);
  const roof = new THREE.Mesh(new RoundedBoxGeometry(1.42, 0.16, 2.35, 3, 0.07), canopy);
  roof.position.set(0, 1.62, 0.12);
  const nose = new THREE.Mesh(new RoundedBoxGeometry(0.62, 0.95, 0.5, 3, 0.2), body);
  nose.position.set(0, 0.85, -1.33);
  const ws = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.45, 0.04), glassMat());
  ws.position.set(0, 1.3, -0.86);
  g.add(base, cab, roof, nose, ws);
  const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.1, 10, 8), headMat());
  lamp.position.set(0, 1.0, -1.6);
  g.add(lamp);
  g.userData.wheels = [];
  const wgeo = new THREE.CylinderGeometry(0.25, 0.25, 0.18, 16).rotateZ(Math.PI / 2);
  const tm = tyreMat();
  for (const [x, z] of [[0, -1.3], [-0.6, 0.9], [0.6, 0.9]]) {
    const w = new THREE.Mesh(wgeo, tm);
    w.position.set(x, 0.25, z);
    w.userData.r = 0.25;
    g.add(w);
    g.userData.wheels.push(w);
  }
  tailLights(g, 1.3, 0.7, 1.305, [0.2, 0.1]);
  shadows(g);
  Object.assign(g.userData, { body, length: 2.8, width: 1.4 });
  return g;
}

/** Cow: the classic Indian-road hazard. */
export function makeCow(scale = 1) {
  const g = new THREE.Group();
  const hide = mat(0xece6da, { roughness: 0.8 });
  const dark = mat(0x3a332c, { roughness: 0.8 });
  const body = new THREE.Mesh(new RoundedBoxGeometry(0.75, 0.75, 1.7, 3, 0.25), hide);
  body.position.y = 1.0;
  const hump = new THREE.Mesh(new THREE.SphereGeometry(0.25, 12, 8), hide);
  hump.position.set(0, 1.42, -0.5);
  const head = new THREE.Group();
  head.position.set(0, 1.25, -0.92);
  const skull = new THREE.Mesh(new RoundedBoxGeometry(0.4, 0.4, 0.55, 3, 0.12), hide);
  skull.position.set(0, 0, -0.15);
  const muzzle = new THREE.Mesh(new THREE.SphereGeometry(0.21, 12, 8), mat(0x6f5145));
  muzzle.scale.set(1.1, 0.7, 0.85); muzzle.position.set(0, -0.09, -0.44);
  const earGeo = new THREE.SphereGeometry(0.12, 10, 8);
  head.add(skull, muzzle);
  for (const sx of [-1, 1]) {
    const ear = new THREE.Mesh(earGeo, hide); ear.scale.set(1.7, 0.45, 0.8);
    ear.position.set(sx * 0.27, 0.15, -0.08); head.add(ear);
  }
  if (scale >= 1) {
    const hornGeo = new THREE.ConeGeometry(0.05, 0.3, 8);
    for (const sx of [-1, 1]) {
      const hn = new THREE.Mesh(hornGeo, dark);
      hn.position.set(sx * 0.15, 0.30, -0.10);
      hn.rotation.z = -sx * 0.4;
      head.add(hn);
    }
  }
  const tail = new THREE.Group();
  tail.position.set(0, 1.22, 0.82);
  const tailMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.02, 0.65, 8), dark);
  tailMesh.position.y = -0.3;
  tail.add(tailMesh);
  g.add(body, hump, head, tail);

  const legGeo = new THREE.CylinderGeometry(0.075, 0.06, 0.72, 10);
  const makeLeg = (x, z) => {
    const p = new THREE.Group();
    p.position.set(x, 0.70, z);
    const l = new THREE.Mesh(legGeo, hide);
    l.position.y = -0.35;
    p.add(l);
    g.add(p);
    return p;
  };
  const fl = makeLeg(-0.25, -0.6), fr = makeLeg(0.25, -0.6);
  const rl = makeLeg(-0.25, 0.6), rr = makeLeg(0.25, 0.6);
  shadows(g);
  g.scale.setScalar(scale);
  Object.assign(g.userData, {
    body: hide, length: 2.0 * scale, width: 0.8 * scale,
    rig: { kind: 'quadruped', fl, fr, rl, rr, head, tail },
  });
  return g;
}

export function makeModel(cls, riders = 0) {
  if (cls === 'person') return makePerson();
  if (cls === 'bicycle' || cls === 'motorcycle') return makeBike(riders);
  if (cls === 'auto-rickshaw') return makeAuto();
  if (cls === 'cattle') return makeCow();
  if (cls === 'dog') return makeDog();
  if (cls === 'truck') return makeTruck();
  if (cls === 'bus') return makeBus();
  if (cls === 'traffic light' || cls === 'stop sign') {
    const g = new THREE.Group();
    const m = mat(0x555b66);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 4), m);
    pole.position.y = 2;
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.4, 1.0, 0.3), m);
    head.position.y = 4.2;
    g.add(pole, head);
    Object.assign(g.userData, { body: m, length: 0.4, width: 0.4, static: true });
    return g;
  }
  return makeCar({ suv: Math.random() < 0.35 });
}

/** Compact four-legged street dog with a distinct head, muzzle, ears and tail. */
function makeDog() {
  const g = new THREE.Group();
  const coat = mat(0x92704e, { roughness: 0.82 });
  const cream = mat(0xd2b995, { roughness: 0.84 });
  const body = new THREE.Mesh(new THREE.SphereGeometry(0.38, 16, 12), coat);
  body.scale.set(0.85, 0.9, 1.45); body.position.set(0, 0.58, 0.05);
  const head = new THREE.Group();
  head.position.set(0, 0.76, -0.42);
  const skull = new THREE.Mesh(new THREE.SphereGeometry(0.25, 14, 10), coat);
  skull.position.set(0, 0, -0.08);
  const muzzle = new THREE.Mesh(new THREE.SphereGeometry(0.15, 12, 8), cream);
  muzzle.scale.set(0.85, 0.72, 1.0); muzzle.position.set(0, -0.10, -0.28);
  head.add(skull, muzzle);
  for (const sx of [-1, 1]) {
    const ear = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.25, 8), coat);
    ear.position.set(sx * 0.16, 0.22, -0.06); ear.rotation.z = sx * 0.22; head.add(ear);
  }
  const makeDogLeg = (x, z, r) => {
    const p = new THREE.Group();
    p.position.set(x, 0.44, z);
    const l = new THREE.Mesh(new THREE.CylinderGeometry(r, 0.045, 0.42, 8), coat);
    l.position.y = -0.21;
    p.add(l);
    g.add(p);
    return p;
  };
  const fl = makeDogLeg(-0.2, -0.2, 0.055), fr = makeDogLeg(0.2, -0.2, 0.055);
  const rl = makeDogLeg(-0.2, 0.35, 0.06), rr = makeDogLeg(0.2, 0.35, 0.06);
  const tail = new THREE.Group();
  tail.position.set(0, 0.65, 0.48);
  const tailMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.055, 0.48, 8), coat);
  tailMesh.position.set(0, 0.12, 0.14); tailMesh.rotation.x = -1.0;
  tail.add(tailMesh);
  g.add(body, head, tail);
  shadows(g);
  Object.assign(g.userData, {
    body: coat, length: 1.25, width: 0.55,
    rig: { kind: 'quadruped', fl, fr, rl, rr, head, tail },
  });
  return g;
}
