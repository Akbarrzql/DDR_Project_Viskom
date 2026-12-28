// Alat bersama untuk ilustrasi 3D Fundus: panggung, bahan, dan tokoh. Dipakai maintenance_3d.html dan login_3d.html.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

export { THREE };
export const V = (x, y, z) => new THREE.Vector3(x, y, z);

export function createStage(width, height, position, target) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setSize(width, height);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.VSMShadowMap;
  renderer.toneMapping = THREE.NeutralToneMapping;
  document.body.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.95;
  const camera = new THREE.PerspectiveCamera(20, width / height, 0.1, 100);
  camera.position.copy(position);
  camera.lookAt(target);
  const key = new THREE.DirectionalLight(0xffffff, 1.75);
  key.position.set(-2.5, 10, 6);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -6, right: 6, top: 6, bottom: -4 });
  key.shadow.radius = 14; key.shadow.blurSamples = 25; key.shadow.bias = -0.0006; key.shadow.normalBias = 0.03;
  const rim = new THREE.DirectionalLight(0xd6e4ff, 1.1);
  rim.position.set(5, 5, -5);
  scene.add(key, rim);
  const png = () => { renderer.render(scene, camera); return renderer.domElement.toDataURL("image/png"); };
  return { scene, png };
}

export const mat = (color, roughness = 0.6, metalness = 0) => new THREE.MeshStandardMaterial({ color, roughness, metalness });
export const M = {
  amber: mat("#f5b800"), green: mat("#2f5fd0"), olive: mat("#1c2674"), cream: mat("#eef2fa", 0.5), white: mat("#fbfaf6", 0.55),
  ink: mat("#232323", 0.5), hair: mat("#2b211d", 0.45), ginger: mat("#c9752d", 0.55), pants: mat("#34414f", 0.75),
  steel: mat("#c3c9c8", 0.35, 0.35), skinA: mat("#d99b72"), skinB: mat("#efb994"), skinC: mat("#e5ab83"),
  mouth: mat("#7b2f2a"), grey: mat("#c3c9d6"),
};
export function mesh(geometry, material, parent, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(geometry, material);
  m.position.set(x, y, z);
  m.castShadow = m.receiveShadow = true;
  parent.add(m);
  return m;
}
export const ball = (r, material, parent, x, y, z, sx = 1, sy = 1, sz = 1) => {
  const m = mesh(new THREE.SphereGeometry(r, 48, 32), material, parent, x, y, z);
  m.scale.set(sx, sy, sz);
  return m;
};
export const box = (w, h, d, r, material, parent, x, y, z) => mesh(new RoundedBoxGeometry(w, h, d, 6, r), material, parent, x, y, z);
export function limb(points, r, material, parent) {
  mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.35), 40, r, 24), material, parent);
  ball(r, material, parent, ...points[0].toArray());
  ball(r, material, parent, ...points.at(-1).toArray());
}
export function extrude(shape, depth, bevel, material, parent) {
  const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: true, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 5, curveSegments: 32 });
  g.translate(0, 0, -depth / 2);
  return mesh(g, material, parent);
}
export function gear(r, material, parent) {
  const s = new THREE.Shape(), n = 8;
  for (let i = 0; i < n * 4; i++) {
    const a = ((i + 0.5) / (n * 4)) * Math.PI * 2, q = i % 4 < 2 ? r : r * 0.76;
    s[i ? "lineTo" : "moveTo"](Math.cos(a) * q, Math.sin(a) * q);
  }
  s.closePath();
  s.holes.push(new THREE.Path().absarc(0, 0, r * 0.32, 0, Math.PI * 2, true));
  return extrude(s, r * 0.32, r * 0.06, material, parent);
}

export function person({ skin, hair, shirt, style, pants = M.pants, seated = false }) {
  const g = new THREE.Group();
  for (const s of [-1, 1]) {
    const step = seated ? 0.86 : 0; // duduk: paha ke depan, telapak kaki di bawah lutut
    limb(seated ? [V(s * 0.23, 1.24, 0), V(s * 0.27, 1.22, 0.78), V(s * 0.28, 1.0, step), V(s * 0.3, 0.3, step)]
      : [V(s * 0.24, 1.3, 0), V(s * 0.29, 0.8, 0.03), V(s * 0.31, 0.3, 0)], 0.21, pants, g);
    ball(0.25, M.white, g, s * 0.33, 0.19, step + 0.13, 0.86, 0.66, 1.45);
    mesh(new THREE.CylinderGeometry(0.225, 0.225, 0.08, 48), M.amber, g, s * 0.33, 0.045, step + 0.13).scale.z = 1.65;
  }
  const profile = [[0, 1.12], [0.42, 1.14], [0.49, 1.24], [0.51, 1.55], [0.55, 1.95], [0.53, 2.2], [0.42, 2.42], [0.24, 2.54], [0, 2.56]];
  const curve = new THREE.SplineCurve(profile.map(([x, y]) => new THREE.Vector2(x, y))).getPoints(60).map((p) => new THREE.Vector2(Math.max(p.x, 0), p.y));
  mesh(new THREE.LatheGeometry(curve, 64), shirt, g).scale.z = 0.76;
  mesh(new THREE.CylinderGeometry(0.17, 0.2, 0.4, 32), skin, g, 0, 2.62, 0);
  const collar = mesh(new THREE.TorusGeometry(0.22, 0.045, 16, 48), shirt, g, 0, 2.53, 0);
  collar.rotation.x = Math.PI / 2;

  const head = new THREE.Group();
  head.position.set(0, 3.22, 0.04);
  g.add(head);
  ball(0.56, skin, head, 0, 0, 0, 0.95, 1.06, 0.94);
  for (const s of [-1, 1]) {
    ball(0.12, skin, head, s * 0.54, -0.04, 0, 0.6, 1, 0.8);
    ball(0.062, M.ink, head, s * 0.19, 0.03, 0.5, 1, 1.25, 0.6);
    ball(0.018, M.white, head, s * 0.19 - 0.018, 0.06, 0.54);
    const brow = mesh(new THREE.CapsuleGeometry(0.024, 0.13, 8, 16), hair, head, s * 0.2, 0.21, 0.49);
    brow.rotation.z = Math.PI / 2 - s * 0.14;
  }
  ball(0.085, skin, head, 0, -0.08, 0.55, 0.9, 0.9, 0.9);
  const smile = mesh(new THREE.TorusGeometry(0.12, 0.02, 12, 32, Math.PI * 0.8), M.mouth, head, 0, -0.17, 0.495);
  smile.rotation.set(0.25, 0, Math.PI * 1.1);
  const cap = mesh(new THREE.SphereGeometry(0.6, 64, 40, 0, Math.PI * 2, 0, Math.PI * 0.5), hair, head, 0, 0.02, -0.012);
  cap.scale.set(0.935, 1.035, 0.93);
  cap.rotation.x = -0.4;
  if (style !== "long") {
    ball(0.3, hair, head, -0.14, 0.5, 0.26, 1.25, 0.5, 0.75).rotation.z = 0.2;
    ball(0.24, hair, head, 0.22, 0.5, 0.24, 1.15, 0.5, 0.75).rotation.z = -0.35;
  }
  if (style === "bun") ball(0.29, hair, head, 0, 0.3, -0.68);
  if (style === "beard") {
    const beard = mesh(new THREE.SphereGeometry(0.585, 64, 40, 0, Math.PI * 2, Math.PI * 0.64, Math.PI * 0.36), hair, head, 0, 0, 0.006);
    beard.scale.set(0.945, 1.07, 0.945);
    for (const s of [-1, 1]) {
      ball(0.1, hair, head, s * 0.1, -0.17, 0.53, 1.25, 0.5, 0.55).rotation.z = -s * 0.3;
      limb([V(s * 0.5, 0.12, 0.06), V(s * 0.5, -0.1, 0.12), V(s * 0.45, -0.27, 0.17)], 0.06, hair, head);
    }
    smile.position.set(0, -0.24, 0.53);
  }
  if (style === "long") {
    ball(0.62, hair, head, 0, -0.32, -0.24, 1.04, 1.45, 0.62);
    for (const s of [-1, 1]) {
      limb([V(s * 0.5, 0.25, 0.08), V(s * 0.58, -0.25, 0.06), V(s * 0.53, -0.8, 0.08)], 0.12, hair, head);
      ball(0.3, hair, head, s * 0.2, 0.42, 0.33, 1.05, 0.52, 0.6).rotation.z = -s * 0.42;
      const lens = mesh(new THREE.TorusGeometry(0.15, 0.02, 16, 48), M.ink, head, s * 0.19, 0.02, 0.57);
      lens.rotation.y = s * 0.2;
    }
    mesh(new THREE.CapsuleGeometry(0.016, 0.06, 6, 12), M.ink, head, 0, 0.04, 0.595).rotation.z = Math.PI / 2;
  }
  g.userData.head = head;
  return g;
}
export function arm(g, shirt, skin, shoulder, elbow, hand) {
  limb([shoulder, elbow, shoulder.clone().lerp(hand, 0).copy(elbow).lerp(hand, 0.72)], 0.165, shirt, g);
  limb([elbow.clone().lerp(hand, 0.7), hand], 0.115, skin, g);
  ball(0.175, skin, g, ...hand.toArray());
}
