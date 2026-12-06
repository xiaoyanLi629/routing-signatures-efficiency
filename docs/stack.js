// The live object of the stage: the seven group-mean task maps of the paper (Fig. 1), stacked as translucent layers.
// Clicking a layer leaves that task out of the routing profile. Everything here is group-level; the maps come from
// data/task_maps.png (decoded from the paper's figure by tools/make_page_data.py).
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

export const TASKS = [
  { id: 'WM', name: 'Working memory', short: 'Working memory', contrast: '2-back vs 0-back' },
  { id: 'MOTOR', name: 'Motor', short: 'Motor', contrast: 'five movements vs fixation' },
  { id: 'LANGUAGE', name: 'Language', short: 'Language', contrast: 'story vs math' },
  { id: 'SOCIAL', name: 'Social cognition', short: 'Social', contrast: 'mental vs random motion' },
  { id: 'RELATIONAL', name: 'Relational processing', short: 'Relational', contrast: 'relational vs match' },
  { id: 'EMOTION', name: 'Emotion', short: 'Emotion', contrast: 'fearful faces vs shapes' },
  { id: 'GAMBLING', name: 'Gambling', short: 'Gambling', contrast: 'win vs loss' },
];

const PLANE_W = 3.1, PLANE_H = (3.1 * 322) / 256, GAP = 1.2, SLIDE = 2.4, HELIX_R = 2.3, DTHETA = 0.66;
const theta = (i) => (i - 3) * DTHETA;   // the layout is a helix: only a way to keep the seven maps from hiding one another

export class Tw {
  constructor(v = 0) { this.from = v; this.to = v; this.t0 = -1e9; this.dur = 0.8; }
  get(now) { const k = Math.min(1, Math.max(0, (now - this.t0) / this.dur)); return this.from + (this.to - this.from) * (1 - Math.pow(1 - k, 3)); }
  set(to, now, dur = 0.8) { this.from = this.get(now); this.to = to; this.t0 = now; this.dur = Math.max(dur, 0.001); }
  jump(v) { this.from = v; this.to = v; this.t0 = -1e9; }
}

const VERT = `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const FRAG = `
uniform sampler2D uMap; uniform float uTile; uniform float uFill; uniform float uLine; uniform float uGlow;
varying vec2 vUv;
void main(){
  vec4 t = texture2D(uMap, vec2((vUv.x + uTile) / 7.0, vUv.y));
  float v = t.r * 2.0 - 1.0;
  float m = smoothstep(0.35, 0.65, t.b);
  float s = smoothstep(0.07, 0.72, abs(v));
  vec3 neg = vec3(0.20, 0.50, 1.00), pos = vec3(1.00, 0.38, 0.30);
  vec3 c = v > 0.0 ? pos : neg;
  float a = m * (0.09 + 0.88 * s) * uFill;
  float la = t.g * m * uLine;
  vec3 lc = vec3(0.74, 0.82, 1.0);
  vec3 col = mix(c, lc, clamp(la / (a + la + 1e-4), 0.0, 1.0)) * (1.0 + 0.25 * uGlow);
  gl_FragColor = vec4(col, clamp(a + la, 0.0, 1.0));
}`;

export async function createStack({ canvas, viewer, rail, leaders, reduced, onHover, onPick }) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
  } catch (e) { return null; }
  if (!renderer.getContext()) return null;
  renderer.setClearColor(0x000000, 0);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(27, 1, 0.1, 100);
  const R = 23, az = 0.62, el = 0.6;
  camera.position.set(R * Math.sin(az) * Math.cos(el), R * Math.sin(el), R * Math.cos(az) * Math.cos(el));
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false; controls.enableDamping = true; controls.dampingFactor = 0.08;
  controls.minDistance = 14; controls.maxDistance = 38;
  controls.minPolarAngle = 0.35; controls.maxPolarAngle = Math.PI / 2 + 0.25;
  controls.rotateSpeed = 0.7; controls.zoomSpeed = 0.6;
  controls.target.set(0, 0, 0);

  const loader = new THREE.TextureLoader();
  const tex = await new Promise((res, rej) => loader.load('data/task_maps.png', res, undefined, rej));
  tex.colorSpace = THREE.NoColorSpace;
  tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  tex.generateMipmaps = true; tex.minFilter = THREE.LinearMipmapLinearFilter; tex.magFilter = THREE.LinearFilter;

  const group = new THREE.Group();
  scene.add(group);
  const geo = new THREE.PlaneGeometry(PLANE_W, PLANE_H);
  geo.rotateX(-Math.PI / 2);
  const layers = TASKS.map((t, i) => {
    const mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { uMap: { value: tex }, uTile: { value: i }, uFill: { value: 1 }, uLine: { value: 0.8 }, uGlow: { value: 0 } },
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(HELIX_R * Math.sin(theta(i)), (3 - i) * GAP, HELIX_R * Math.cos(theta(i)));
    mesh.userData.i = i;
    group.add(mesh);
    return { mesh, mat, drop: new Tw(0), dim: 1, glow: 0 };
  });
  // a thin ring around the working-memory layer: the task that also defines the efficiency groups
  const ringGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-PLANE_W / 2 - 0.05, 0, -PLANE_H / 2 - 0.05), new THREE.Vector3(PLANE_W / 2 + 0.05, 0, -PLANE_H / 2 - 0.05),
    new THREE.Vector3(PLANE_W / 2 + 0.05, 0, PLANE_H / 2 + 0.05), new THREE.Vector3(-PLANE_W / 2 - 0.05, 0, PLANE_H / 2 + 0.05)]);
  const ring = new THREE.LineLoop(ringGeo, new THREE.LineBasicMaterial({ color: 0xc9d6ff, transparent: true, opacity: 0.55 }));
  layers[0].mesh.add(ring);

  // ---- DOM: rail labels and leader lines ----
  const NS = 'http://www.w3.org/2000/svg';
  const labs = TASKS.map((t, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'lab'; b.dataset.i = i; b.setAttribute('aria-pressed', 'false');
    b.innerHTML = `<span class="n">${t.short}</span>` + (i === 0 ? '<span class="s">also defines the efficiency groups</span>' : '');
    rail.appendChild(b);
    return b;
  });
  const lines = TASKS.map(() => {
    const l = document.createElementNS(NS, 'line'), c = document.createElementNS(NS, 'circle');
    c.setAttribute('r', '2.5');
    leaders.append(l, c);
    return { l, c };
  });

  // ---- sizing ----
  let W = 1, H = 1;
  const resize = () => {
    W = viewer.clientWidth; H = viewer.clientHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(W, H, false);
    camera.aspect = W / H;
    // keep the stack and its rail inside the frame: widen the view on narrow, tall screens
    camera.fov = W < 700 ? 42 : 27;
    controls.target.set(0, W < 700 ? 0.3 : 0, 0);
    camera.updateProjectionMatrix();
    rail.classList.toggle('compact', W < 780);
  };
  new ResizeObserver(resize).observe(viewer);
  resize();

  // ---- interaction ----
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  let hover = -1, down = null;
  const pick = (e) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hits = ray.intersectObjects(layers.map((l) => l.mesh), false);
    for (const h of hits) {   // the first layer hit whose pixel carries a map
      const uv = h.uv, tile = h.object.userData.i;
      const x = Math.floor((uv.x * 256 + tile * 256)), y = Math.floor((1 - uv.y) * 322);
      if (maskAt(x, y)) return tile;
    }
    return -1;
  };
  // mask lookup from the atlas image, so that only the brain-shaped part of a layer is clickable
  let maskData = null;
  {
    const im = tex.image, c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
    const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(im, 0, 0);
    maskData = g.getImageData(0, 0, im.width, im.height);
  }
  const maskAt = (x, y) => { const w = maskData.width; if (x < 0 || y < 0 || x >= w || y >= maskData.height) return false; return maskData.data[(y * w + x) * 4 + 2] > 90; };
  const setHover = (i, fromDom = false) => {
    if (i === hover) return;
    hover = i;
    labs.forEach((b, k) => b.classList.toggle('hot', k === i));
    canvas.style.cursor = i >= 0 ? 'pointer' : '';
    if (onHover) onHover(i);
  };
  canvas.addEventListener('pointermove', (e) => { if (e.buttons) return; setHover(pick(e)); });
  canvas.addEventListener('pointerleave', () => setHover(-1));
  canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY }; });
  canvas.addEventListener('pointerup', (e) => {
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 6) { const i = pick(e); if (i >= 0 && onPick) onPick(i); }
    down = null;
  });
  labs.forEach((b, i) => {
    b.addEventListener('click', () => onPick && onPick(i));
    b.addEventListener('pointerenter', () => setHover(i));
    b.addEventListener('pointerleave', () => setHover(-1));
    b.addEventListener('focus', () => setHover(i));
    b.addEventListener('blur', () => setHover(-1));
  });

  // ---- per-frame ----
  const v3 = new THREE.Vector3();
  const proj = (x, y, z, mesh) => { v3.set(x, y, z).applyMatrix4(mesh.matrixWorld).project(camera); return [(v3.x * 0.5 + 0.5) * W, (-v3.y * 0.5 + 0.5) * H]; };
  let userMoved = false, ang = 0.35, lastNow = null, paused = false;
  // the ambient turn stops while the pointer is over the stage, so that labels hold still under the cursor
  viewer.addEventListener('pointerenter', () => { paused = true; });
  viewer.addEventListener('pointerleave', () => { paused = false; });
  controls.addEventListener('start', () => { userMoved = true; });

  function frame(now, { yaw, spin = true } = {}) {
    // ambient: the stack turns slowly about its own axis (stopped under reduced motion or after the visitor has moved it)
    if (yaw !== undefined) group.rotation.y = yaw;
    else {
      const dt = lastNow === null ? 0 : Math.min(0.1, Math.max(0, now - lastNow)); lastNow = now;
      if (!reduced && !paused) ang += dt * 0.085;
      group.rotation.y = ang;
    }
    controls.update();
    layers.forEach((L, i) => {
      const d = L.drop.get(now);
      L.mesh.position.x = (HELIX_R + d * SLIDE) * Math.sin(theta(i));
      L.mesh.position.z = (HELIX_R + d * SLIDE) * Math.cos(theta(i));
      const target = hover < 0 ? 1 : (i === hover ? 1.15 : 0.5);
      L.dim += (target - L.dim) * 0.18;
      L.mat.uniforms.uFill.value = (1 - 0.88 * d) * L.dim;
      L.mat.uniforms.uLine.value = (0.8 - 0.35 * d) * (hover === i ? 1.3 : 1);
      L.mat.uniforms.uGlow.value = hover === i ? 1 : 0;
    });
    ring.material.opacity = 0.55 * (1 - 0.8 * layers[0].drop.get(now));
    group.updateMatrixWorld(true);
    renderer.render(scene, camera);

    // rail labels and leaders
    const narrow = W < 700, labW = narrow ? 144 : 212;
    const rows = layers.map((L, i) => {
      const hw = PLANE_W / 2, hh = PLANE_H / 2;
      const cand = [[hw, 0], [-hw, 0], [0, hh], [0, -hh]].map(([x, z]) => proj(x, 0, z, L.mesh));
      cand.sort((a, b) => b[0] - a[0]);
      return { i, ax: cand[0][0], ay: cand[0][1] };
    });
    const order = rows.slice().sort((a, b) => a.ay - b.ay);
    const minGap = narrow ? 26 : 44;
    const ys = new Map();
    let prev = -1e9;
    order.forEach((r) => { const y = Math.max(r.ay, prev + minGap); ys.set(r.i, y); prev = y; });
    // shift the whole column back inside the frame if it overflowed
    const over = Math.max(...ys.values()) - (H - (narrow ? 215 : 90));
    if (over > 0) ys.forEach((y, k) => ys.set(k, y - over));
    const lx = W - labW - 10;
    rows.forEach((r) => {
      const y = ys.get(r.i), b = labs[r.i];
      b.style.transform = `translate(${lx}px, ${y - 14}px)`;
      const { l, c } = lines[r.i];
      l.setAttribute('x1', r.ax); l.setAttribute('y1', r.ay); l.setAttribute('x2', lx - 2); l.setAttribute('y2', y);
      c.setAttribute('cx', r.ax); c.setAttribute('cy', r.ay);
      const off = layers[r.i].drop.to > 0.5;
      l.classList.toggle('off', off); c.classList.toggle('off', off);
    });
  }

  return {
    frame, resize, userMoved: () => userMoved,
    setDrops(targets, now, dur) { layers.forEach((L, i) => L.drop.set(targets[i], now, dur)); labs.forEach((b, i) => b.setAttribute('aria-pressed', String(targets[i] > 0.5))); },
    jumpDrops(targets) { layers.forEach((L, i) => L.drop.jump(targets[i])); labs.forEach((b, i) => b.setAttribute('aria-pressed', String(targets[i] > 0.5))); },
    labels: labs,
  };
}
