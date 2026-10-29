// Interactive 3-D head: translucent scalp, procedural brain, 10-20 electrodes, 18 bipolar channels.
// Drag to rotate, wheel to zoom, hover a channel for its meaning, click to select it.
// Coordinates: x = LEFT, y = up (vertex), z = front (nose) — a right-handed frame, so anatomy is not mirrored.
// Default view: from above and behind, nose up, left hemisphere on the left (the usual EEG map view).

import * as THREE from "./vendor/three.module.min.js";
import { CHAINS, CHANNELS } from "./guide.js";

// Position on the scalp: polar angle from the vertex (deg) and azimuth from the nose (deg, + = left).
// Derived from the 10-20 rule: nasion–inion and ear–ear arcs split into 10 % / 20 % steps.
const POLAR = {
  FP1: [72, 18], FP2: [72, -18], F7: [72, 54], F8: [72, -54], T7: [72, 90], T8: [72, -90],
  P7: [72, 126], P8: [72, -126], O1: [72, 162], O2: [72, -162],
  F3: [50, 40], F4: [50, -40], C3: [36, 90], C4: [36, -90], P3: [50, 140], P4: [50, -140],
  FZ: [36, 0], CZ: [0, 0], PZ: [36, 180],
};
const SCALE = new THREE.Vector3(0.9, 0.95, 1.05);          // head is longer than wide
const C = {
  arc: 0x9aa3ad, selected: 0x16181b, dropped: 0xa8322a, model: 0x1f4e8c, hover: 0x1f4e8c,
  electrode: 0xf6f7f8, brain: 0xcdbfb7, scalp: 0xdfe4ea,
};

function unit(polarDeg, azDeg) {
  const p = THREE.MathUtils.degToRad(polarDeg), a = THREE.MathUtils.degToRad(azDeg);
  return new THREE.Vector3(Math.sin(p) * Math.sin(a), Math.cos(p), Math.sin(p) * Math.cos(a));
}
const onScalp = (u, r = 1) => u.clone().multiplyScalar(r).multiply(SCALE);

// ------------------------------------------------------------------ procedural brain
function brainHemisphere(side) {
  const g = new THREE.SphereGeometry(1, 128, 96);
  const pos = g.attributes.position;
  const v = new THREE.Vector3();
  // fixed pseudo-random directions -> a network of grooves that reads as gyri and sulci
  const dirs = [[0.8, 0.3, 0.5], [-0.2, 0.9, 0.4], [0.5, -0.4, 0.8], [0.9, -0.1, -0.4], [0.1, 0.5, -0.9],
    [-0.6, -0.6, 0.5]].map((d) => new THREE.Vector3(...d).normalize());
  const freq = [11, 13, 9.5, 12, 10.5, 14];
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    let s = 0;
    dirs.forEach((d, k) => { s += Math.sin(freq[k] * v.dot(d) + k * 1.7); });
    const ridge = Math.abs(s) / 3;                                        // ~0 on a groove
    const groove = 1 - THREE.MathUtils.smoothstep(ridge, 0.0, 0.22);
    const r = 1 - 0.085 * groove;
    v.multiplyScalar(r);
    // flatten the medial wall so the two hemispheres face each other across the fissure
    if (v.x * side < -0.82) v.x = side * (-0.82 - (Math.abs(v.x) - 0.82) * 0.2);
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: C.brain, roughness: 0.85, metalness: 0 }));
  m.scale.set(0.4, 0.5, 0.8);
  m.position.set(side * 0.37, 0.22, -0.03);
  return m;
}

// ------------------------------------------------------------------ the view
export class HeadView {
  constructor(container, { channels, pairs, onToggle = null, labels = true } = {}) {
    this.el = container;
    this.channels = channels;
    this.pairs = pairs;
    this.onToggle = onToggle;
    this.state = { selected: new Set(), dropped: new Set(), importance: null, highlight: null };
    this.yaw = Math.PI;
    this.pitch = 1.5;                // from above (slightly behind): nose up, left on the left
    this.tilt = { x: 0, y: 0 };
    this.target = { x: 0, y: 0 };
    this.distance = 5.4;
    this.reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a9099, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(2, 4, 3);
    this.scene.add(key);

    this.head = new THREE.Group();
    this.scene.add(this.head);
    this._build(labels);
    this._bind();
    new ResizeObserver(() => this.resize()).observe(this.el);
    this.resize();
  }

  _build(withLabels) {
    // scalp (upper part of an ellipsoid) — translucent so the brain stays visible
    const scalpGeo = new THREE.SphereGeometry(1, 72, 48, 0, Math.PI * 2, 0, Math.PI * 0.6);
    const scalp = new THREE.Mesh(scalpGeo, new THREE.MeshStandardMaterial({
      color: C.scalp, transparent: true, opacity: 0.22, roughness: 0.6, depthWrite: false, side: THREE.DoubleSide,
    }));
    scalp.scale.copy(SCALE);
    this.head.add(scalp);
    const rim = new THREE.Mesh(new THREE.TorusGeometry(1, 0.006, 8, 160),
      new THREE.MeshBasicMaterial({ color: 0x8a939c }));
    rim.rotation.x = Math.PI / 2;
    rim.position.y = Math.cos(Math.PI * 0.6);
    rim.scale.set(SCALE.x * Math.sin(Math.PI * 0.6), SCALE.z * Math.sin(Math.PI * 0.6), 1);
    this.head.add(rim);
    // nose and ears for orientation
    const nose = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.22, 24),
      new THREE.MeshStandardMaterial({ color: 0xc7ccd2, roughness: 0.7 }));
    nose.rotation.x = Math.PI / 2;
    nose.position.set(0, -0.12, SCALE.z * 1.0 + 0.04);
    this.head.add(nose);
    for (const s of [-1, 1]) {
      const ear = new THREE.Mesh(new THREE.SphereGeometry(0.1, 24, 16),
        new THREE.MeshStandardMaterial({ color: 0xc7ccd2, roughness: 0.7 }));
      ear.scale.set(0.45, 1.2, 0.8);
      ear.position.set(s * (SCALE.x + 0.02), -0.12, 0);
      this.head.add(ear);
    }
    this.head.add(brainHemisphere(-1), brainHemisphere(1));

    // electrodes
    this.electrodes = {};
    const eGeo = new THREE.SphereGeometry(0.038, 20, 14);
    const eMat = new THREE.MeshStandardMaterial({ color: C.electrode, roughness: 0.4 });
    for (const [name, [p, a]] of Object.entries(POLAR)) {
      const u = unit(p, a);
      const m = new THREE.Mesh(eGeo, eMat);
      m.position.copy(onScalp(u, 1.02));
      this.head.add(m);
      this.electrodes[name] = { mesh: m, unit: u };
    }

    // channels: arcs along the scalp surface between their two electrodes
    this.arcs = {};
    this.channels.forEach((ch, i) => {
      const [a, b] = this.pairs[i];
      const ua = this.electrodes[a].unit, ub = this.electrodes[b].unit;
      const pts = [];
      for (let k = 0; k <= 24; k++) {
        const t = k / 24;
        const q = new THREE.Vector3().copy(ua).lerp(ub, t).normalize();       // ≈ great-circle
        pts.push(onScalp(q, 1.03));
      }
      const curve = new THREE.CatmullRomCurve3(pts);
      const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 48, 0.02, 10, false),
        new THREE.MeshStandardMaterial({ color: C.arc, roughness: 0.5 }));
      mesh.userData.channel = ch;
      mesh.userData.mid = curve.getPoint(0.5);
      this.head.add(mesh);
      this.arcs[ch] = mesh;
    });

    // HTML overlay: electrode labels + tooltip
    this.overlay = document.createElement("div");
    this.overlay.className = "head-overlay";
    this.el.appendChild(this.overlay);
    this.labelEls = {};
    if (withLabels) {
      for (const name of Object.keys(this.electrodes)) {
        const d = document.createElement("span");
        d.className = "head-label";
        d.textContent = name.length > 2 ? name[0] + name.slice(1).toLowerCase() : name.replace("Z", "z");
        this.overlay.appendChild(d);
        this.labelEls[name] = d;
      }
    }
    this.tip = document.createElement("div");
    this.tip.className = "head-tip";
    this.tip.hidden = true;
    this.el.appendChild(this.tip);
  }

  _bind() {
    const cv = this.renderer.domElement;
    cv.style.touchAction = "none";
    this.ray = new THREE.Raycaster();
    this.mouse = new THREE.Vector2();
    let drag = null;
    cv.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch, moved: false };
      cv.setPointerCapture(e.pointerId);
    });
    cv.addEventListener("pointermove", (e) => {
      const r = cv.getBoundingClientRect();
      const mx = (e.clientX - r.left) / r.width, my = (e.clientY - r.top) / r.height;
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        this.yaw = drag.yaw + dx * 0.01;
        this.pitch = THREE.MathUtils.clamp(drag.pitch + dy * 0.01, -0.3, 1.45);
        this.tip.hidden = true;
      } else {
        // the head leans slightly towards the pointer
        if (!this.reduceMotion) this.target = { x: (my - 0.5) * 0.25, y: (mx - 0.5) * 0.45 };
        this._hover(mx, my, e.clientX - r.left, e.clientY - r.top);
      }
      this.request();
    });
    const end = (e) => {
      if (drag && !drag.moved && this.hovered && this.onToggle) this.onToggle(this.hovered);
      drag = null;
      if (cv.hasPointerCapture(e.pointerId)) cv.releasePointerCapture(e.pointerId);
    };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);
    cv.addEventListener("pointerleave", () => {
      this.target = { x: 0, y: 0 };
      this._setHover(null);
      this.tip.hidden = true;
      this.request();
    });
    cv.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.distance = THREE.MathUtils.clamp(this.distance * (1 + Math.sign(e.deltaY) * 0.08), 3.4, 9);
      this.request();
    }, { passive: false });
  }

  _hover(mx, my, px, py) {
    this.mouse.set(mx * 2 - 1, -(my * 2 - 1));
    this.ray.setFromCamera(this.mouse, this.camera);
    const hit = this.ray.intersectObjects(Object.values(this.arcs), false)[0];
    const ch = hit ? hit.object.userData.channel : null;
    this._setHover(ch);
    if (!ch) { this.tip.hidden = true; return; }
    const info = CHANNELS[ch];
    const imp = this.state.importance ? this.state.importance[ch] : null;
    this.tip.innerHTML = `<b>${ch}</b><span>${CHAINS[info[0]]}</span><span>${info[1]}</span>` +
      (imp !== null && imp !== undefined ? `<span>${(100 * imp).toFixed(1)} % of the evidence in the explained window</span>` : "") +
      (this.state.dropped.has(ch) ? "<span>Removed by the current perturbation</span>" : "") +
      (this.onToggle ? '<span class="muted">Click to select</span>' : "");
    this.tip.hidden = false;
    // keep the box inside the frame: flip to the left / above the pointer when needed
    const w = this.el.clientWidth, h = this.el.clientHeight;
    const tw = this.tip.offsetWidth, th = this.tip.offsetHeight;
    const left = px + 14 + tw > w ? px - 14 - tw : px + 14;
    const top = py + 14 + th > h ? py - 14 - th : py + 14;
    this.tip.style.left = `${Math.max(4, left)}px`;
    this.tip.style.top = `${Math.max(4, top)}px`;
  }

  _setHover(ch) {
    if (this.hovered === ch) return;
    this.hovered = ch;
    this.renderer.domElement.style.cursor = ch && this.onToggle ? "pointer" : "grab";
    this._paint();
  }

  setState(s) {
    Object.assign(this.state, s);
    this._paint();
  }

  view(name) {
    const v = { top: [Math.PI, 1.45], front: [0, 0.25], left: [Math.PI / 2, 0.25], right: [-Math.PI / 2, 0.25],
      back: [Math.PI, 0.25], default: [Math.PI, 1.5] }[name];
    [this.yaw, this.pitch] = v;
    this.request();
  }

  _paint() {
    const { selected, dropped, importance, highlight } = this.state;
    const max = importance ? Math.max(...Object.values(importance)) || 1 : 1;
    const lo = new THREE.Color(0xc9d3df), hi = new THREE.Color(C.model);
    for (const [ch, m] of Object.entries(this.arcs)) {
      let colour = new THREE.Color(C.arc), scale = 1;
      if (importance && importance[ch] !== undefined) {
        const t = importance[ch] / max;
        colour = lo.clone().lerp(hi, t);
        scale = 0.8 + 0.9 * t;
      }
      if (dropped.has(ch)) { colour = new THREE.Color(C.dropped); scale = 0.6; }
      if (selected.has(ch)) { colour = new THREE.Color(C.selected); scale = Math.max(scale, 1.25); }
      if (ch === this.hovered || ch === highlight) { colour = new THREE.Color(C.hover); scale = 1.7; }
      m.material.color.copy(colour);
      m.material.opacity = dropped.has(ch) ? 0.75 : 1;
      m.material.transparent = dropped.has(ch);
      m.scale.setScalar(1);
      // thickness: rebuild is costly; emulate by scaling around the head centre (arcs sit on the scalp)
      m.userData.thick = scale;
    }
    this._applyThickness();
    this.request();
  }

  _applyThickness() {
    for (const m of Object.values(this.arcs)) {
      const t = m.userData.thick || 1;
      if (m.userData.appliedThick === t) continue;
      const geo = m.geometry;
      const curve = geo.parameters.path;
      m.geometry.dispose();
      m.geometry = new THREE.TubeGeometry(curve, 48, 0.02 * t, 10, false);
      m.userData.appliedThick = t;
    }
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = `${w}px`;
    this.renderer.domElement.style.height = `${h}px`;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.request();
  }

  request() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = null; this._frame(); });
  }

  _frame() {
    // ease the pointer-driven lean
    const k = this.reduceMotion ? 1 : 0.15;
    this.tilt.x += (this.target.x - this.tilt.x) * k;
    this.tilt.y += (this.target.y - this.tilt.y) * k;
    const pitch = THREE.MathUtils.clamp(this.pitch + this.tilt.x, -0.4, 1.52), yaw = this.yaw + this.tilt.y;
    const d = this.distance;
    this.camera.position.set(d * Math.cos(pitch) * Math.sin(yaw), d * Math.sin(pitch) + 0.1,
      d * Math.cos(pitch) * Math.cos(yaw));
    this.camera.lookAt(0, 0.05, 0);
    this.renderer.render(this.scene, this.camera);
    this._labels();
    if (Math.abs(this.target.x - this.tilt.x) + Math.abs(this.target.y - this.tilt.y) > 1e-3) this.request();
  }

  _labels() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    const camDir = new THREE.Vector3();
    for (const [name, { mesh }] of Object.entries(this.electrodes)) {
      const el = this.labelEls[name];
      if (!el) continue;
      const p = mesh.position.clone();
      const facing = p.clone().normalize().dot(camDir.copy(this.camera.position).sub(p).normalize());
      p.project(this.camera);
      el.style.transform = `translate(${((p.x + 1) / 2) * w}px, ${((1 - p.y) / 2) * h - 14}px) translate(-50%, -50%)`;
      el.style.opacity = facing > -0.1 ? "1" : "0";
    }
  }
}
