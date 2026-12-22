// 3D view: strands as instanced tubes, plus an unseen surface mesh for picking.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const NO_DATA = -1000;

const VERT = `
attribute vec3 p0, p1, d0, d1; attribute vec2 size; attribute float value;
attribute float cap;
uniform float warp, cut, hideBelow;
varying vec3 vNormal; varying float vValue;
void main() {
  vValue = value;
  vec3 drop = vec3(0., 0., size.y * .5);
  vec3 a = p0 - drop + d0 * warp, b = p1 - drop + d1 * warp;
  vec3 dir = normalize(b - a);
  vec3 side = normalize(cross(dir, vec3(0., 0., 1.)));
  vec3 up = cross(side, dir);
  float over = size.x * .2 * (position.x * 2. - 1.);
  vec3 p = mix(a, b, position.x) + dir * over + side * position.y * size.x * .5 + up * position.z * size.y * .5;
  vNormal = cap != 0. ? dir * cap : normalize(side * position.y * size.y + up * position.z * size.x);
  gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.);
  if (p0.z > cut || value < hideBelow) gl_Position = vec4(2., 2., 2., 1.);
}`;
const FRAG = `
uniform sampler2D ramp; uniform vec3 noData; uniform vec3 eye;
varying vec3 vNormal; varying float vValue;
void main() {
  vec3 c = vValue < -100. ? noData : texture2D(ramp, vec2(clamp(vValue, .002, .998), .5)).rgb;
  float light = .74 + .2 * abs(dot(normalize(vNormal), eye)) + .1 * max(vNormal.z, 0.);
  gl_FragColor = vec4(c * light, 1.);
}`;

function tube(sides) {
  // position = (end 0|1, cos, sin); side vertices are shared, caps get their own.
  const pos = [], cap = [], index = [];
  const r = sides === 4 ? Math.SQRT2 : 1;
  const ring = (t, c) => {
    const start = pos.length / 3;
    for (let i = 0; i < sides; i++) {
      const a = (i + .5) / sides * 2 * Math.PI;
      pos.push(t, Math.cos(a) * r, Math.sin(a) * r); cap.push(c);
    }
    return start;
  };
  const a = ring(0, 0), b = ring(1, 0), c = ring(0, -1), d = ring(1, 1);
  for (let i = 0; i < sides; i++) {
    const j = (i + 1) % sides;
    index.push(a + i, b + i, b + j, a + i, b + j, a + j);
    if (i > 1) index.push(c, c + i, c + i - 1, d, d + i - 1, d + i);
  }
  return { pos, cap, index };
}

export class Viewer {
  constructor(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.localClippingEnabled = true;
    host.prepend(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, .1, 5000);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.addEventListener("change", () => this.draw());
    this.ray = new THREE.Raycaster();
    this.clip = new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e9);
    this.marks = new THREE.Group();
    this.scene.add(this.marks);
    this.uniforms = {
      warp: { value: 0 }, cut: { value: 1e9 }, hideBelow: { value: -1e9 }, ramp: { value: null },
      noData: { value: new THREE.Vector3(.5, .5, .5) }, eye: { value: new THREE.Vector3(0, 0, 1) },
    };
    this.material = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms: this.uniforms, side: THREE.DoubleSide });
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  draw() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => {
      this.pending = 0;
      this.camera.getWorldDirection(this.uniforms.eye.value);
      this.scene.background = new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue("--page").trim());
      this.renderer.render(this.scene, this.camera);
    });
  }

  setGeometry(g, min, max, keepCamera) {
    if (this.strands) { this.scene.remove(this.strands); this.strands.geometry.dispose(); }
    const n = g.feature.length, t = tube(n < 150000 ? 8 : 4);
    const geo = new THREE.InstancedBufferGeometry();
    geo.instanceCount = n;
    geo.setIndex(t.index);
    geo.setAttribute("position", new THREE.Float32BufferAttribute(t.pos, 3));
    geo.setAttribute("cap", new THREE.Float32BufferAttribute(t.cap, 1));
    const inst = (name, array, k) => geo.setAttribute(name, new THREE.InstancedBufferAttribute(array, k));
    inst("p0", g.p0, 3); inst("p1", g.p1, 3); inst("size", g.size, 2);
    inst("d0", new Float32Array(3 * n), 3); inst("d1", new Float32Array(3 * n), 3);
    inst("value", new Float32Array(n), 1);
    this.strands = new THREE.Mesh(geo, this.material);
    this.strands.frustumCulled = false;
    this.scene.add(this.strands);

    const quads = g.corners.length / 12, idx = new Uint32Array(quads * 6);
    for (let q = 0; q < quads; q++) idx.set([4 * q, 4 * q + 1, 4 * q + 2, 4 * q, 4 * q + 2, 4 * q + 3], 6 * q);
    const pick = new THREE.BufferGeometry();
    pick.setAttribute("position", new THREE.BufferAttribute(g.corners, 3));
    pick.setIndex(new THREE.BufferAttribute(idx, 1));
    this.pickMesh = new THREE.Mesh(pick, new THREE.MeshBasicMaterial({ side: THREE.FrontSide }));

    this.min = new THREE.Vector3(...min); this.max = new THREE.Vector3(...max);
    this.span = this.min.distanceTo(this.max);
    this.stage();
    if (!keepCamera) {
      const mid = this.min.clone().add(this.max).multiplyScalar(.5);
      this.controls.target.copy(mid);
      this.camera.position.copy(mid).add(new THREE.Vector3(-.9, -1.5, 1.0).normalize().multiplyScalar(this.span * 2.1));
      this.camera.near = this.span / 200; this.camera.far = this.span * 50;
      this.camera.updateProjectionMatrix();
      this.controls.update();
    }
    this.draw();
  }

  stage() {
    if (this.bed) this.scene.remove(this.bed);
    this.bed = new THREE.Group();
    const step = 10 ** Math.round(Math.log10(this.span / 6)), size = Math.ceil(this.span * 1.6 / step) * step;
    const grid = new THREE.GridHelper(size, Math.round(size / step), 0x888888, 0x888888);
    grid.material.transparent = true; grid.material.opacity = .25;
    grid.rotation.x = Math.PI / 2;
    grid.position.set((this.min.x + this.max.x) / 2, (this.min.y + this.max.y) / 2, this.min.z - .02);
    this.bed.add(grid);
    const origin = new THREE.Vector3(this.min.x - this.span * .15, this.min.y - this.span * .15, this.min.z), len = this.span * .16;
    [["X", 1, 0, 0, 0xdc3c3d], ["Y", 0, 1, 0, 0x0a9a20], ["Z", 0, 0, 1, 0x338ced]].forEach(([name, x, y, z, color]) => {
      const dir = new THREE.Vector3(x, y, z);
      this.bed.add(new THREE.ArrowHelper(dir, origin, len, color, len * .2, len * .1));
      const c = document.createElement("canvas"); c.width = c.height = 64;
      const ctx = c.getContext("2d");
      ctx.font = "bold 48px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillStyle = "#" + color.toString(16).padStart(6, "0"); ctx.fillText(name, 32, 34);
      const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c) }));
      label.position.copy(origin).addScaledVector(dir, len * 1.2); label.scale.setScalar(len * .3);
      this.bed.add(label);
    });
    this.scene.add(this.bed);
  }

  // values are 0..1 along the ramp; NaN means "no result here"
  setColors(values, stops, noData) {
    const attr = this.strands.geometry.getAttribute("value");
    for (let i = 0; i < values.length; i++) attr.array[i] = Number.isNaN(values[i]) ? NO_DATA : values[i];
    attr.needsUpdate = true;
    this.uniforms.ramp.value?.dispose();
    const tex = new THREE.DataTexture(rampBytes(stops), 256, 1);
    tex.magFilter = tex.minFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    this.uniforms.ramp.value = tex;
    this.uniforms.noData.value.set(...hex(noData).map(v => v / 255));
    this.draw();
  }

  setDisplacement(d0, d1) {
    for (const [name, d] of [["d0", d0], ["d1", d1]]) {
      const attr = this.strands.geometry.getAttribute(name);
      if (d) attr.array.set(d); else attr.array.fill(0);
      attr.needsUpdate = true;
    }
    this.draw();
  }

  set(name, v) {
    this.uniforms[name].value = v;
    if (name === "cut") this.clip.constant = v;
    this.draw();
  }

  pick(event) {
    if (!this.pickMesh) return null;
    const r = this.renderer.domElement.getBoundingClientRect();
    const at = new THREE.Vector2((event.clientX - r.left) / r.width * 2 - 1, 1 - (event.clientY - r.top) / r.height * 2);
    this.ray.setFromCamera(at, this.camera);
    const hit = this.ray.intersectObject(this.pickMesh).find(h => h.point.z <= this.uniforms.cut.value + 1e-3);
    return hit ? { face: Math.floor(hit.faceIndex / 2), point: hit.point.toArray() } : null;
  }

  // groups: [{faces, color, opacity, arrow: {dir, at, outward}}]
  setMarks(groups, corners, normals, spot) {
    for (const o of [...this.marks.children]) { this.marks.remove(o); o.geometry?.dispose(); o.dispose?.(); }
    const lift = this.span * .002;
    if (spot) {
      const c = document.createElement("canvas"); c.width = c.height = 64;
      const ctx = c.getContext("2d");
      ctx.strokeStyle = spot.color; ctx.lineWidth = 6;
      ctx.beginPath(); ctx.arc(32, 32, 26, 0, 7); ctx.stroke();
      const ring = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, sizeAttenuation: false }));
      ring.position.set(...spot.at); ring.scale.setScalar(.035); ring.renderOrder = 6;
      this.marks.add(ring);
    }
    for (const g of groups) {
      const pos = new Float32Array(g.faces.length * 18);
      g.faces.forEach((f, i) => [0, 1, 2, 0, 2, 3].forEach((c, k) => {
        for (let d = 0; d < 3; d++) pos[18 * i + 3 * k + d] = corners[12 * f + 3 * c + d] + normals[3 * f + d] * lift;
      }));
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      this.marks.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
        color: g.color, transparent: true, opacity: g.opacity, side: THREE.DoubleSide, depthWrite: false, clippingPlanes: [this.clip],
        polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 })));
      if (g.arrow) {
        const dir = new THREE.Vector3(...g.arrow.dir), len = this.span * .2, from = new THREE.Vector3(...g.arrow.at);
        if (!g.arrow.outward) from.addScaledVector(dir, -len);
        const arrow = new THREE.ArrowHelper(dir, from, len, g.color, len * .28, len * .16);
        for (const part of [arrow.line, arrow.cone]) { part.material.depthTest = false; part.renderOrder = 5; }
        this.marks.add(arrow);
      }
    }
    this.draw();
  }
}

const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));

// stops: list of hex colors spread evenly; {steps: [...]} gives flat bands
function rampBytes(stops) {
  const flat = !!stops.steps, list = (stops.steps || stops).map(hex), out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255 * (list.length - 1), a = Math.floor(t), b = Math.min(a + 1, list.length - 1);
    const c = flat ? list[Math.min(Math.floor(i / 256 * list.length), list.length - 1)] : list[a].map((v, k) => v + (list[b][k] - v) * (t - a));
    out.set([...c, 255], 4 * i);
  }
  return out;
}
