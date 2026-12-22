// Turning clicks into sets of surface faces. A stroke is stored by position, not by
// face number, so it survives a change of element size.
export class Surface {
  constructor(corners, normals, size) {
    Object.assign(this, { corners, normals, size, n: corners.length / 12 });
    this.centers = new Float32Array(this.n * 3);
    this.flat = new Int8Array(this.n * 3);
    for (let f = 0; f < this.n; f++) {
      const c = k => [0, 1, 2].map(d => corners[12 * f + 3 * k + d]);
      const [a, b, m, e] = [c(0), c(1), c(2), c(3)];
      const u = b.map((v, d) => v - a[d]), w = e.map((v, d) => v - a[d]);
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      for (let d = 0; d < 3; d++) {
        this.centers[3 * f + d] = (a[d] + m[d]) / 2;
        this.flat[3 * f + d] = Math.abs(n[d]) < 1e-9 ? 0 : Math.sign(n[d]);
      }
    }
  }

  // Faces that share an edge, as linked lists keyed by edge midpoint.
  edges() {
    if (this.first) return;
    const lo = [Infinity, Infinity, Infinity];
    for (let i = 0; i < this.corners.length; i++) lo[i % 3] = Math.min(lo[i % 3], this.corners[i]);
    this.first = new Map(); this.next = new Int32Array(this.n * 4).fill(-1); this.keys = new Float64Array(this.n * 4);
    for (let f = 0; f < this.n; f++) for (let k = 0; k < 4; k++) {
      let key = 0;
      for (let d = 0; d < 3; d++) {
        const v = this.corners[12 * f + 3 * k + d] + this.corners[12 * f + 3 * ((k + 1) % 4) + d] - 2 * lo[d];
        key = key * 100000 + Math.round(v / this.size[d]);
      }
      const e = 4 * f + k;
      this.keys[e] = key; this.next[e] = this.first.get(key) ?? -1; this.first.set(key, e);
    }
  }

  dot(array, f, v) { return array[3 * f] * v[0] + array[3 * f + 1] * v[1] + array[3 * f + 2] * v[2]; }

  faces(stroke) {
    return stroke.tool === "brush" ? this.brush(stroke) : this.plane(stroke);
  }

  brush({ point: p, normal, radius }) {
    const out = [], c = this.centers, r2 = radius * radius;
    for (let f = 0; f < this.n; f++) {
      const x = c[3 * f] - p[0], y = c[3 * f + 1] - p[1], z = c[3 * f + 2] - p[2];
      if (x * x + y * y + z * z <= r2 && this.dot(this.normals, f, normal) > -.3) out.push(f);
    }
    return out.length ? out : [this.nearest(p)];
  }

  plane({ point, normal }) {
    this.edges();
    const near = Math.max(...this.size) * 1.1, seed = this.nearest(point, normal);
    const fits = f => {
      const c = this.centers, off = (c[3 * f] - point[0]) * normal[0] + (c[3 * f + 1] - point[1]) * normal[1] + (c[3 * f + 2] - point[2]) * normal[2];
      return Math.abs(off) < near && (this.dot(this.normals, f, normal) > .9 || this.dot(this.flat, f, normal) > .95);
    };
    const seen = new Uint8Array(this.n), out = [seed];
    seen[seed] = 1;
    for (let i = 0; i < out.length; i++) for (let k = 0; k < 4; k++)
      for (let e = this.first.get(this.keys[4 * out[i] + k]) ?? -1; e >= 0; e = this.next[e]) {
        const f = e >> 2;
        if (!seen[f]) { seen[f] = 1; if (fits(f)) out.push(f); }
      }
    return out;
  }

  nearest(p, normal) {
    let best = 0, dist = Infinity;
    const c = this.centers;
    for (let f = 0; f < this.n; f++) {
      if (normal && this.dot(this.flat, f, normal) < .3) continue;
      const d = (c[3 * f] - p[0]) ** 2 + (c[3 * f + 1] - p[1]) ** 2 + (c[3 * f + 2] - p[2]) ** 2;
      if (d < dist) { dist = d; best = f; }
    }
    return best;
  }

  stroke(hit, tool, radius) {
    const f = hit.face, flat = [...this.flat.subarray(3 * f, 3 * f + 3)], smooth = [...this.normals.subarray(3 * f, 3 * f + 3)];
    // Near an edge the smoothed normal tilts; a voxel-aligned face is then the better guess.
    const normal = this.dot(this.normals, f, flat) > .9 ? flat : smooth;
    return { tool, radius, point: hit.point, normal };
  }

  mean(faces) {
    const at = [0, 0, 0], normal = [0, 0, 0];
    for (const f of faces) for (let d = 0; d < 3; d++) { at[d] += this.centers[3 * f + d] / faces.length; normal[d] += this.normals[3 * f + d]; }
    const l = Math.hypot(...normal) || 1;
    return { at, normal: normal.map(v => v / l) };
  }
}
