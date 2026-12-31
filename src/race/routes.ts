import C from '../data/circuit.json';
/**
 * The championship circuit: Bahti Meskerem square, Nakfa, Tegadelti, Sematat and Harnet, the streets the Ministry of Information named in 2013 for the Asmara Circuito.
 * Every point comes from the street map; each keeps whether its street is one of the named ones. The joining streets and the turning point are this site's choice.
 */
export interface At { x: number; z: number; dx: number; dz: number; hw: number; k: number; name: number; doc: boolean; i: number; f: number }
type HT = (x: number, z: number) => number; const G = 9.81;
export class Track {
  len = 0; n = 0; x: Float32Array; z: Float32Array; hw: Float32Array; at_: Float32Array; k: Float32Array; line: Float32Array; vc: Float32Array; y: Float32Array; gr: Float32Array; names: string[]; nm: Uint8Array; doc: Uint8Array; climb = 0; docShare = 0;
  constructor(ht: HT, src: { names: string[]; pts: number[][] } = C as any) {
    const P = src.pts, n = this.n = P.length, F = () => new Float32Array(n); this.names = src.names; this.x = F(); this.z = F(); this.hw = F(); this.at_ = new Float32Array(n + 1); this.k = F(); this.line = F(); this.vc = F(); this.y = F(); this.gr = F(); this.nm = new Uint8Array(n); this.doc = new Uint8Array(n);
    P.forEach((p, i) => { this.x[i] = p[0]; this.z[i] = p[1]; this.hw[i] = p[2]; this.nm[i] = p[3]; this.doc[i] = p[4]; this.y[i] = ht(p[0], p[1]); }); for (let i = 0; i < n; i++) { const d = this.seg(i); this.at_[i + 1] = this.at_[i] + d; if (this.doc[i]) this.docShare += d; } this.len = this.at_[n]; this.docShare /= this.len;
    const I = (i: number) => (i + n) % n; for (let i = 0; i < n; i++) this.k[i] = this.curv(i, () => 0); { const s = this.k.slice(); for (let i = 0; i < n; i++) this.k[i] = (s[I(i - 1)] + 2 * s[i] + s[I(i + 1)]) / 4; }
    // the fast line: an elastic band pulled tight between the kerbs
    for (let q = 0; q < 260; q++) for (let j = 0; j < n; j++) { const i = q % 2 ? n - 1 - j : j, a = I(i - 1), b = I(i + 1), [ax, az] = this.off(a, this.line[a]), [bx, bz] = this.off(b, this.line[b]), [nx, nz] = this.nor(i), o = ((ax + bx) / 2 - this.x[i]) * nx + ((az + bz) / 2 - this.z[i]) * nz, w = Math.max(.3, this.hw[i] - .9); this.line[i] += (Math.min(w, Math.max(-w, o)) - this.line[i]) * .9; }
    for (let i = 0; i < n; i++) this.vc[i] = Math.min(24, Math.sqrt(G * .56 / Math.max(1e-4, Math.abs(this.curv(i, j => this.line[j]))))); for (let q = 0; q < 2; q++) for (let i = n - 1; i >= 0; i--) this.vc[i] = Math.min(this.vc[i], Math.sqrt(this.vc[I(i + 1)] ** 2 + 2 * 2.9 * this.seg(i)));
    const w = 5; for (let i = 0; i < n; i++) { let d = 0; for (let j = -w; j < w; j++) d += this.seg(I(i + j)); this.gr[i] = (this.y[I(i + w)] - this.y[I(i - w)]) / d; if (this.gr[i] > 0) this.climb += this.gr[i] * this.seg(i); }
  }
  private seg(i: number) { const j = (i + 1) % this.n; return Math.hypot(this.x[j] - this.x[i], this.z[j] - this.z[i]); }
  /** Unit vector to the rider's right. */
  private nor(i: number): [number, number] { const a = (i - 1 + this.n) % this.n, b = (i + 1) % this.n, dx = this.x[b] - this.x[a], dz = this.z[b] - this.z[a], l = Math.hypot(dx, dz) || 1; return [-dz / l, dx / l]; }
  private off(i: number, o: number): [number, number] { const [nx, nz] = this.nor(i); return [this.x[i] + nx * o, this.z[i] + nz * o]; }
  /** Bend, positive to the right, 1/m. */
  private curv(i: number, o: (j: number) => number) { const n = this.n, a = (i - 1 + n) % n, b = (i + 1) % n, [ax, az] = this.off(a, o(a)), [x, z] = this.off(i, o(i)), [bx, bz] = this.off(b, o(b)), ux = x - ax, uz = z - az, vx = bx - x, vz = bz - z, lu = Math.hypot(ux, uz) || 1, lv = Math.hypot(vx, vz) || 1; return Math.atan2(ux * vz - uz * vx, ux * vx + uz * vz) / ((lu + lv) / 2); }
  private find(s: number) { s = ((s % this.len) + this.len) % this.len; let i = Math.min(this.n - 1, Math.floor(s / this.len * this.n)); while (this.at_[i] > s) i--; while (this.at_[i + 1] <= s && i < this.n - 1) i++; return [i, (s - this.at_[i]) / (this.at_[i + 1] - this.at_[i])] as const; }
  private mix(a: Float32Array, s: number) { const [i, f] = this.find(s); return a[i] * (1 - f) + a[(i + 1) % this.n] * f; }
  bend(s: number) { return this.mix(this.k, s); } best(s: number) { return this.mix(this.line, s); } vmax(s: number) { return this.mix(this.vc, s); } grade(s: number) { return this.mix(this.gr, s); } height(s: number) { return this.mix(this.y, s); } half(s: number) { return this.mix(this.hw, s); }
  street(s: number) { const [i] = this.find(s); return { name: this.names[this.nm[i]], doc: !!this.doc[i] }; }
  /** Place and direction at a distance along the lap, lat metres to the right of the middle. */
  at(s: number, lat = 0): At { const [i, f] = this.find(s), j = (i + 1) % this.n, [ax, az] = this.nor(i), [bx, bz] = this.nor(j); let nx = ax * (1 - f) + bx * f, nz = az * (1 - f) + bz * f; const l = Math.hypot(nx, nz) || 1; nx /= l; nz /= l; return { x: this.x[i] * (1 - f) + this.x[j] * f + nx * lat, z: this.z[i] * (1 - f) + this.z[j] * f + nz * lat, dx: nz, dz: -nx, hw: this.hw[i] * (1 - f) + this.hw[j] * f, k: this.k[i] * (1 - f) + this.k[j] * f, name: this.nm[i], doc: !!this.doc[i], i, f }; }
  /** Nearest place on the lap: distance along it and how far to the side. */
  project(x: number, z: number) { let b = 1e12, bi = 0; for (let i = 0; i < this.n; i++) { const d = (this.x[i] - x) ** 2 + (this.z[i] - z) ** 2; if (d < b) { b = d; bi = i; } } const [nx, nz] = this.nor(bi), dx = x - this.x[bi], dz = z - this.z[bi]; return { s: this.at_[bi] + dx * nz - dz * nx, lat: dx * nx + dz * nz, d: Math.sqrt(b) }; }
  points(step = 1): [number, number][] { const o: [number, number][] = []; for (let i = 0; i < this.n; i += step) o.push([this.x[i], this.z[i]]); o.push(o[0]); return o; }
  /** The next real bend ahead, for turn guidance. */
  turn(s: number, far = 140): { d: number; dir: number; r: number; name: string } | null { let a = 0; for (let d = 6; d < far; d += 4) { const k = this.bend(s + d); if (Math.abs(k) > .028) { a = k; let m = k, e = d; for (; e < d + 60; e += 4) { const q = this.bend(s + e); if (Math.abs(q) > Math.abs(m)) m = q; if (Math.abs(q) < .012) break; } return { d, dir: Math.sign(a), r: 1 / Math.abs(m), name: this.street(s + e + 12).name }; } } return null; }
}
