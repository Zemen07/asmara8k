/** Pure geometry generation (runs in a worker). Footprints, heights and street sides are real data; the facade
 *  subdivision (bays, colours, shutters, balconies) is an estimate in Asmara's Italian-era vocabulary. */
import earcut from 'earcut';
export const K = { plaster: 0, stone: 1, paint: 2, corrugated: 3, concrete: 4, brick: 5, louvre: 6, roll: 7, tile: 8, asphalt: 9, paving: 10, dirt: 11, grass: 12, flat: 13 } as const;
export interface Bld { i: number; p: number[]; h: number; f: number; s: number; q: number; e: string; g: [number, number]; r: number; c?: string; n?: Record<string, string>; o?: string }
export interface TileJson { b: Bld[]; t: number[][]; l: number[][]; c: number[][] }
export interface Mesh { pos: Float32Array; nrm: Int8Array; col: Uint8Array; uv: Float32Array; win?: Float32Array; idx: Uint32Array }
type V = [number, number, number];
export class Buf {
  pos = new Float32Array(3072); nrm = new Int8Array(4096); col = new Uint8Array(4096); uv = new Float32Array(2048); win: Float32Array | null; idx = new Uint32Array(4096); n = 0; ni = 0;
  constructor(win = false) { this.win = win ? new Float32Array(2048) : null; }
  grow(v: number, i: number) {
    if ((this.n + v) * 3 > this.pos.length) { const g = (a: any, k: number) => { const b = new a.constructor(Math.max(a.length * 2, (this.n + v) * k)); b.set(a); return b; }; this.pos = g(this.pos, 3); this.nrm = g(this.nrm, 4); this.col = g(this.col, 4); this.uv = g(this.uv, 2); if (this.win) this.win = g(this.win, 2); }
    if (this.ni + i > this.idx.length) { const b = new Uint32Array(Math.max(this.idx.length * 2, this.ni + i)); b.set(this.idx); this.idx = b; }
  }
  vert(x: number, y: number, z: number, nx: number, ny: number, nz: number, u: number, v: number, c: number[], k: number, wx = -9, wy = 0) {
    const n = this.n++; this.pos.set([x, y, z], n * 3); this.nrm.set([nx * 127, ny * 127, nz * 127, 0], n * 4); this.col.set([c[0] * 255, c[1] * 255, c[2] * 255, k * 8], n * 4); this.uv[n * 2] = u; this.uv[n * 2 + 1] = v; if (this.win) { this.win[n * 2] = wx; this.win[n * 2 + 1] = wy; } return n;
  }
  /** Quad with automatic winding toward normal n. */
  quad(a: V, b: V, c: V, d: V, n: V, uv: number[], col: number[], k: number, win?: number[]) {
    this.grow(4, 6); const s = this.n, P = [a, b, c, d];
    for (let q = 0; q < 4; q++) this.vert(P[q][0], P[q][1], P[q][2], n[0], n[1], n[2], uv[q * 2], uv[q * 2 + 1], col, k, win ? win[q * 2] : -9, win ? win[q * 2 + 1] : 0);
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const f = (uy * vz - uz * vy) * n[0] + (uz * vx - ux * vz) * n[1] + (ux * vy - uy * vx) * n[2] >= 0;
    this.idx.set(f ? [s, s + 1, s + 2, s, s + 2, s + 3] : [s, s + 2, s + 1, s, s + 3, s + 2], this.ni); this.ni += 6;
  }
  out(): Mesh { return { pos: this.pos.slice(0, this.n * 3), nrm: this.nrm.slice(0, this.n * 4), col: this.col.slice(0, this.n * 4), uv: this.uv.slice(0, this.n * 2), win: this.win?.slice(0, this.n * 2), idx: this.idx.slice(0, this.ni) }; }
}
export const rnd = (s: number) => { let a = (s * 2654435761) >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
// Limewash colours seen across the centre: ochres, creams, faded rose, terracotta, pale blue/green, grey-white (linear-ish sRGB 0..1)
const WALLS = [[.88, .79, .60], [.90, .84, .70], [.93, .89, .80], [.84, .70, .52], [.86, .71, .60], [.74, .52, .43], [.91, .82, .74], [.80, .81, .77], [.92, .91, .86], [.74, .79, .80], [.85, .75, .62], [.89, .86, .76], [.79, .71, .59], [.91, .85, .72], [.87, .80, .66]];
const SHUT = [[.20, .30, .22], [.27, .20, .14], [.16, .25, .30], [.36, .24, .16], [.42, .40, .34], [.24, .34, .33]];
const FRAME = [[.30, .22, .15], [.72, .70, .64], [.20, .25, .22], [.35, .36, .36]];
const AWN = [[.55, .16, .12], [.16, .32, .24], [.75, .66, .48], [.17, .25, .42], [.62, .42, .14]];
export class Frame { // facade-local coordinates: u along wall, v up, o outward
  constructor(public x: number, public y: number, public z: number, public dx: number, public dz: number, public nx: number, public nz: number) {}
  p(u: number, v: number, o: number): V { return [this.x + this.dx * u + this.nx * o, this.y + v, this.z + this.dz * u + this.nz * o]; }
  face(B: Buf, u0: number, u1: number, v0: number, v1: number, o: number, c: number[], k: number, uo = 0, win?: number[]) { if (u1 - u0 < .004 || v1 - v0 < .004) return; B.quad(this.p(u0, v0, o), this.p(u1, v0, o), this.p(u1, v1, o), this.p(u0, v1, o), [this.nx, 0, this.nz], [u0 + uo, v0, u1 + uo, v0, u1 + uo, v1, u0 + uo, v1], c, k, win); }
  box(B: Buf, u0: number, u1: number, v0: number, v1: number, o0: number, o1: number, c: number[], k: number, faces = 31) {
    const { dx, dz, nx, nz } = this; if (faces & 1) this.face(B, u0, u1, v0, v1, o1, c, k);
    if (faces & 2) B.quad(this.p(u0, v1, o0), this.p(u1, v1, o0), this.p(u1, v1, o1), this.p(u0, v1, o1), [0, 1, 0], [u0, o0, u1, o0, u1, o1, u0, o1], c, k);
    if (faces & 4) B.quad(this.p(u0, v0, o0), this.p(u1, v0, o0), this.p(u1, v0, o1), this.p(u0, v0, o1), [0, -1, 0], [u0, o0, u1, o0, u1, o1, u0, o1], c, k);
    if (faces & 8) B.quad(this.p(u0, v0, o0), this.p(u0, v0, o1), this.p(u0, v1, o1), this.p(u0, v1, o0), [-dx, 0, -dz], [o0, v0, o1, v0, o1, v1, o0, v1], c, k);
    if (faces & 16) B.quad(this.p(u1, v0, o0), this.p(u1, v0, o1), this.p(u1, v1, o1), this.p(u1, v1, o0), [dx, 0, dz], [o0, v0, o1, v0, o1, v1, o0, v1], c, k);
  }
}
/** Buildings whose look was checked against photographs (keys are OpenStreetMap ids). */
export const STYLE: Record<string, { W: number[]; F?: number; trim?: number[]; awn?: number[]; balc?: number; shop?: number }> = {
  w532309437: { W: [.90, .755, .56], F: 4, trim: [.80, .68, .47], awn: [.30, .07, .06], balc: 0, shop: 1 }, w529727764: { W: [.90, .80, .62], F: 4, trim: [.80, .70, .50], awn: [.45, .16, .16], balc: 0, shop: 1 }, w532598803: { W: [.80, .76, .66], F: 4, balc: 1 },
};
const BLIND = [[.52, .40, .24], [.40, .25, .15], [.66, .60, .48], [.46, .33, .20]];
export interface GenOut { city: Buf; glass: Buf; sign: Buf; props?: number[] }
export interface Ctx { ox: number; oz: number; named: Record<number, [number, number, number, number][]>; generic: number; cafe: Set<number> }
const mul = (c: number[], k: number) => c.map(v => Math.min(1, v * k));
export function building(b: Bld, det: boolean, O: GenOut, C: Ctx) {
  const R = rnd(b.i + 11), n = b.p.length / 2, X: number[] = [], Z: number[] = []; for (let i = 0; i < n; i++) { X.push(b.p[i * 2] / 100); Z.push(b.p[i * 2 + 1] / 100); }
  const yb = b.g[0] * .35 + b.g[1] * .65 + .15, sink = b.g[0] - yb - .5, h = b.h, stl = b.o ? STYLE[b.o.split('@')[0]] : undefined, F = stl?.F ?? b.f, central = b.r < 950;
  let per = 0; for (let i = 0; i < n; i++) per += Math.hypot(X[(i + 1) % n] - X[i], Z[(i + 1) % n] - Z[i]);
  let area = 0; for (let i = 0; i < n; i++) { const j = (i + 1) % n; area += X[i] * Z[j] - X[j] * Z[i]; } area = Math.abs(area) / 2;
  const small = area < 40, shed = area < 22, wall = stl ? stl.W : shed ? [[.62, .58, .50], [.55, .54, .50], [.70, .62, .5]][R() * 3 | 0] : WALLS[R() * WALLS.length | 0], bright = stl ? 1 : .86 + R() * .16, W = mul(wall, bright), trim = stl?.trim ?? (R() < .5 ? mul([.92, .89, .81], .95) : mul(W, 1.1)), sh = SHUT[R() * SHUT.length | 0], fr = FRAME[R() * FRAME.length | 0];
  const blind = !!stl || (central && R() < .5), bl = BLIND[R() * 4 | 0], modern = blind || R() < .5, hasShut = !blind && (!modern || R() < .4), plinth = R() < .55 ? K.stone : K.plaster, pc = plinth === K.stone ? [.92, .9, .86] : mul(W, .62), balc = stl?.balc ?? (F > 1 && R() < .5 ? (R() < .5 ? 1 : 2) : 0), band = R() < .6, wkind = b.c === 'religious' && b.r > 300 && R() < .3 ? K.brick : K.plaster;
  const pitched = !small && n === 4 && F <= 2 && R() < (central ? .35 : .7), tin = small || (!pitched && F === 1 && R() < .6);
  const wtop = pitched || tin ? h : h, par = pitched || tin ? 0 : (F > 1 ? .75 : .35), gh = F > 1 ? Math.min(4.6, h / (F - .12) * 1.12) : h - par * .5, fh = F > 1 ? (h - par - gh) / (F - 1) : 0;
  const pois = (C.named[b.i] || []).map(q => { let bd = 1e9, bi = -1, bu = 0; for (let i = 0; i < n; i++) { if (b.e[i] !== '2') continue; const j = (i + 1) % n, dx = X[j] - X[i], dz = Z[j] - Z[i], l = Math.hypot(dx, dz); if (l < 3) continue; const t = Math.min(1, Math.max(0, ((q[1] - C.ox - X[i]) * dx + (q[2] - C.oz - Z[i]) * dz) / l / l)), d = Math.hypot(X[i] + dx * t - q[1] + C.ox, Z[i] + dz * t - q[2] + C.oz); if (d < bd) { bd = d; bi = i; bu = t * l; } } return { id: q[0], i: bi, u: bu, cafe: q[3], used: false }; });
  const G = rnd(b.i * 131 + 7), g0 = G(), order = stl || small || pitched && F < 2 || (b.o && NOPROP.has(b.o.split('@')[0])) ? 0 : central ? (g0 < .34 ? 1 : g0 < .6 ? 2 : g0 < .8 ? 3 : 0) : (g0 < .2 ? 1 : g0 < .34 ? 2 : g0 < .42 ? 3 : 0), backStair = !order && !stl && F === 2 && G() < .5; let stairDone = false; // see ornament()
  let uo = R() * 7, longest = -1, li = -1; const L: number[] = [];
  for (let i = 0; i < n; i++) { const l = Math.hypot(X[(i + 1) % n] - X[i], Z[(i + 1) % n] - Z[i]); L.push(l); if (b.e[i] === '2' && l > longest) { longest = l; li = i; } }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n, l = L[i]; if (l < .05) continue; const dx = (X[j] - X[i]) / l, dz = (Z[j] - Z[i]) / l, fl = b.e[i], A = new Frame(X[i], yb, Z[i], dx, dz, dz, -dx), street = fl === '2', ext0 = b.e[(i + n - 1) % n] !== '0', ext1 = b.e[j] !== '0';
    const mU = street ? .45 : .7, bays = fl === '0' || shed ? 0 : Math.floor((l - mU * 1.3) / (street ? (modern ? 3.0 : 2.75) : 3.6));
    if (order === 3 && i === li && par && l > 6) for (const [k, t] of [[.17, .95], [.27, .62], [.37, .3]]) A.box(O.city, l / 2 - l * k, l / 2 + l * k, h - .02, h + t, -.24, .05 + (.37 - k) * .25, W, K.plaster); // stepped parapet, also seen from afar
    if (!det || bays < 1) {
      const wb = Math.max(bays, 0), wn = wb > 0 ? [-.12, 0, wb + .12, 0, wb + .12, F, -.12, F] : undefined;
      if (wn) { // painted windows (shader) for the far LOD: one strip per facade, split ground / upper so floors line up
        A.face(O.city, 0, l, sink, 0, 0, mul(W, .8), wkind, uo); const v = (y: number) => y <= gh ? y / gh : 1 + (y - gh) / Math.max(fh, .1), t = street ? 0 : 100;
        A.face(O.city, 0, l, 0, gh, 0, W, wkind, uo, [t - .12, 0, t + wb + .12, 0, t + wb + .12, 1, t - .12, 1]);
        if (F > 1) A.face(O.city, 0, l, gh, h - par, 0, W, wkind, uo, [t - .12, v(gh), t + wb + .12, v(gh), t + wb + .12, F, t - .12, F]);
        if (par) A.face(O.city, 0, l, F > 1 ? h - par : gh, h, 0, W, wkind, uo);
      } else A.face(O.city, 0, l, sink, h, 0, fl === '0' ? mul(W, .9) : W, wkind, uo);
      if (street && l > 3) A.box(O.city, 0, l, h - .22, h, 0, .22, trim, K.plaster);
      uo += l; continue;
    }
    // ---- detailed facade
    const bw = (l - mU * 2) / bays, shopStreet = street && central && F >= 1 && !small, e0 = ext0 ? 0 : 0; void e0;
    A.face(O.city, 0, l, sink, 0, 0, mul(W, .8), wkind, uo);
    const opening = (u0: number, u1: number, v0: number, v1: number, w0: number, w1: number, s0: number, s1: number, depth: number, col: number[]) => {
      A.face(O.city, u0, w0, v0, v1, 0, col, wkind, uo); A.face(O.city, w1, u1, v0, v1, 0, col, wkind, uo); A.face(O.city, w0, w1, v0, s0, 0, col, wkind, uo); A.face(O.city, w0, w1, s1, v1, 0, col, wkind, uo);
      const rc = mul(col, .92), q = (a: V, bb: V, c: V, d: V, nn: V, ww: number) => O.city.quad(a, bb, c, d, nn, [0, 0, ww, 0, ww, depth, 0, depth], rc, K.plaster);
      q(A.p(w0, s0, 0), A.p(w0, s1, 0), A.p(w0, s1, -depth), A.p(w0, s0, -depth), [dx, 0, dz], s1 - s0); q(A.p(w1, s0, 0), A.p(w1, s1, 0), A.p(w1, s1, -depth), A.p(w1, s0, -depth), [-dx, 0, -dz], s1 - s0);
      q(A.p(w0, s1, 0), A.p(w1, s1, 0), A.p(w1, s1, -depth), A.p(w0, s1, -depth), [0, -1, 0], w1 - w0); q(A.p(w0, s0, 0), A.p(w1, s0, 0), A.p(w1, s0, -depth), A.p(w0, s0, -depth), [0, 1, 0], w1 - w0);
    };
    const glaze = (w0: number, w1: number, s0: number, s1: number, d: number, nv: number, nh: number, fc: number[], t = .055) => {
      A.face(O.glass, w0, w1, s0, s1, -d + .012, [R(), R(), 0], 0); const f = (a: number, bb: number, c: number, e: number) => A.box(O.city, a, bb, c, e, -d, -d + .05, fc, K.paint, 27);
      f(w0, w0 + t, s0, s1); f(w1 - t, w1, s0, s1); f(w0, w1, s0, s0 + t); f(w0, w1, s1 - t, s1);
      for (let q = 1; q < nv; q++) { const m = w0 + (w1 - w0) * q / nv; f(m - t * .45, m + t * .45, s0, s1); } for (let q = 1; q < nh; q++) { const m = s0 + (s1 - s0) * (q / nh + (nh === 2 ? .2 : 0)); f(w0, w1, m - t * .35, m + t * .35); }
    };
    A.face(O.city, 0, mU, 0, h, 0, W, wkind, uo); A.face(O.city, l - mU, l, 0, h, 0, W, wkind, uo); if (par) A.face(O.city, mU, l - mU, h - par, h, 0, W, wkind, uo); else if (F === 1 && gh < h) A.face(O.city, mU, l - mU, gh, h, 0, W, wkind, uo);
    const top1 = F === 1 && par ? h - par : gh, doorBay = i === li ? (bays / 2) | 0 : -1; const bayOf = (u: number) => Math.min(bays - 1, Math.max(0, Math.floor((u - mU) / bw))), mine = pois.filter(q => q.i === i);
    for (let f = 0; f < F; f++) for (let c = 0; c < bays; c++) {
      const poi = f === 0 ? mine.find(q => !q.used && bayOf(q.u) <= c) : undefined;
      const u0 = mU + c * bw, u1 = u0 + bw, um = (u0 + u1) / 2, v0 = f ? gh + (f - 1) * fh : 0, v1 = f ? v0 + fh : top1, H = v1 - v0; if (H < 1.5) { A.face(O.city, u0, u1, v0, v1, 0, W, wkind, uo); continue; }
      if (f === 0 && shopStreet && (c !== doorBay || F === 1) && (R() < (stl?.shop ?? (b.r < 500 ? .86 : .55)) || poi)) { // shop opening
        const w = Math.min(bw - .55, 2.7), s1 = Math.min(H - .45, 3.05), t = poi ? .5 + R() * .5 : R(), dp = .24; opening(u0, u1, v0, v1, um - w / 2, um + w / 2, .0, s1, dp, W);
        if (t < .3) { A.face(O.city, um - w / 2, um + w / 2, 0, s1, -dp, [.52 + R() * .2, .55 + R() * .15, .52 + R() * .15], K.roll); A.box(O.city, um - w / 2, um + w / 2, s1 - .28, s1, -dp, -dp + .12, [.5, .5, .48], K.paint, 5); }
        else { glaze(um - w / 2, um + w / 2, .32, s1, dp, w > 2 ? 3 : 2, 2, fr, .07); A.box(O.city, um - w / 2, um + w / 2, 0, .32, -dp, -dp + .07, mul(fr, .9), K.paint, 3); }
        if (t > (stl ? .3 : .62) && l > 5) { const a = stl?.awn ?? AWN[b.i % 5], ay = s1 + .12, dn = .55, o = 1.35; O.city.quad(A.p(um - w / 2 - .1, ay, .02), A.p(um + w / 2 + .1, ay, .02), A.p(um + w / 2 + .1, ay - dn, o), A.p(um - w / 2 - .1, ay - dn, o), [dz * .4, .9, -dx * .4], [0, 0, w, 0, w, 1.4, 0, 1.4], a, K.flat); O.city.quad(A.p(um - w / 2 - .1, ay - .02, .02), A.p(um + w / 2 + .1, ay - .02, .02), A.p(um + w / 2 + .1, ay - dn - .02, o), A.p(um - w / 2 - .1, ay - dn - .02, o), [-dz * .4, -.9, dx * .4], [0, 0, w, 0, w, 1.4, 0, 1.4], mul(a, .6), K.flat); A.box(O.city, um - w / 2 - .1, um + w / 2 + .1, ay - dn - .2, ay - dn, o - .01, o, a, K.flat, 1); }
        const ok = poi ? true : !stl && R() < .4; if (poi) poi.used = true; if (poi?.cafe && street) for (const s of bw > 3.2 ? [-1, 1] : [0]) cafe(O.city, A, um + s * 1.1, 2.1); if (ok && H - s1 > .42) { const sw = Math.min(bw - .15, 2.9), sH = Math.min(.46, H - s1 - .1), sy = s1 + .06, id = poi ? poi.id : (R() * C.generic) | 0;
          A.box(O.city, um - sw / 2 - .03, um + sw / 2 + .03, sy - .03, sy + sH + .03, 0, .09, [.25, .25, .24], K.paint); A.face(O.sign, um - sw / 2, um + sw / 2, sy, sy + sH, .1, [1, 1, 1], 0); atlas(O.sign, id); }
      } else if (f === 0 && c === doorBay) { // main entrance
        const w = Math.min(1.35, bw - .5), s1 = Math.min(2.75, H - .35); opening(u0, u1, v0, v1, um - w / 2, um + w / 2, 0, s1, .28, W); const dc = SHUT[(R() * 6) | 0];
        for (const s of [0, 1]) { const a = um - w / 2 + s * w / 2; A.box(O.city, a + .01, a + w / 2 - .01, .02, 2.12, -.28, -.22, dc, K.paint); A.box(O.city, a + .1, a + w / 2 - .1, .2, .95, -.22, -.2, mul(dc, 1.2), K.paint); A.box(O.city, a + .1, a + w / 2 - .1, 1.1, 1.95, -.22, -.2, mul(dc, 1.2), K.paint); }
        glaze(um - w / 2, um + w / 2, 2.14, s1, .26, 2, 1, dc); A.box(O.city, um - w / 2 - .16, um - w / 2, 0, s1 + .16, 0, .07, trim, K.plaster); A.box(O.city, um + w / 2, um + w / 2 + .16, 0, s1 + .16, 0, .07, trim, K.plaster); A.box(O.city, um - w / 2, um + w / 2, s1, s1 + .16, 0, .07, trim, K.plaster); A.box(O.city, um - w / 2 - .2, um + w / 2 + .2, -.2, .02, 0, .34, [.8, .78, .72], K.stone);
      } else {
        if (!street && R() < .22) { A.face(O.city, u0, u1, v0, v1, 0, W, wkind, uo); continue; }
        const isB = f > 0 && balc && street && (balc === 2 ? c % 2 === 0 : (c === (bays >> 1))) && bw > 2, w = Math.min(modern && street ? 1.55 : 1.12, bw - .7), s0 = isB ? .08 : Math.min(.95, H * .3), s1 = Math.min(H - .32, isB ? 2.55 : s0 + (modern ? 1.45 : 1.7)); opening(u0, u1, v0, v1, um - w / 2, um + w / 2, v0 + s0, v0 + s1, .17, W);
        const st = R(); if (hasShut && st < .28) A.face(O.city, um - w / 2, um + w / 2, v0 + s0, v0 + s1, -.09, sh, K.louvre); else if (blind) { const q = st < .25 ? 1 : st < .7 ? .22 + R() * .4 : .1, y0 = v0 + s1 - (s1 - s0) * q; if (q < 1) glaze(um - w / 2, um + w / 2, v0 + s0, v0 + s1, .17, 3, 1, fr); A.face(O.city, um - w / 2, um + w / 2, y0, v0 + s1, -.07, bl, K.roll); A.box(O.city, um - w / 2, um + w / 2, y0 - .03, y0, -.09, -.05, mul(bl, .7), K.paint, 5); } else glaze(um - w / 2, um + w / 2, v0 + s0, v0 + s1, .17, 2, 2, fr);
        if (f === 0 && !(hasShut && st < .28) && (b.i * 7 + c * 3 + i) % 5 < 2) { const gr = [.16, .16, .15], x0 = um - w / 2, x1 = um + w / 2; for (let k = 1; k < 8; k++) { const x = x0 + w * k / 8; A.face(O.city, x - .008, x + .008, v0 + s0, v0 + s1, -.045, gr, K.paint); } for (const y of [.08, .5, .92]) { const q = v0 + s0 + (s1 - s0) * y; A.face(O.city, x0, x1, q - .012, q + .012, -.043, gr, K.paint); } }
        if (hasShut && st >= .28 && bw > w * 2 + .2) for (const s of [-1, 1]) { const a = s < 0 ? um - w - .03 : um + w / 2 + .03; A.box(O.city, a, a + w / 2, v0 + s0, v0 + s1, .015, .055, sh, K.louvre, 25 | 2); }
        if (!isB) A.box(O.city, um - w / 2 - .1, um + w / 2 + .1, v0 + s0 - .08, v0 + s0, 0, .12, trim, K.plaster); if (!modern && street) { A.box(O.city, um - w / 2 - .12, um + w / 2 + .12, v0 + s1 + .02, v0 + s1 + .13, 0, .1, trim, K.plaster); A.box(O.city, um - w / 2 - .18, um + w / 2 + .18, v0 + s1 + .13, v0 + s1 + .19, 0, .16, trim, K.plaster); }
        if (isB) { const q = w / 2 + .5, D = 1.05; A.box(O.city, um - q, um + q, v0 - .14, v0 + .02, 0, D, trim, K.concrete); if (modern) { for (const [a, bb, c0, c1] of [[um - q, um + q, D - .1, D], [um - q, um - q + .1, 0, D], [um + q - .1, um + q, 0, D]] as number[][]) A.box(O.city, a, bb, v0 + .02, v0 + .62, c0, c1, W, K.plaster); A.box(O.city, um - q, um + q, v0 + .92, v0 + .97, D - .07, D - .02, [.3, .3, .3], K.paint); } else { A.box(O.city, um - q, um + q, v0 + .95, v0 + 1.0, D - .06, D, [.12, .12, .12], K.paint); for (const s of [um - q, um + q - .05]) A.box(O.city, s, s + .05, v0 + .95, v0 + 1, 0, D, [.12, .12, .12], K.paint); for (let a = um - q + .02; a < um + q; a += .125) A.box(O.city, a, a + .018, v0 + .02, v0 + .96, D - .04, D - .022, [.12, .12, .12], K.paint, 25); for (const s of [um - q + .01, um + q - .03]) for (let a = .1; a < D; a += .125) A.box(O.city, s, s + .018, v0 + .02, v0 + .96, a, a + .018, [.12, .12, .12], K.paint, 25); } }
        else if (F > 1 && st > .93) A.box(O.city, um + w / 2 + .15, um + w / 2 + .9, v0 + .3, v0 + .8, .02, .32, [.78, .78, .75], K.paint);
      }
    }
    if (order && street && l > 4) ornament(O.city, A, { order, l, mU, bw, bays, gh, fh, h, par, F, W, trim, door: doorBay, s0: Math.min(.95, fh * .3), s1: Math.min(fh - .32, Math.min(.95, fh * .3) + (modern ? 1.45 : 1.7)), balc: !!balc, ext0, ext1, seed: b.i, shop: shopStreet });
    if (backStair && !stairDone && fl === '1' && l > gh / .17 * .27 + 2.2) { stairDone = true; const m = Math.ceil(gh / .175), rs = gh / m, x0 = .6; for (let k = 0; k < m; k++) A.box(O.city, x0 + k * .27, x0 + (k + 1) * .27 + .02, Math.max(-.4, k * rs - .5), (k + 1) * rs, .02, 1, [.82, .79, .72], K.concrete, 27); const e = x0 + m * .27; A.box(O.city, e, e + 1.5, gh - .16, gh, .02, 1.05, [.82, .79, .72], K.concrete); A.box(O.city, e + .25, e + 1.15, gh, gh + 2.05, 0, .045, sh, K.paint); for (let k = 0; k <= m; k += 3) A.box(O.city, x0 + k * .27, x0 + k * .27 + .03, k * rs, k * rs + .95, .95, .98, [.2, .2, .19], K.paint, 25); for (const u of [e, e + 1.47]) A.box(O.city, u, u + .03, gh, gh + .95, .98, 1.01, [.2, .2, .19], K.paint, 25); const P = (k: number, v: number) => A.p(x0 + k * .27, k * rs + v, .965); O.city.quad(P(0, .93), P(m, .93), P(m, .97), P(0, .97), [dz, 0, -dx], [0, 0, 4, 0, 4, .1, 0, .1], [.2, .2, .19], K.paint); }
    if (street) { const x0 = ext0 ? -.06 : 0, x1 = l + (ext1 ? .06 : 0); if (!shopStreet) A.box(O.city, x0, x1, -.3, .55, 0, .05, pc, plinth, 27); if (band) for (let f = 1; f < F; f++) A.box(O.city, x0, x1, gh + (f - 1) * fh - .12, gh + (f - 1) * fh + .03, 0, .07, trim, K.plaster); const cz = modern ? .26 : .34; A.box(O.city, ext0 ? -cz : 0, l + (ext1 ? cz : 0), h - par - .02, h - par + .14, 0, cz, trim, K.plaster); if (!modern) A.box(O.city, ext0 ? -.18 : 0, l + (ext1 ? .18 : 0), h - par - .2, h - par - .02, 0, .18, trim, K.plaster); if (par) A.box(O.city, 0, l, h - .1, h, -.05, .07, trim, K.plaster); if (l > 5) A.box(O.city, l - .3, l - .2, 0, h - par, .02, .12, mul(W, .75), K.paint, 25); }
    uo += l;
  }
  // ---- roof
  const y = yb + h, flat: number[] = []; for (let i = 0; i < n; i++) flat.push(X[i], Z[i]);
  if (pitched) {
    const [a, c] = L[0] + L[2] >= L[1] + L[3] ? [1, 3] : [0, 2], m = (i: number) => [(X[i] + X[(i + 1) % 4]) / 2, (Z[i] + Z[(i + 1) % 4]) / 2], P = m(a), Q = m(c), rl = Math.hypot(P[0] - Q[0], P[1] - Q[1]), half = Math.min(L[a], L[c]) / 2, ins = Math.min(half * .9, rl * .45), ry = y + half * .42, dx = (Q[0] - P[0]) / rl, dz = (Q[1] - P[1]) / rl, r0: V = [P[0] + dx * ins, ry, P[1] + dz * ins], r1: V = [Q[0] - dx * ins, ry, Q[1] - dz * ins];
    const cx = (X[0] + X[1] + X[2] + X[3]) / 4, cz = (Z[0] + Z[1] + Z[2] + Z[3]) / 4, ov = (i: number): V => { const d = Math.hypot(X[i] - cx, Z[i] - cz) || 1; return [X[i] + (X[i] - cx) / d * .45, y - .1, Z[i] + (Z[i] - cz) / d * .45]; }, kd = R() < .35 ? K.tile : K.corrugated, rc = kd === K.tile ? [1, 1, 1] : [[.85, .85, .85], [.8, .62, .52], [.95, .95, .95]][(R() * 3) | 0];
    const slope = (e0: V, e1: V, t1: V, t0: V) => { const ex = e1[0] - e0[0], ez = e1[2] - e0[2], el = Math.hypot(ex, ez) || 1, ux = ex / el, uz = ez / el, pr = (p: V) => [(p[0] - e0[0]) * ux + (p[2] - e0[2]) * uz, Math.hypot(Math.abs((p[0] - e0[0]) * uz - (p[2] - e0[2]) * ux), p[1] - e0[1])]; let nx = uz, nz = -ux; const mx = (e0[0] + e1[0]) / 2 - cx, mz = (e0[2] + e1[2]) / 2 - cz; if (nx * mx + nz * mz < 0) { nx = -nx; nz = -nz; } O.city.quad(e0, e1, t1, t0, [nx * .39, .92, nz * .39], [...pr(e0), ...pr(e1), ...pr(t1), ...pr(t0)], rc, kd); };
    ridge(O.city, r0, r1, kd === K.tile ? [.78, .46, .34] : mul(rc, .8), .11); if (det) { const v4 = [0, 1, 2, 3].map(ov); for (const [e, t] of [[a, r0], [(a + 1) % 4, r0], [c, r1], [(c + 1) % 4, r1]] as [number, V][]) ridge(O.city, v4[e], t, kd === K.tile ? [.74, .43, .32] : mul(rc, .8), .085); for (let i = 0; i < 4; i++) gutter(O.city, v4[i], v4[(i + 1) % 4]); }
    const v = [0, 1, 2, 3].map(ov); slope(v[a], v[(a + 1) % 4], r0, r0); slope(v[(a + 1) % 4], v[c], r1, r0); slope(v[c], v[(c + 1) % 4], r1, r1); slope(v[(c + 1) % 4], v[a], r0, r1);
  } else {
    const ry = y - (par ? par * .6 : -.02), tri = earcut(flat), kd = tin ? K.corrugated : K.concrete, rc = tin ? [[.9, .9, .9], [.85, .66, .55]][(R() * 2) | 0] : mul([.95, .92, .86], .75 + R() * .3); O.city.grow(n, tri.length); const s = O.city.n; for (let i = 0; i < n; i++) O.city.vert(X[i], ry, Z[i], 0, 1, 0, X[i], Z[i], rc, kd);
    for (let i = 0; i < tri.length; i += 3) { const [p, q, r] = [tri[i], tri[i + 1], tri[i + 2]], up = (X[q] - X[p]) * (Z[r] - Z[p]) - (X[r] - X[p]) * (Z[q] - Z[p]) < 0; O.city.idx.set(up ? [s + p, s + q, s + r] : [s + p, s + r, s + q], O.city.ni); O.city.ni += 3; }
    if (par) for (let i = 0; i < n; i++) { const j = (i + 1) % n, l = L[i]; if (l < .3) continue; const dx = (X[j] - X[i]) / l, dz = (Z[j] - Z[i]) / l; O.city.quad([X[i] - dz * .02, ry, Z[i] + dx * .02], [X[j] - dz * .02, ry, Z[j] + dx * .02], [X[j] - dz * .02, y, Z[j] + dx * .02], [X[i] - dz * .02, y, Z[i] + dx * .02], [-dz, 0, dx], [0, 0, l, 0, l, 1, 0, 1], mul(W, .85), K.plaster); }
    if (!tin && !(b.o && NOPROP.has(b.o.split('@')[0]))) { // seeded separately, so the buildings themselves stay as they were
      const Q = rnd(b.i * 31 + 17), inP = (x: number, z: number, m: number) => { let c = false, d = 1e9; for (let i = 0, j = n - 1; i < n; j = i++) { if ((Z[i] > z) !== (Z[j] > z) && x < (X[j] - X[i]) * (z - Z[i]) / (Z[j] - Z[i]) + X[i]) c = !c; const ex = X[j] - X[i], ez = Z[j] - Z[i], t = Math.min(1, Math.max(0, ((x - X[i]) * ex + (z - Z[i]) * ez) / (ex * ex + ez * ez || 1))); d = Math.min(d, Math.hypot(x - X[i] - ex * t, z - Z[i] - ez * t)); } return c && d > m; }, x0 = Math.min(...X), x1 = Math.max(...X), z0 = Math.min(...Z), z1 = Math.max(...Z), spot = (m: number) => { for (let k = 0; k < 14; k++) { const x = x0 + Q() * (x1 - x0), z = z0 + Q() * (z1 - z0); if (inP(x, z, m)) return [x, z]; } return null; }, put = (k: number, m: number, r: number, sc: number) => { const q = spot(m); if (q) O.props?.push(k, q[0], ry, q[1], r, sc); };
      if (area > 45) { const face = Math.PI * (1 + (Q() - .5) * .25); if (Q() < .5) put(0, .7, face, .8 + Q() * .5); if (area > 160 && Q() < .55) put(0, .7, face, .9 + Q() * .6); if (Q() < .28) put(1, .5, Q() * 6.28, .85 + Q() * .4); for (let i = 0; i < Math.min(4, area / 70); i++) if (Q() < .6) put(2, .4, 0, .8 + Q() * .6); }
      if (F > 1 && area > 170 && Q() < .6) { const q = spot(2.6); if (q) { let e = 0, el = 0; for (let i = 0; i < n; i++) if (L[i] > el) { el = L[i]; e = i; } const ux = (X[(e + 1) % n] - X[e]) / el, uz = (Z[(e + 1) % n] - Z[e]) / el, A = new Frame(q[0] - ux * 1.5 + uz * -1.2, ry, q[1] - uz * 1.5 + ux * 1.2, ux, uz, uz, -ux); A.box(O.city, 0, 3, 0, 2.25, -2.4, 0, mul(W, .94), K.plaster); A.box(O.city, -.12, 3.12, 2.25, 2.37, -2.52, .12, [.8, .78, .72], K.concrete); if (det) A.box(O.city, 1.05, 1.95, 0, 1.95, 0, .04, sh, K.paint); } } // stair head
    }
    if (area > 90 && !tin) { const t = (R() * Math.max(1, tri.length / 3)) | 0, [p, q, r] = [tri[t * 3], tri[t * 3 + 1], tri[t * 3 + 2]], cx = (X[p] + X[q] + X[r]) / 3, cz = (Z[p] + Z[q] + Z[r]) / 3; if (R() < .6) cyl(O.city, cx, ry + .5, cz, .62, 1.35, R() < .5 ? [.07, .07, .07] : [.75, .77, .78]); if (det && R() < .8) { cyl(O.city, cx + 1.6, ry, cz, .04, 1, [.4, .4, .4]); O.city.quad([cx + 1.1, ry + .8, cz + .2], [cx + 2.1, ry + .8, cz + .2], [cx + 2.1, ry + 1.7, cz - .25], [cx + 1.1, ry + 1.7, cz - .25], [0, .45, .89], [0, 0, 1, 0, 1, 1, 0, 1], [.8, .8, .78], K.flat); } }
  }
}
interface Orn { order: number; l: number; mU: number; bw: number; bays: number; gh: number; fh: number; h: number; par: number; F: number; W: number[]; trim: number[]; door: number; s0: number; s1: number; balc: boolean; ext0: boolean; ext1: boolean; seed: number; shop: boolean }
/**
 * Procedural modelling: one of three design orders is chosen per building, and its parts are placed by rules from the bay grid.
 * 1 rationalist – windows tied together by ledges, fine 'speed lines' under the roof; 2 Novecento – pilasters on the bay lines and corner stones; 3 Art Deco – fins framing the entrance bay, with a stepped parapet.
 * These are typical of the city's 1930s streets. They say nothing certain about a particular building.
 */
function ornament(B: Buf, A: Frame, q: Orn) {
  const top = q.h - q.par, up = q.F > 1, T = q.trim, x0 = q.mU, x1 = q.l - q.mU, dm = q.door >= 0 ? q.mU + (q.door + .5) * q.bw : -1;
  if (q.order === 1) { if (up && !q.balc) for (let f = 1; f < q.F; f++) { const v = q.gh + (f - 1) * q.fh; A.box(B, x0, x1, v + q.s0 - .1, v + q.s0, .0, .2, T, K.plaster); A.box(B, x0, x1, v + q.s1 + .02, v + q.s1 + .12, 0, .26, T, K.plaster); } for (let k = 0; k < 3; k++) if (q.par > .5) A.box(B, q.ext0 ? -.05 : 0, q.l + (q.ext1 ? .05 : 0), top + .22 + k * .13, top + .27 + k * .13, 0, .05, T, K.plaster); }
  if (q.order === 2) { const lo = up ? q.gh + .05 : .55, hi = top - .22; if (hi - lo > 1.5) for (let c = 0; c <= q.bays; c++) { const u = q.mU + c * q.bw, a = Math.max(.02, u - .15), b = Math.min(q.l - .02, u + .15); A.box(B, a, b, lo + .2, hi - .16, 0, .085, T, K.plaster, 25); A.box(B, a - .04, b + .04, lo, lo + .2, 0, .12, T, K.plaster); A.box(B, a - .04, b + .04, hi - .16, hi, 0, .13, T, K.plaster); } if (!q.shop) for (let v = .56, k = 0; v < (up ? q.gh - .4 : 0); v += .34, k++) { const w = k % 2 ? .3 : .44; A.box(B, 0, Math.min(w, q.mU + .02), v, v + .31, 0, .045, T, K.stone, 27); A.box(B, q.l - Math.min(w, q.mU + .02), q.l, v, v + .31, 0, .045, T, K.stone, 27); } }
  if (q.order === 3) { const m = dm >= 0 ? dm : q.l / 2, w = q.bw / 2 - .12; for (const s of [-1, 1]) for (let k = 0; k < 3; k++) { const u = m + s * (w + k * .15), t = top + q.par + .35 - k * .16; if (u > .1 && u < q.l - .1) A.box(B, u - .04, u + .04, up ? q.gh - .2 : 2.6, t, 0, .24 - k * .05, T, K.plaster, 31); } }
  if (dm >= 0 && q.gh > 3) { const w = Math.min(1.5, q.bw / 2 + .1), v = Math.min(3, q.gh - .3); A.box(B, dm - w, dm + w, v, v + .12, 0, q.order === 1 ? 1.15 : .8, T, K.concrete); if (q.order !== 1) for (const s of [-1, 1]) A.box(B, dm + s * (w - .2) - .06, dm + s * (w - .2) + .06, v - .42, v, 0, .3, T, K.plaster); }
}
/** Buildings modelled by hand from photographs get no generated roof clutter. */
const NOPROP = new Set(['w278139137', 'w93787841', 'w278139357', 'w120789231', 'w120789224']);
/** Half-round capping along a roof ridge or hip. */
function ridge(B: Buf, a: V, b: V, c: number[], r: number) { const dx = b[0] - a[0], dz = b[2] - a[2], l = Math.hypot(dx, dz), L3 = Math.hypot(l, b[1] - a[1]); if (l < .3) return; const px = -dz / l, pz = dx / l, P = (p: V, t: number): V => [p[0] + px * Math.cos(t) * r, p[1] + Math.sin(t) * r * .8 + .015, p[2] + pz * Math.cos(t) * r]; for (let i = 0; i < 3; i++) { const t = i * 1.0472, u = t + 1.0472, m = t + .5236; B.quad(P(a, t), P(b, t), P(b, u), P(a, u), [px * Math.cos(m), Math.sin(m), pz * Math.cos(m)], [0, i * .1, L3, i * .1, L3, i * .1 + .1, 0, i * .1 + .1], c, K.plaster); } }
/** Eaves gutter: a small square trough under the roof edge. */
function gutter(B: Buf, a: V, b: V) { const dx = b[0] - a[0], dz = b[2] - a[2], l = Math.hypot(dx, dz); if (l < 1) return; const A = new Frame(a[0], a[1], a[2], dx / l, dz / l, dz / l, -dx / l); A.box(B, 0, l, -.1, .015, -.05, .07, [.5, .49, .46], K.paint); }
export function cyl(B: Buf, x: number, y: number, z: number, r: number, h: number, c: number[]) { for (let i = 0; i < 10; i++) { const a = i * .6283, b = a + .6283, m = a + .314; B.quad([x + Math.cos(a) * r, y, z + Math.sin(a) * r], [x + Math.cos(b) * r, y, z + Math.sin(b) * r], [x + Math.cos(b) * r, y + h, z + Math.sin(b) * r], [x + Math.cos(a) * r, y + h, z + Math.sin(a) * r], [Math.cos(m), 0, Math.sin(m)], [0, 0, .4, 0, .4, h, 0, h], c, K.flat); B.quad([x, y + h * 1.06, z], [x + Math.cos(a) * r, y + h, z + Math.sin(a) * r], [x + Math.cos(b) * r, y + h, z + Math.sin(b) * r], [x, y + h * 1.06, z], [0, 1, 0], [0, 0, 1, 0, 1, 1, 0, 0], c, K.flat); } }
/** Café chairs built on the main thread, so people can sit on them: chair x, floor y, z, facing, and the table. */
export const SEATS: { x: number; y: number; z: number; r: number; tx: number; ty: number; tz: number }[] = [];
export function cafe(B: Buf, A: Frame, u: number, o: number) { if (typeof document !== 'undefined') for (const s of [-1, 1]) { const a = A.p(u + s * .74, 0, o), t = A.p(u, .75, o); SEATS.push({ x: a[0], y: a[1], z: a[2], r: Math.atan2(t[0] - a[0], t[2] - a[2]), tx: t[0], ty: t[1], tz: t[2] }); } const c = [.62, .6, .56], m = [.2, .2, .2], w = A.p(u, 0, o); cyl(B, w[0], w[1], w[2], .025, .72, m); cyl(B, w[0], w[1] + .72, w[2], .36, .03, c); for (const s of [-1, 1]) { A.box(B, u + s * .72 - .2, u + s * .72 + .2, .42, .46, o - .2, o + .2, [.5, .32, .18], K.paint); const bx = s < 0 ? u - .93 : u + .9; A.box(B, bx, bx + .03, .46, .88, o - .2, o + .2, [.5, .32, .18], K.paint); for (const [a, b] of [[-.18, -.18], [.15, -.18], [-.18, .15], [.15, .15]]) A.box(B, u + s * .72 + a, u + s * .72 + a + .03, 0, .42, o + b, o + b + .03, m, K.paint, 25 ); } }
const COLS = 4, ROWS = 32;
function atlas(B: Buf, id: number) { const c = id % COLS, r = (id / COLS) | 0, u0 = c / COLS, u1 = (c + 1) / COLS, v0 = (r + 1) / ROWS, v1 = r / ROWS, s = (B.n - 4) * 2; B.uv.set([u1, v0, u0, v0, u0, v1, u1, v1], s); }
/** Unpack a streamed tile. */
export function parse(buf: ArrayBuffer) { const h = new Uint32Array(buf, 0, 3), js = new Uint8Array(buf, 12, h[0]), o = 12 + h[0], nv = h[1], ni = h[2]; const json = JSON.parse(new TextDecoder().decode(js)) as TileJson; const pos = new Int16Array(buf.slice(o, o + nv * 6)), kind = new Uint8Array(buf, o + nv * 6, nv); let q = o + nv * 7; q += (4 - (nv * 7) % 4) % 4; return { json, pos, kind, idx: new Uint32Array(buf.slice(q, q + ni * 4)) }; }
const GK = [K.asphalt, K.paving, K.dirt, K.grass, K.paving, K.concrete, K.dirt, K.flat], GC = [[1, .98, .95], [.92, .87, .80], [.98, .96, .93], [1, 1, 1], [1, 1, 1], [1, .98, .94], [1, .97, .93], [.82, .81, .76]];
export function groundMesh(t: ReturnType<typeof parse>): Mesh {
  const n = t.kind.length, m: Mesh = { pos: new Float32Array(n * 3), nrm: new Int8Array(n * 4), col: new Uint8Array(n * 4), uv: new Float32Array(n * 2), win: new Float32Array(n * 2).fill(-9), idx: t.idx };
  for (let i = 0; i < n; i++) { const x = t.pos[i * 3] / 100, y = t.pos[i * 3 + 1] / 100, z = t.pos[i * 3 + 2] / 100, k = t.kind[i], c = GC[k]; m.pos.set([x, y, z], i * 3); m.nrm[i * 4 + 1] = 127; m.uv[i * 2] = x; m.uv[i * 2 + 1] = k === 5 ? z + y : z; m.col.set([c[0] * 255, c[1] * 255, c[2] * 255, GK[k] * 8], i * 4); } yellow(t, m);
  return m;
}
/** Satellite-detected outlines replaced by the hand-made Enda Mariam gate: x, z, radius. */
/** Detected 'buildings' that photographs show are not: Enda Mariam's gate, and the landings of the Mai Jah Jah stairs. */
/** Terraces of the Mai Jah Jah stairs, traced as buildings in OpenStreetMap; photographs of November 2026 show steps and basins there. */
const NOT_BUILT = new Set(['w1521024146', 'w1521020475', 'w1521026809', 'w1521018329', 'w1521021456', 'w1521023639', 'w1521026561']);
const CUT = [[-287, 19.9, 3], [-1584, 451, 3], [-1552, 490, 4], [-1592, 447, 4], [375, -264, 5], [593, -23.5, 4], [23, -325, 4], [-34, -320, 5], [342.5, -324, 13], [130, 424, 13], [145, 438, 14], [156, 450, 8], [141, -220, 5]]; export const cut = (b: Bld, ox: number, oz: number) => { if (b.o?.startsWith('w')) return NOT_BUILT.has(b.o.split('@')[0]); let x = 0, z = 0; for (let i = 0; i < b.p.length; i += 2) { x += b.p[i]; z += b.p[i + 1]; } const n = b.p.length * 50; return CUT.some(c => Math.hypot(x / n + ox - c[0], z / n + oz - c[1]) < c[2]); };
export const cellOf = (b: Bld, T: number) => { let x = 0, z = 0; for (let i = 0; i < b.p.length; i += 2) { x += b.p[i]; z += b.p[i + 1]; } const n = b.p.length / 2; return (x / n / 100 < T / 2 ? 0 : 1) + (z / n / 100 < T / 2 ? 0 : 2); };

/** 1 m grid of a tile: ground kind where plants or stones may lie (grass, dirt), 0 elsewhere, plus the surface height in cm. */
export function softGround(m: Mesh, json: TileJson, T: number) { const k = new Uint8Array(T * T), y = new Int16Array(T * T); let any = false; for (let q = 0; q < m.idx.length; q += 3) { const [a, b, c] = [m.idx[q], m.idx[q + 1], m.idx[q + 2]], kd = Math.round(m.col[a * 4 + 3] / 8); if (kd !== K.grass && kd !== K.dirt) continue; const ax = m.pos[a * 3], az = m.pos[a * 3 + 2], bx = m.pos[b * 3], bz = m.pos[b * 3 + 2], cx = m.pos[c * 3], cz = m.pos[c * 3 + 2], D = (bx - ax) * (cz - az) - (cx - ax) * (bz - az); if (Math.abs(D) < 1e-6) continue; for (let j = Math.max(0, Math.floor(Math.min(az, bz, cz))); j < Math.min(T, Math.ceil(Math.max(az, bz, cz))); j++) for (let i = Math.max(0, Math.floor(Math.min(ax, bx, cx))); i < Math.min(T, Math.ceil(Math.max(ax, bx, cx))); i++) { const px = i + .5 - ax, pz = j + .5 - az, u = (px * (cz - az) - (cx - ax) * pz) / D, v = ((bx - ax) * pz - px * (bz - az)) / D; if (u < 0 || v < 0 || u + v > 1) continue; k[j * T + i] = kd; y[j * T + i] = Math.round((m.pos[a * 3 + 1] * (1 - u - v) + m.pos[b * 3 + 1] * u + m.pos[c * 3 + 1] * v) * 100); any = true; } }
  if (any) for (const b of json.b) { const p = b.p, n = p.length; let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9; for (let i = 0; i < n; i += 2) { x0 = Math.min(x0, p[i]); x1 = Math.max(x1, p[i]); z0 = Math.min(z0, p[i + 1]); z1 = Math.max(z1, p[i + 1]); } for (let j = Math.max(0, Math.floor(z0 / 100) - 1); j <= Math.min(T - 1, z1 / 100 + 1); j++) for (let i = Math.max(0, Math.floor(x0 / 100) - 1); i <= Math.min(T - 1, x1 / 100 + 1); i++) { if (!k[j * T + i]) continue; const x = i * 100 + 50, z = j * 100 + 50; let c = false, near = false; for (let a = 0, d = n - 2; a < n; d = a, a += 2) { if ((p[a + 1] > z) !== (p[d + 1] > z) && x < (p[d] - p[a]) * (z - p[a + 1]) / (p[d + 1] - p[a + 1]) + p[a]) c = !c; const ex = p[d] - p[a], ez = p[d + 1] - p[a + 1], t = Math.min(1, Math.max(0, ((x - p[a]) * ex + (z - p[a + 1]) * ez) / (ex * ex + ez * ez || 1))); if (Math.hypot(x - p[a] - ex * t, z - p[a + 1] - ez * t) < 75) near = true; } if (c || near) k[j * T + i] = 0; } }
  return any ? { k, y } : null; }

/** Lane lines (thin) are worn yellow, as on the photographs of Harnet Avenue; crossings stay white. */
function yellow(t: any, m: any) { const I = t.idx ?? t.index ?? m.idx; if (!I) return; for (let f = 0; f + 2 < I.length; f += 3) { const a = [I[f], I[f + 1], I[f + 2]]; if (t.kind[a[0]] !== 7) continue; let e = 9; for (let q = 0; q < 3; q++) { const i = a[q] * 3, j = a[(q + 1) % 3] * 3; e = Math.min(e, Math.hypot(t.pos[i] - t.pos[j], t.pos[i + 2] - t.pos[j + 2]) / 100); } if (e < .2) for (const i of a) { m.col[i * 4] = 205; m.col[i * 4 + 1] = 158; m.col[i * 4 + 2] = 62; } } }
