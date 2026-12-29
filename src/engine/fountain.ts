import * as THREE from 'three/webgpu';
import { Fn, Loop, attribute, positionWorld, positionGeometry, positionLocal, normalView, normalWorld, time, uniform, vec2, vec3, float, mix, sin, cos, step, int } from 'three/tsl';
import type { Engine } from './Engine'; import { Buf, K } from './worldgen'; import { toGeo } from './World'; import { U, planar, fresnel, glows, lampLight } from './materials'; import { Lit, noise, slope } from './surface';
/**
 * Mai Jah Jah, the stepped fountain 450 m south-east of Cinema Impero. Outline from OpenStreetMap (w278141435).
 * Form from photographs by Codas (22 November 2026) and Sailko on Wikimedia Commons: brick pillars with flagpoles, two flights of stairs either side of a chain of basins, a round banded tower at the head of each basin, rubble walls round the gardens.
 * The landings also show in satellite building detection, which mistook them for roofs; that gives their spacing (about 10 m).
 * In the 2026 photographs the basins are dry, so they start dry. Visitors can let the water run.
 */
type V = [number, number, number];
const O = [118.5, 410.8], T = [.704, .710], D0 = .4, FLIGHT = [13.4, 23.2, 32.8, 42.6], RUN = 2.2, END = 55, IN = 1.6, OUT = 6; // metres along (t) and across (d) the axis
export const xz = (t: number, d: number): [number, number] => [O[0] + T[0] * t - T[1] * (d + D0), O[1] + T[1] * t + T[0] * (d + D0)];
export const td = (x: number, z: number): [number, number] => { const a = x - O[0], b = z - O[1]; return [a * T[0] + b * T[1], -a * T[1] + b * T[0] - D0]; };
const EDGE = [[151.5, 405.7], [157.9, 409.3], [165.3, 415.3], [169, 419.9], [171.5, 424.9], [173.2, 433.1]], EDGE_L = [[112.7, 425.1], [113.7, 432.6], [116.5, 440.5], [119.4, 446.4], [124.9, 453.3], [133.6, 458.4], [144.4, 463.1]];
const CREAM = [1, .89, .68], CONC = [.93, .88, .79], BRICK = [.90, .83, .77], STONE = [.62, .59, .56], BLUE = [.60, .72, .78], HEDGE = [.80, .92, .52], WHITE = [.86, .86, .84], SLAB = [1, .93, .82];
export const water = { on: false, level: uniform(0) };
/** Light focused by a rippled surface: five turns of a folded sine field, sharpened into bright threads that drift and merge. */
export const caustics = (p: any): any => (Fn as any)(() => { const q = p.mul(3.1).mod(6.28318).sub(250).toVar(), i = q.toVar(), c = float(1).toVar(), T = time.mul(.5).add(23); Loop({ start: int(0), end: int(5), type: 'int', condition: '<' } as any, ({ i: n }: any) => { const t = T.mul(float(3.5).div(float(n).add(1)).oneMinus()).toVar(); i.assign(q.add(vec2(cos(t.sub(i.x)).add(sin(t.add(i.y))), sin(t.sub(i.y)).add(cos(t.add(i.x)))))); c.addAssign(vec2(q.x.div(sin(i.x.add(t)).div(.005)), q.y.div(cos(i.y.add(t)).div(.005))).length().reciprocal()); }); return float(1.17).sub(c.div(5).pow(1.4)).abs().pow(8).clamp(0, 3); })();
export class Fountain {
  y: number[] = []; root = new THREE.Group(); basins: { t0: number; t1: number; y: number }[] = []; segs: number[] = []; private wet = new THREE.Group();
  constructor(public e: Engine) {
    const h = (t: number, d: number) => e.geo.ht(...xz(t, d)), top = (a: number, b: number) => { let m = -1e9; for (let t = a; t <= b; t += 1.5) for (const d of [-OUT, 0, OUT]) m = Math.max(m, h(t, d)); return m + .24; };
    this.y = [top(0, FLIGHT[0]), ...FLIGHT.map((f, i) => top(f + RUN, FLIGHT[i + 1] ?? END))]; for (let i = 1; i < 5; i++) this.y[i] = Math.max(this.y[i], this.y[i - 1] + .45);
    const B = new Buf(true), P = new Buf(), y = this.y;
    // box in the fountain's own frame
    const box = (t0: number, t1: number, d0: number, d1: number, a: number, b: number, c: number[], k: number, cap = c, ck = k, M = B) => { const q = (t: number, d: number, v: number): V => { const [x, z] = xz(t, d); return [x, v, z]; }, L = t1 - t0, W = d1 - d0, H = b - a, uv = (w: number) => [0, 0, w, 0, w, H, 0, H]; M.quad(q(t0, d0, a), q(t0, d1, a), q(t0, d1, b), q(t0, d0, b), [-T[0], 0, -T[1]], uv(W), c, k); M.quad(q(t1, d0, a), q(t1, d1, a), q(t1, d1, b), q(t1, d0, b), [T[0], 0, T[1]], uv(W), c, k); M.quad(q(t0, d0, a), q(t1, d0, a), q(t1, d0, b), q(t0, d0, b), [T[1], 0, -T[0]], uv(L), c, k); M.quad(q(t0, d1, a), q(t1, d1, a), q(t1, d1, b), q(t0, d1, b), [-T[1], 0, T[0]], uv(L), c, k); M.quad(q(t0, d0, b), q(t1, d0, b), q(t1, d1, b), q(t0, d1, b), [0, 1, 0], [t0, d0, t1, d0, t1, d1, t0, d1].map(v => ck === K.paving ? v * .42 : v), cap, ck); };
    const drum = (t: number, r: number, a: number, b: number, c: number[], M = B, k = K.concrete as number, lid = true) => { const [x, z] = xz(t, 0), n = 28; for (let i = 0; i < n; i++) { const p = i / n * 6.28319, q = (i + 1) / n * 6.28319, m = (p + q) / 2, A: V = [x + Math.cos(p) * r, a, z + Math.sin(p) * r], C: V = [x + Math.cos(q) * r, a, z + Math.sin(q) * r]; M.quad(A, C, [C[0], b, C[2]], [A[0], b, A[2]], [Math.cos(m), 0, Math.sin(m)], [p * r, 0, q * r, 0, q * r, b - a, p * r, b - a], c, k); if (lid) for (const v of [b, a]) M.quad([x, v, z], [A[0], v, A[2]], [C[0], v, C[2]], [C[0], v, C[2]], [0, v === b ? 1 : -1, 0], [x, z, A[0], A[2], C[0], C[2], C[0], C[2]], c, k); } };
    const wall = (t0: number, t1: number, d: number, a: number, b: number, w = .34, c = CREAM) => { box(t0, t1, d - w / 2, d + w / 2, a, b - .1, c, K.plaster); box(t0 - .02, t1 + .02, d - w / 2 - .03, d + w / 2 + .03, b - .1, b, BRICK, K.brick); };
    // paving and stairs
    this.y0 = top(0, 0) - .04; for (let j = 0; j < 9; j++) { const a = j * FLIGHT[0] / 9, b = (j + 1) * FLIGHT[0] / 9 + .02, q = (t: number, d: number): V => { const [x, z] = xz(t, d); return [x, this.plaza(t), z]; }; B.quad(q(a, -OUT), q(b, -OUT), q(b, OUT), q(a, OUT), [0, 1, 0], [a, -OUT, b, -OUT, b, OUT, a, OUT].map(v => v * .42), SLAB, K.paving); } box(-.02, .1, -OUT, OUT, this.y0 - 1, this.y0 - .01, CONC, K.concrete);
    FLIGHT.forEach((f, i) => { const n = Math.max(3, Math.round((y[i + 1] - y[i]) / .15)), r = (y[i + 1] - y[i]) / n, g = RUN / n; for (const s of [-1, 1]) for (let j = 0; j < n; j++) { const a = Math.min(s * IN, s * OUT), b = Math.max(s * IN, s * OUT); box(f + j * g, f + (j + 1) * g + .05, a, b, y[i] - .5, y[i] + (j + 1) * r, [.72, .68, .66], K.brick, [.80, .75, .69], K.concrete); } box(f + RUN, (FLIGHT[i + 1] ?? END) + .3, -OUT, OUT, y[i + 1] - 1.4, y[i + 1], CONC, K.concrete, SLAB, K.paving); });
    // basins with a banded tower at the head of each, standing against the block that carries the next one
    FLIGHT.forEach((f, i) => { const Y = y[i], t0 = i ? FLIGHT[i - 1] + RUN + 2.2 : 2.6, t1 = f + .7, up = y[i + 1] + .75, rim = Y + .72; this.basins.push({ t0: t0 + .2, t1, y: Y });
      wall(t0, t1 + .3, -IN + .17, Y - .3, rim); wall(t0, t1 + .3, IN - .17, Y - .3, rim); const lip = (t: number) => { box(t, t + .34, -IN, IN, Y - .3, rim - .1, CREAM, K.plaster); box(t - .03, t + .37, -IN - .03, IN + .03, rim - .1, rim, BRICK, K.brick); }; lip(t0);
      box(t0 + .3, t1 + .2, -IN + .3, IN - .3, Y - .2, Y + .08, BLUE, K.concrete, BLUE, K.concrete, P); // painted floor
      for (const s of [-1, 1]) { const d = s * (IN - .345); box(t0 + .34, t1, Math.min(d, d - s * .012), Math.max(d, d - s * .012), Y, rim - .16, [.80, .76, .68], K.concrete, CONC, K.concrete, P); }
      const bk = t1 + .1; box(bk, (i < 3 ? FLIGHT[i] + RUN + 2.25 : FLIGHT[i] + RUN + 1.2), -IN, IN, Y - .3, up - .1, CREAM, K.plaster); box(bk - .04, (i < 3 ? FLIGHT[i] + RUN + 2.25 : FLIGHT[i] + RUN + 1.2), -IN - .04, IN + .04, up - .1, up, BRICK, K.brick);
      for (const s of [-1, 1]) box(f - .1, f + .75, Math.min(s * IN, s * (IN + .28)), Math.max(s * IN, s * (IN + .28)), Y, up, CREAM, K.plaster); // piers at the foot of the stairs
      const c = t1 - .62, H = up - Y, b0 = H * .5, g = (H * .5) / 6; drum(c, 1.02, Y, Y + b0, [.70, .66, .58], P); drum(c, .74, Y + b0, up - .05, [.16, .15, .14]); for (let j = 0; j < 3; j++) drum(c, j === 2 ? 1.1 : 1.05, Y + b0 + g * (j * 2 + (j === 2 ? .7 : .8)), Y + b0 + g * (j * 2 + 2) + (j === 2 ? .02 : 0), j === 2 ? BLUE : [.66, .64, .58]); this.water(t0 + .34, t1, c, Y + .55, up - .12); });
    // side walls that step up with the stairs, with cream piers and a low bench
    for (const s of [-1, 1]) { const d = s * (OUT + .25); FLIGHT.forEach((f, i) => { box(f - .5, f + .45, d - .45, d + .45, y[i] - .8, y[i + 1] + .95, CREAM, K.plaster); wall(f + .45, f + RUN + .5, d, y[i] - .8, y[i + 1] + .8, .4); box(f + RUN + .4, f + RUN + 1.2, d - .42, d + .42, y[i] - .8, y[i + 1] + 1.1, CREAM, K.plaster); const n = FLIGHT[i + 1] ?? END; wall(f + RUN + 1.2, n - .5, d, y[i + 1] - 1, y[i + 1] + .55, .4, BRICK); }); wall(2.2, FLIGHT[0] - .5, d, y[0] - .8, y[0] + .55, .4, BRICK);
      const p = s * 7.6; box(.2, 1.9, p - 1.3, p + 1.3, y[0] - 1.5, y[0] + 2.1, BRICK, K.brick, BRICK, K.brick); for (let j = 0; j < 3; j++) box(.12, .22, p + (j - 1) * .34 - .07, p + (j - 1) * .34 + .07, y[0] + .95, y[0] + 1.95, [.2, .12, .1], K.paint); box(2, 2.14, p - .07, p + .07, y[0], y[0] + 10.8, WHITE, K.paint); this.block(.2, 2.1, p - 1.3, p + 1.3); this.block(2.2, END, d - .3, d + .3); }
    this.basins.forEach((b, i) => this.block(b.t0 - .2, FLIGHT[i] + RUN + (i < 3 ? 2.3 : 1.2), -IN - .05, IN + .05));
    // rubble walls and clipped hedges round the gardens
    for (const [E, s] of [[[xz(1, 8.9).reverse().reverse(), ...EDGE_L], 1], [[xz(1, -8.9), ...EDGE], -1]] as [number[][], number][]) for (let i = 0; i < E.length - 1; i++) { const [x0, z0] = E[i], [x1, z1] = E[i + 1], L = Math.hypot(x1 - x0, z1 - z0), nx = -(z1 - z0) / L * -s, nz = (x1 - x0) / L * -s, m = Math.ceil(L / 3); for (let j = 0; j < m; j++) { const A = [x0 + (x1 - x0) * j / m, z0 + (z1 - z0) * j / m], C = [x0 + (x1 - x0) * (j + 1) / m, z0 + (z1 - z0) * (j + 1) / m], strip = (o0: number, o1: number, a: number, b: number, c: number[], k: number) => { const Q = (p: number[], o: number, v: number): V => [p[0] - nx * o, e.geo.ht(p[0], p[1]) + v, p[1] - nz * o], l = L / m, u = j * l; for (const [o, n] of [[o0, 1], [o1, -1]]) B.quad(Q(A, o, a), Q(C, o, a), Q(C, o, b), Q(A, o, b), [nx * n, 0, nz * n], [u, 0, u + l, 0, u + l, b - a, u, b - a], c, k); B.quad(Q(A, o0, b), Q(C, o0, b), Q(C, o1, b), Q(A, o1, b), [0, 1, 0], [u, o0, u + l, o0, u + l, o1, u, o1], c, k); }; strip(0, .4, -.6, .85, STONE, K.stone); strip(-.05, .45, .85, .95, CONC, K.concrete); strip(.75, 1.75, -.2, 1.5, HEDGE, K.grass); } this.segs.push(x0, z0, x1, z1); }
    for (const [t0, t1, d] of [[4, 12, 8.6], [15.5, 22, 8.6], [25, 31.5, 8.6], [35, 41, 8.6], [17, 30, 14.5], [33, 44, 14.5]]) for (const s of [-1, 1]) { const a = h((t0 + t1) / 2, s * d); box(t0, t1, s * d - .55, s * d + .55, a - .8, a + 1, HEDGE, K.grass, HEDGE, K.grass); }
    const add = (b: Buf, m: THREE.Material) => { const o = new THREE.Mesh(toGeo(b.out()), m); o.castShadow = o.receiveShadow = true; this.root.add(o); }; add(B, e.world.mats.city); P.win = null; add(P, poolMaterial()); this.root.add(this.wet); this.wet.visible = false;
  }
  private block(t0: number, t1: number, d0: number, d1: number) { const p = [xz(t0, d0), xz(t1, d0), xz(t1, d1), xz(t0, d1)]; for (let i = 0; i < 4; i++) this.segs.push(...p[i], ...p[(i + 1) % 4]); }
  private surf: any = null; private fall: any = null;
  private water(t0: number, t1: number, c: number, y: number, top: number) {
    this.surf ??= surfaceMaterial(); this.fall ??= fallMaterial(); const L = t1 - t0, g = new THREE.PlaneGeometry(L, IN * 2 - .68).rotateX(-Math.PI / 2), m = new THREE.Mesh(g, this.surf), [x, z] = xz((t0 + t1) / 2, 0); m.position.set(x, y, z); m.rotation.y = -Math.atan2(T[1], T[0]); m.receiveShadow = true; m.renderOrder = 2; this.wet.add(m);
    const f = new THREE.Mesh(new THREE.CylinderGeometry(1.115, 1.17, top - y, 40, 1, true), this.fall), [a, b] = xz(c, 0); f.position.set(a, (top + y) / 2, b); f.renderOrder = 3; this.wet.add(f);
  }
  private y0 = 0; /** The lower plaza climbs gently from the street. */
  private plaza(t: number) { return this.y0 + (this.y[0] - this.y0) * Math.min(1, Math.max(0, t / 9)); }
  /** Walking surface of the plaza, stairs and landings; undefined outside them. */
  height(x: number, z: number): number | undefined { const [t, d] = td(x, z); if (t < 0 || t > END || Math.abs(d) > OUT) return; let y = this.plaza(t); FLIGHT.forEach((f, i) => { y += (this.y[i + 1] - this.y[i]) * Math.min(1, Math.max(0, (t - f) / RUN)); }); return y; }
  /** The basin nearest the viewer, for the mirror plane. */
  near(p: { x: number; z: number }) { const [t, d] = td(p.x, p.z); let b = this.basins[0], m = 1e9; for (const q of this.basins) { const k = Math.hypot(Math.max(0, q.t0 - t, t - q.t1), Math.max(0, Math.abs(d) - IN)); if (k < m) { m = k; b = q; } } return { d: m, y: b.y + .55 * water.level.value, c: xz((b.t0 + b.t1) / 2, 0) }; }
  update(dt: number) { const l = water.level, to = water.on ? 1 : 0; l.value += (to - l.value) * Math.min(1, dt * .9); if (Math.abs(to - l.value) < .004) l.value = to; this.wet.visible = l.value > .01; }
}
/** Painted concrete below the water line: chipped blue paint when dry, darker with moving threads of light when full. */
function poolMaterial() {
  const m = new THREE.MeshStandardNodeMaterial(), c = attribute('color', 'vec4') as any, P = positionWorld as any, up = step(.5, normalWorld.y), n = noise(P.xz.div(3.1)), f = noise(P.xz.div(.9).add(P.y)), base = c.rgb.pow(2.2), side = noise(vec2(P.x.add(P.z).div(2.7), P.y.div(4))), chip = step(.52, n.r.mul(.7).add(f.a.mul(.4))).mul(step(c.r.add(.1), c.b));
  const dirt = mix(vec3(1), vec3(.50, .44, .36), n.g.mul(.8).mul(up)).mul(side.r.mul(.5).add(.68)), dry = mix(base, vec3(.36, .33, .28), chip).mul(dirt), on = water.level, w = on.mul(.93).add(.04);
  const depth = attribute('uv', 'vec2') as any, under = mix(step(depth.y, w.mul(.56)), float(1), up).mul(on);
  const k = caustics(mix(vec2(P.x.add(P.z).mul(.7), P.y.mul(1.4)), P.xz, up).mul(1.15)); m.colorNode = mix(dry, dry.mul(vec3(.40, .68, .74)).mul(k.mul(2.1).add(.55)), under).min(1.4); m.roughnessNode = mix(float(.9), float(.35), under); m.metalnessNode = float(0);
  const s = slope(P.xz.div(.8).add(P.y)); m.normalNode = normalView.add(vec3(s.xy.mul(.12), 0)).normalize(); m.emissiveNode = (m.colorNode as any).mul(lampLight(normalWorld)).mul(1.9); glows(m); return m;
}
/** Water surface: mirrored surroundings by Fresnel, moving ripples, and clear enough to show the floor. */
function surfaceMaterial() {
  const m = new THREE.MeshStandardNodeMaterial({ transparent: true, depthWrite: false }), P = positionWorld as any, a = slope(P.xz.div(1.7).add(time.mul(.045))), b = slope(P.xz.div(.63).sub(vec2(time.mul(.07), time.mul(-.05)))), r = a.zw.mul(.5).add(b.xy.mul(.6)).mul(.16); m.normalNode = normalView.add(vec3(r, 0)).normalize(); m.colorNode = vec3(.02, .07, .08); m.roughnessNode = float(.05); m.metalnessNode = float(0);
  const F = fresnel(.02), R = planar(float(.6), r.mul(.16)); m.emissiveNode = R.mul(F).add(lampLight(normalWorld).mul(vec3(.02, .05, .05))); (m as any).opacityNode = F.mul(.75).add(.2).clamp(0, .95).mul(U.rain.mul(.1).add(1)); m.aoNode = U.mirror.mul(.92).oneMinus(); /* the mirror replaces the sky map */ m.positionNode = positionLocal.sub(vec3(0, water.level.oneMinus().mul(.47), 0)); glows(m); return m;
}
/** Thin sheets falling over the tower's rings. */
function fallMaterial() {
  const m = new Lit({ transparent: true, depthWrite: false, side: THREE.DoubleSide }), P = positionGeometry as any, u = attribute('uv', 'vec2') as any, n = noise(vec2(u.x.mul(6), P.y.mul(.16).add(time.mul(.55)))), q = noise(vec2(u.x.mul(17), P.y.mul(.3).add(time.mul(.8)))); m.colorNode = vec3(.72, .82, .86); m.roughnessNode = float(.18); m.thruNode = vec3(.5, .6, .62); m.normalNode = normalView.add(vec3(n.r.sub(.5).mul(.5), q.a.sub(.5).mul(.3), 0)).normalize(); (m as any).opacityNode = n.r.mul(.6).add(q.r.mul(.5)).sub(.32).clamp(0, .62).mul(water.level); m.emissiveNode = lampLight(normalWorld).mul(.7); glows(m); return m;
}
