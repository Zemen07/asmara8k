import * as THREE from 'three/webgpu';
import { MeshoptSimplifier as S } from 'three/examples/jsm/libs/meshopt_simplifier.module.js';
/** How far from the viewer things still throw a shadow you can see, in metres. */
export const shadowR = { v: 95 };
/** Instances are stored nearest first; the first `userData.near` of them are drawn into the shadow picture, the rest are too far away to matter. */
export function nearShadow(m: THREE.InstancedMesh) {
  const u = m.userData; let all = 0; m.onBeforeShadow = () => { all = m.count; if (u.near < all) m.count = u.near; }; m.onAfterShadow = () => { m.count = all; }; return m;
}
/** The same model for another group of instances. Its corners are shared, not copied: they are kept once in memory and once on the graphics chip. */
export function share(g: THREE.BufferGeometry) { const o = new THREE.BufferGeometry(); for (const k in g.attributes) o.setAttribute(k, g.attributes[k]); o.setIndex(g.index); return o; }
/** A lighter version of a model. It keeps the same corners and only drops triangles that hardly change the shape, so it costs almost no memory. `limb` keeps moving parts apart. */
export async function lighter(g: THREE.BufferGeometry, share: number, limb = 0): Promise<THREE.BufferGeometry> {
  await S.ready; const p = g.getAttribute('position'), n = g.getAttribute('normal'), c = g.getAttribute('color'), l = g.getAttribute('_LIMB'), N = p.count, P = new Float32Array(N * 3), A = new Float32Array(N * 8), I = new Uint32Array(g.index!.array);
  for (let i = 0; i < N; i++) { P[i * 3] = p.getX(i); P[i * 3 + 1] = p.getY(i); P[i * 3 + 2] = p.getZ(i); const o = i * 8; A[o] = n.getX(i); A[o + 1] = n.getY(i); A[o + 2] = n.getZ(i); A[o + 3] = c.getX(i); A[o + 4] = c.getY(i); A[o + 5] = c.getZ(i); A[o + 6] = c.itemSize > 3 ? c.getW(i) : 0; A[o + 7] = l ? l.getX(i) : n.itemSize > 3 ? n.getW(i) : 0; }
  const x = S.simplifyWithAttributes(I, P, 3, A, 8, [.15, .15, .15, .4, .4, .4, .4, limb], null, Math.floor(I.length * share / 3) * 3, .05, ['Prune'])[0] as Uint32Array, o = new THREE.BufferGeometry(); for (const k in g.attributes) o.setAttribute(k, g.attributes[k]); o.setIndex(new THREE.BufferAttribute(N < 65536 ? new Uint16Array(x) : x, 1)); return o;
}
/** A palm with half the leaflets, each one wider, so that the crown stays as full; the trunk and the frond stems lose the triangles nobody sees. */
export async function lighterPalm(g: THREE.BufferGeometry): Promise<THREE.BufferGeometry> {
  await S.ready; const I = g.index!.array, p = g.getAttribute('position'), N = p.count, P = new Float32Array(N * 3), u = new Int32Array(N), f = (a: number) => { while (u[a] !== a) a = u[a] = u[u[a]]; return a; }, at = new Map<string, number>();
  for (let v = 0; v < N; v++) { u[v] = v; P[v * 3] = p.getX(v); P[v * 3 + 1] = p.getY(v); P[v * 3 + 2] = p.getZ(v); } for (let v = 0; v < N; v++) { const h = `${Math.round(P[v * 3] * 2000)},${Math.round(P[v * 3 + 1] * 2000)},${Math.round(P[v * 3 + 2] * 2000)}`, o = at.get(h); if (o === undefined) at.set(h, v); else u[f(v)] = f(o); }
  for (let t = 0; t < I.length; t += 3) { u[f(I[t])] = f(I[t + 1]); u[f(I[t + 1])] = f(I[t + 2]); } const parts = new Map<number, number[]>(); for (let t = 0; t < I.length; t += 3) { const r = f(I[t]); let a = parts.get(r); if (!a) parts.set(r, (a = [])); a.push(I[t], I[t + 1], I[t + 2]); }
  const out: number[] = [], big: number[] = []; let n = 0; for (const a of parts.values()) { if (a.length > 12) { for (const i of a) big.push(i); continue; } if (n++ % 2) continue; for (const i of a) out.push(i);
    const V = [...new Set(a)], c = [0, 1, 2].map(k => V.reduce((s, v) => s + P[v * 3 + k], 0) / V.length); let best = 0, d = [0, 1, 0]; for (const i of V) for (const j of V) { const q = [0, 1, 2].map(k => P[i * 3 + k] - P[j * 3 + k]), l = Math.hypot(q[0], q[1], q[2]); if (l > best) { best = l; d = q.map(x => x / l); } }
    for (const v of V) { const q = [0, 1, 2].map(k => P[v * 3 + k] - c[k]), s = q[0] * d[0] + q[1] * d[1] + q[2] * d[2]; for (let k = 0; k < 3; k++) P[v * 3 + k] = c[k] + d[k] * s + (q[k] - d[k] * s) * 1.8; } }
  const b = S.simplify(new Uint32Array(big), P, 3, Math.floor(big.length * .16 / 3) * 3, .05)[0] as Uint32Array, o = new THREE.BufferGeometry(); for (const k in g.attributes) if (k !== 'position') o.setAttribute(k, g.attributes[k]); o.setAttribute('position', new THREE.BufferAttribute(P, 3)); const x = [...out, ...b]; o.setIndex(new THREE.BufferAttribute(N < 65536 ? new Uint16Array(x) : new Uint32Array(x), 1)); return o;
}
export const rest = (ms = 30) => new Promise<void>(r => setTimeout(r, ms));
