import * as THREE from 'three/webgpu';
import { texture, normalView, positionViewDirection, float, Fn, interleavedGradientNoise, screenCoordinate, vec2, texture as tx, reference, renderGroup, max } from 'three/tsl';
/**
 * Procedural noise, made once in code and tiled over the city at several scales.
 * r = soft blotches, g = ridges, b = cells, a = fine grain. The second texture holds slopes: rg = fine grain, ba = blotches.
 */
const S = 256;
const make = () => {
  const h = (x: number, y: number, s: number) => { let n = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(s, 1274126177); n = Math.imul(n ^ (n >>> 13), 1103515245); return ((n ^ (n >>> 16)) >>> 0) / 4294967296; };
  const layer = (p: number, s: number) => { const g = new Float32Array(p * p); for (let i = 0; i < g.length; i++) g[i] = h(i % p, (i / p) | 0, s); return (x: number, y: number) => { x *= p; y *= p; const i = x | 0, j = y | 0; let u = x - i, v = y - j; u *= u * (3 - 2 * u); v *= v * (3 - 2 * v); const a = (j % p) * p, b = ((j + 1) % p) * p, k = i % p, l = (i + 1) % p; return (g[a + k] * (1 - u) + g[a + l] * u) * (1 - v) + (g[b + k] * (1 - u) + g[b + l] * u) * v; }; };
  const fbm = (p: number, o: number, s: number, ridge = false) => { const L = Array.from({ length: o }, (_, i) => layer(p << i, s + i)), f = new Float32Array(S * S); let lo = 9, hi = -9; for (let i = 0; i < f.length; i++) { let v = 0, a = .5; for (const q of L) { const n = q((i % S) / S, ((i / S) | 0) / S); v += a * (ridge ? 1 - Math.abs(n * 2 - 1) : n); a *= .5; } f[i] = v; lo = Math.min(lo, v); hi = Math.max(hi, v); } for (let i = 0; i < f.length; i++) f[i] = (f[i] - lo) / (hi - lo); return f; };
  const R = fbm(4, 6, 1), G = fbm(5, 5, 11, true), A = fbm(32, 3, 31), B = new Float32Array(S * S), c = 14; for (let i = 0; i < B.length; i++) { const x = (i % S) / S * c, y = ((i / S) | 0) / S * c; let d = 9; for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) { const X = Math.floor(x) + a, Y = Math.floor(y) + b, m = (X + c) % c, n = (Y + c) % c; d = Math.min(d, Math.hypot(X + h(m, n, 51) - x, Y + h(m, n, 52) - y)); } B[i] = Math.min(1, d); }
  const n = new Uint8Array(S * S * 4), s = new Uint8Array(S * S * 4), dd = (f: Float32Array, i: number, k: number) => { const x = i % S, y = (i / S) | 0; return [(f[y * S + (x + S - 1) % S] - f[y * S + (x + 1) % S]) * k, (f[((y + S - 1) % S) * S + x] - f[((y + 1) % S) * S + x]) * k]; }, e = (v: number) => Math.max(0, Math.min(255, 127.5 + v * 127.5));
  for (let i = 0; i < S * S; i++) { n.set([R[i] * 255, G[i] * 255, B[i] * 255, A[i] * 255], i * 4); const p = dd(A, i, 1.6), q = dd(R, i, 7); s.set([e(p[0]), e(p[1]), e(q[0]), e(q[1])], i * 4); }
  return [n, s].map(d => { const t = new THREE.DataTexture(d, S, S, THREE.RGBAFormat, THREE.UnsignedByteType); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 4; t.needsUpdate = true; return t; });
};
export const [NOISE, SLOPE] = make();
export const noise = (p: any) => texture(NOISE, p) as any, slope = (p: any) => (texture(SLOPE, p) as any).mul(2).sub(1);
/**
 * Standard lighting plus two terms that follow the same light and shadow:
 * scatter – light that enters a thin or soft thing and leaves elsewhere (sun through leaves, the soft red edge of shade on skin);
 * rim – the Fresnel edge that lights up when the sun is behind the subject.
 */
class Model extends (THREE as any).PhysicalLightingModel {
  [k: string]: any; constructor(public m: Lit) { super(); }
  direct(d: any, b: any) {
    super.direct(d, b); const L = d.lightDirection, C = d.lightColor, V = positionViewDirection as any, N = normalView as any, nl = N.dot(L), out = d.reflectedLight.directDiffuse;
    if (this.m.thruNode) { const t = V.dot(L.add(N.mul(.25)).normalize().negate()).saturate().pow(3).mul(1.6).add(nl.negate().saturate().mul(.55)); out.addAssign(C.mul(this.m.thruNode).mul(t).mul(.32)); }
    if (this.m.softNode) { const w = nl.add(.45).div(1.45).saturate(), k = w.mul(w).sub(nl.saturate()).max(0); out.addAssign(C.mul(this.m.softNode).mul(k).mul(.32)); }
    if (this.m.rimNode) { const f = V.dot(N).saturate().oneMinus().pow(4), behind = V.dot(L).negate().mul(.6).add(.4).saturate(); out.addAssign(C.mul(this.m.rimNode).mul(f).mul(behind).mul(nl.add(.35).saturate()).mul(.3)); }
  }
}
export class Lit extends THREE.MeshStandardNodeMaterial { thruNode: any = null; softNode: any = null; rimNode: any = null; setupLightingModel() { return new Model(this) as any; } }
/**
 * Soft sun shadows. The sun is a disc, not a point, so a shadow is crisp where it meets its caster and widens with distance.
 * Testing the shadow map at several heights toward the sun tells how far off the caster is; that sets the blur.
 */
export const softShadow = (fine: boolean) => Fn(({ depthTexture, shadowCoord, shadow, depthLayer }: any) => {
  const cmp = (u: any, z: any) => { let d = tx(depthTexture, u) as any; if (depthTexture.isArrayTexture) d = d.depth(depthLayer); return d.compare(z); };
  const cam = (k: string) => (reference as any)('camera.' + k, 'float', shadow).setGroup(renderGroup), wide = cam('right').sub(cam('left')), deep = cam('far').sub(cam('near')), texel = (reference as any)('mapSize', 'vec2', shadow).setGroup(renderGroup).x.reciprocal();
  const phi = (interleavedGradientNoise as any)(screenCoordinate.xy).mul(6.28318), disc = (i: number, n: number) => { const r = Math.sqrt((i + .5) / n), a = float(i * 2.39996).add(phi); return vec2(a.cos(), a.sin()).mul(r); }, z = shadowCoord.z, uv = shadowCoord.xy;
  // 'caster at least h metres away': still dark when the test point is lifted h metres toward the sun
  const H = fine ? [1.2, 4, 11, 26] : [2, 12], T = fine ? 3 : 2; let far: any = float(0), prev = 0;
  H.forEach((h, j) => { let dark: any = float(0); for (let i = 0; i < T; i++) dark = dark.add(cmp(uv.add(disc(i + j * T, H.length * T).mul(max(float(h * .012).div(wide), texel.mul(2)))), z.sub(float(h).div(deep))).oneMinus()); far = far.add(dark.div(T).mul(h - prev)); prev = h; });
  const rad = max(far.mul(.016).add(.012).div(wide), texel.mul(1.25)).toVar(), n = fine ? 14 : 8; let s: any = float(0); for (let i = 0; i < n; i++) s = s.add(cmp(uv.add(disc(i, n).mul(rad)), z)); return s.div(n);
});
