import * as THREE from 'three/webgpu';
import { Fn, If, uniform, float, vec2, vec3, vec4, mix, screenUV, screenCoordinate, interleavedGradientNoise, cameraPosition } from 'three/tsl';
import { type Slot } from './materials';
const n = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), rot = new THREE.Matrix4(), plane = new THREE.Plane(), clip = new THREE.Vector4(), q = new THREE.Vector4(), size = new THREE.Vector2();
/** Draws the scene mirrored in a plane. Two targets take turns, because the ground being drawn also reads last frame's reflection. */
export class Mirror {
  rt: THREE.RenderTarget[]; i = 0; cam = new THREE.PerspectiveCamera(); scale = .5; clear = new THREE.Color();
  constructor(public s: Slot) { this.rt = [0, 1].map(() => { const t = new THREE.RenderTarget(4, 4, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter }); return t; }); }
  off() { if (this.s.k.value) { this.s.k.value = 0; this.s.set(null); } }
  /** o = a point on the plane, n = its normal. Shadow maps are reused from the last frame. */
  render(r: THREE.WebGPURenderer, scene: THREE.Scene, cam: THREE.PerspectiveCamera, o: THREE.Vector3, up: THREE.Vector3, shadows: any[], strength: number, far: number, others: Slot[]) {
    r.getDrawingBufferSize(size); const w = Math.max(4, Math.round(Math.min(size.x, 2560) * this.scale)), h = Math.max(4, Math.round(w * size.y / size.x)), t = this.rt[this.i ^= 1]; if (t.width !== w || t.height !== h) t.setSize(w, h);
    n.copy(up); cam.updateMatrixWorld(); const v = this.cam, C = a.setFromMatrixPosition(cam.matrixWorld); if (b.subVectors(C, o).dot(n) < .05) return this.off();
    rot.extractRotation(cam.matrixWorld); const look = new THREE.Vector3(0, 0, -1).applyMatrix4(rot).add(C), refl = (p: THREE.Vector3) => p.addScaledVector(n, -2 * (p.dot(n) - o.dot(n)));
    v.position.copy(refl(C.clone())); v.up.set(0, 1, 0).applyMatrix4(rot).reflect(n); v.lookAt(refl(look)); v.coordinateSystem = cam.coordinateSystem; v.near = cam.near; v.far = far; v.fov = cam.fov; v.aspect = cam.aspect; v.updateProjectionMatrix(); v.updateMatrixWorld();
    const m = v.projectionMatrix.elements; plane.setFromNormalAndCoplanarPoint(n, b.copy(o).addScaledVector(n, -.02)).applyMatrix4(v.matrixWorldInverse); clip.set(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant); /* oblique near plane (Lengyel): nothing below the ground is drawn */
    q.set((Math.sign(clip.x) + m[8]) / m[0], (Math.sign(clip.y) + m[9]) / m[5], -1, (1 + m[10]) / m[14]); const gpu = (r as any).coordinateSystem === THREE.WebGPUCoordinateSystem; clip.multiplyScalar((gpu ? 1 : 2) / clip.dot(q)); m[2] = clip.x; m[6] = clip.y; m[10] = gpu ? clip.z : clip.z + 1; m[14] = clip.w; v.projectionMatrixInverse.copy(v.projectionMatrix).invert();
    const was = shadows.map(s => s.autoUpdate), oldT = r.getRenderTarget(), oldM = r.getMRT(); shadows.forEach(s => (s.autoUpdate = false)); const held = others.map(q => q.k.value); others.forEach(q => (q.k.value = 0)); this.s.k.value = 0; r.setMRT(null); r.setRenderTarget(t); const auto = r.autoClear; r.autoClear = true;
    try { r.render(scene, v); } finally { r.autoClear = auto; r.setRenderTarget(oldT); r.setMRT(oldM); shadows.forEach((s, i) => (s.autoUpdate = was[i])); others.forEach((q, i) => (q.k.value = held[i])); }
    this.s.k.value = strength; this.s.p.value.set(n.x, n.y, n.z, -o.dot(n)); this.s.m.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); this.s.set(t.texture);
  }
  dispose() { this.off(); this.rt.forEach(t => t.dispose()); }
}
export type Look = 'none' | 'natural' | 'golden' | 'film' | 'archive';
const L3 = 33, lum = (c: number[]) => c[0] * .2126 + c[1] * .7152 + c[2] * .0722, curve = (x: number, k: number) => x + (x * x * (3 - 2 * x) - x) * k;
/** Each look is a function on finished pixel colours (0..1). It is sampled into a 33-step colour cube, so every look costs one texture read. */
const LOOKS: Record<Look, (c: number[]) => number[]> = {
  none: c => c,
  natural: c => { const l = lum(c), s = 1.06 - .1 * l; return [0, 1, 2].map(i => curve(l + (c[i] - l) * s, .26) + [.016, .004, -.016][i] * l * (1 - l) * 4 + [-.004, 0, .008][i] * (1 - l) ** 4); },
  golden: c => { const l = lum(c); return [0, 1, 2].map(i => curve(l + (c[i] - l) * 1.1, .22) * [1.045, 1.0, .9][i] + [.02, .008, -.01][i] * l * (1 - l) * 4); },
  film: c => { const l = lum(c), t = l * l * (3 - 2 * l); return [0, 1, 2].map(i => { const x = curve(l + (c[i] - l) * .9, .38); return .028 + x * .935 + [-.022, .006, .022][i] * (1 - t) * .9 + [.026, .008, -.026][i] * t; }); },
  archive: c => { const l = curve(c[0] * .36 + c[1] * .52 + c[2] * .12, .3); return [.05 + l * .90, .038 + l * .845, .03 + l * .74].map((v, i) => v + (c[i] - lum(c)) * .1); },
};
export class Grade { tex: THREE.Data3DTexture; look: Look | '' = '';
  constructor() { const t = this.tex = new THREE.Data3DTexture(new Uint16Array(L3 ** 3 * 4), L3, L3, L3); t.format = THREE.RGBAFormat; t.type = THREE.HalfFloatType; t.minFilter = t.magFilter = THREE.LinearFilter; t.wrapS = t.wrapT = t.wrapR = THREE.ClampToEdgeWrapping; this.set('natural'); }
  get size() { return L3; }
  set(k: Look) { if (k === this.look) return; this.look = k; const f = LOOKS[k], d = this.tex.image.data as unknown as Uint16Array, H = THREE.DataUtils.toHalfFloat; for (let b = 0, i = 0; b < L3; b++) for (let g = 0; g < L3; g++) for (let r = 0; r < L3; r++, i += 4) { const q = f([r / (L3 - 1), g / (L3 - 1), b / (L3 - 1)]); for (let j = 0; j < 3; j++) d[i + j] = H(Math.min(1, Math.max(0, q[j]))); d[i + 3] = H(1); } this.tex.needsUpdate = true; }
}
/** Camera motion blur: each pixel is smeared along the path it took across the screen while a film camera's shutter would have been open. */
export class Blur { prev = uniform(new THREE.Matrix4()); cur = uniform(new THREE.Matrix4()); amount = uniform(0); near = uniform(0); private p = new THREE.Vector3(1e9, 0, 0); private vp = new THREE.Matrix4(); private last = new THREE.Matrix4();
  /** Call once a frame, after the camera has moved. A jump (search result, entering a building) is a cut, not a motion. */
  track(cam: THREE.PerspectiveCamera, strength: number, third: boolean, still: boolean, dt = .016) { cam.updateMatrixWorld(); const c = a.setFromMatrixPosition(cam.matrixWorld), cut = c.distanceTo(this.p) > 6; this.vp.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); this.prev.value.copy(cut || still ? this.vp : this.last); this.cur.value.copy(this.vp).invert(); this.last.copy(this.vp); this.p.copy(c); this.amount.value = still || cut ? 0 : strength * Math.min(1, .045 / dt); this.near.value = third ? 1 : 0; }
  node(col: any, depth: any, gpu: boolean) { return Fn(() => { const u = screenUV as any, d = depth.sample(u).r, clip = vec4(u.x.mul(2).sub(1), u.y.oneMinus().mul(2).sub(1), gpu ? d : d.mul(2).sub(1), 1), w = (this.cur as any).mul(clip).toVar(), q = (this.prev as any).mul(vec4(w.xyz.div(w.w), 1)).toVar(), pu = vec2(q.x.div(q.w).mul(.5).add(.5), q.y.div(q.w).mul(-.5).add(.5)), v = u.sub(pu).mul(this.amount).toVar(), l = v.length(), out = col.sample(u).toVar();
      v.mulAssign(float(.035).div(l.max(.035))); const dist = w.xyz.div(w.w).distance(cameraPosition); v.mulAssign(mix(float(1), dist.sub(4).div(4).clamp(0, 1), this.near));
      If(l.greaterThan(.0008), () => { const j = (interleavedGradientNoise as any)(screenCoordinate.xy).sub(.5), s = vec3(0).toVar(); for (let i = 0; i < 9; i++) s.addAssign(col.sample(u.add(v.mul(float((i - 4) / 9).add(j.div(9))))).rgb); out.assign(vec4(s.div(9), 1)); }); return out; })(); }
}
