import * as THREE from 'three/webgpu';
import { Fn, If, Loop, Break, uv, uniform, texture, texture3D, float, vec2, vec3, vec4, mix, clamp, max, exp, dot, normalize, fract, sin, positionWorld, screenCoordinate } from 'three/tsl';
const R = 6.36e6, BASE = 1500, TOP = 2900;
/**
 * Volumetric clouds. The layer is ray-marched into a dome map a strip at a time, and finished maps are cross-faded, so a full-quality march costs very little per frame.
 * The map stores light scattered toward the viewer (rgb) and how much sky shows through (a). The street, the reflections and the cloud shadows all read it.
 */
export class Clouds {
  rt: THREE.RenderTarget[]; w = 2; strip = 0; time = 0; fade = uniform(1); vol: THREE.Data3DTexture; quad: THREE.QuadMesh; ready = false; mark = '';
  sun = uniform(new THREE.Vector3(0, 1, 0)); col = uniform(new THREE.Color()); amb = uniform(new THREE.Color()); cover = uniform(.3); dense = uniform(1); drift = uniform(new THREE.Vector2()); steps = uniform(40, 'int'); on = uniform(1);
  private a = texture(new THREE.Texture()) as any; private b = texture(new THREE.Texture()) as any;
  constructor(noise: Uint8Array, public size: number, public strips: number) {
    this.rt = [0, 1, 2].map(() => new THREE.RenderTarget(size, size, { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter })); const v = this.vol = new THREE.Data3DTexture(noise as any, 64, 64, 64); v.format = THREE.RGFormat; v.minFilter = v.magFilter = THREE.LinearFilter; v.wrapS = v.wrapT = v.wrapR = THREE.RepeatWrapping; v.unpackAlignment = 1; v.needsUpdate = true; this.a.value = this.rt[0].texture; this.b.value = this.rt[1].texture;
    const m = new THREE.NodeMaterial(); m.depthTest = m.depthWrite = false; m.fragmentNode = this.march(); this.quad = new THREE.QuadMesh(m);
  }
  private march() {
    const N = (p: any) => texture3D(this.vol, p, 0) as any, ss = (a: any, b: any, x: any) => { const t = clamp(x.sub(a).div(b.sub(a)), 0, 1); return t.mul(t).mul(t.mul(-2).add(3)); };
    const dens = (p: any, h: any, fine: boolean): any => { const q = p.add(vec3(this.drift.x, 0, this.drift.y)), wx = N(vec3(q.x.div(21000), .37, q.z.div(21000))).r, cov = clamp(this.cover.add(wx.sub(.45).mul(.9).mul(this.cover.oneMinus().mul(1.2).min(1))), 0, 1), b = N(q.mul(vec3(1 / 4600, 1 / 3300, 1 / 4600))).r, prof = ss(float(0), float(.09), h).mul(ss(float(1), mix(float(.3), float(.75), cov), h)); let d: any = clamp(b.mul(prof.mul(.35).add(.65)).sub(cov.oneMinus().mul(.62).add(.14)).mul(3.1), 0, 1).mul(prof); if (fine) d = clamp(d.sub(N(q.div(930).add(vec3(0, h.mul(.2), 0))).g.mul(.36).mul(d.oneMinus())), 0, 1); return d; };
    return Fn(() => {
      const c = (uv() as any).sub(.5).div(.49), r2 = dot(c, c), out = vec4(0, 0, 0, 1).toVar();
      If(r2.lessThan(1.0), () => {
        const y = r2.oneMinus().div(r2.add(1)), D = vec3(c.x.mul(y.add(1)), y, c.y.mul(y.add(1))).toVar(), hit = (h: number) => y.mul(R).negate().add(y.mul(y).mul(R * R).add(2 * R * h + h * h).sqrt()), t0 = hit(BASE).toVar(), t1 = hit(TOP).toVar(), far = float(42000), span = t1.sub(t0).min(14000);
        If(t0.lessThan(far), () => {
          const n = float(this.steps), dt = span.div(n), t = t0.add(dt.mul(fract(sin(dot(screenCoordinate.xy as any, vec2(12.9898, 78.233))).mul(43758.5453)))).toVar(), mu = dot(D, this.sun), hg = (g: number) => float((1 - g * g) / 12.566).div(mu.mul(-2 * g).add(1 + g * g).pow(1.5)), ph = mix(hg(.72), hg(-.22), .42).mul(12.566), L = vec3(0).toVar(), T = float(1).toVar(), wt = float(0).toVar(), tw = float(0).toVar();
          Loop({ start: 0, end: this.steps, type: 'int', condition: '<' } as any, () => {
            const p = D.mul(t).toVar(), H = clamp(p.y.add(p.x.mul(p.x).add(p.z.mul(p.z)).div(2 * R)).sub(BASE).div(TOP - BASE), 0, 1).toVar(), d = dens(p, H, true).toVar();
            If(d.greaterThan(.004), () => {
              const od = float(0).toVar(), up = this.sun.y.max(.12); for (const s of [70, 210, 480, 950]) { const q = p.add(this.sun.mul(s)), hh = clamp(H.add(up.mul(s / (TOP - BASE))), 0, 1); od.addAssign(dens(q, hh, false).mul(s === 70 ? 70 : s * .56)); }
              const k = this.dense.mul(.021), sig = d.mul(k), tau = od.mul(k), direct = exp(tau.negate()).mul(.7).add(exp(tau.mul(-.22)).mul(.3)), powder = exp(d.mul(-7)).oneMinus().mul(.65).add(.35), S = this.col.mul(direct.mul(ph.mul(.55).add(.42)).mul(powder)).add(this.amb.mul(H.mul(.75).add(.42))), st = exp(sig.mul(dt).negate()); L.addAssign(S.mul(st.oneMinus()).mul(T)); tw.addAssign(t.mul(st.oneMinus()).mul(T)); wt.addAssign(st.oneMinus().mul(T)); T.mulAssign(st); });
            If(T.lessThan(.01), () => { Break(); }); t.addAssign(dt); });
          const haze = exp(tw.div(max(wt, .0001)).div(-17000)).mul(ss(float(0), float(.045), y)); out.assign(vec4(L.mul(haze), mix(float(1), T, haze))); });
      });
      return out; })() as any;
  }
  /** Look the clouds up along a direction. */
  at(d: any) { const D = normalize(d) as any, p = D.xz.div(max(D.y, 0).add(1)).mul(.49).add(.5); return mix(vec4(0, 0, 0, 1), mix(this.a.sample(p), this.b.sample(p), this.fade), this.on.mul(D.y.greaterThan(0).select(1, 0))) as any; }
  /** Share of direct sun reaching a point on the ground through the layer. */
  shade() { const s = this.sun, q = s.mul(float(BASE + 400).div(max(s.y, .08))).add(vec3((positionWorld as any).x, 0, (positionWorld as any).z)); return mix(float(1), this.at(q).a.mul(.78).add(.22), s.y.greaterThan(.06).select(1, 0)); }
  set(sun: THREE.Vector3, c: THREE.Color, amb: THREE.Color, cloud: number) { this.next = { s: sun.clone(), c: c.clone(), a: amb.clone(), k: cloud }; } next: any = null;
  /** Draw the next strip, or everything at once when force is set. */
  update(r: THREE.WebGPURenderer, dt: number, force: boolean) {
    if (!this.next) return; this.time += dt; const n = this.next, key = [n.s.x, n.s.y, n.k].map((v: number) => v.toFixed(3)).join(); if (force && this.ready && key === this.mark) return;
    const start = () => { this.strip = 0; this.sun.value.copy(n.s); this.col.value.copy(n.c); this.amb.value.copy(n.a); this.cover.value = Math.min(1, .2 + n.k * .72); this.dense.value = .8 + n.k * .8; this.drift.value.set(this.time * 9, this.time * 4); this.mark = key; };
    const go = (y: number, h: number) => { const t = this.rt[this.w]; t.scissorTest = true; t.scissor.set(0, y, this.size, h); const o = r.getRenderTarget(), m = r.getMRT(), ac = r.autoClear; r.setMRT(null); r.setRenderTarget(t); r.autoClear = false; this.quad.render(r); r.autoClear = ac; r.setRenderTarget(o); r.setMRT(m); };
    const swap = () => { const o = this.rt; this.rt = [o[1], o[2], o[0]]; this.a.value = this.rt[0].texture; this.b.value = this.rt[1].texture; };
    if (force || !this.ready) { start(); go(0, this.size); swap(); this.a.value = this.b.value; this.fade.value = 1; this.ready = true; this.strip = 0; return; }
    if (this.strip === 0) start(); const h = Math.ceil(this.size / this.strips); go(this.strip * h, Math.min(h, this.size - this.strip * h)); this.fade.value = Math.min(1, (this.strip + 1) / this.strips); if (++this.strip >= this.strips) { swap(); this.fade.value = 0; this.strip = 0; }
  }
  dispose() { this.rt.forEach(t => t.dispose()); this.vol.dispose(); (this.quad.material as THREE.Material).dispose(); }
}
