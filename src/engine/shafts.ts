import * as THREE from 'three/webgpu';
import { Fn, If, Loop, uv, uniform, texture, float, vec2, vec3, vec4, mix, max, min, exp, dot, sin, select, getViewPosition, passTexture, interleavedGradientNoise, screenCoordinate, texture3D, time } from 'three/tsl';
import { U, LAMP_COL, lampAir } from './materials';
const quad = new THREE.QuadMesh(new THREE.NodeMaterial()), size = new THREE.Vector2();
/**
 * Volumetric light. Marches each view ray through the air at half resolution and adds the light scattered toward the eye:
 * sunlight where the shadow maps say the sun reaches (so buildings and palms cut shafts), the haze round street lamps, and the projector beam in the cinema.
 */
export class Shafts extends (THREE as any).Node {
  static get type() { return 'Shafts'; }
  [k: string]: any;
  constructor(depth: any, cam: THREE.PerspectiveCamera, lights: () => any[], steps: number, public amount: any, public vol: THREE.Data3DTexture) {
    super('vec4'); this.depthNode = depth; this.cam = cam; this.lights = lights; this.steps = steps; this.scale = .5; this.updateBeforeType = 'frame';
    this.rt = new THREE.RenderTarget(1, 1, { depthBuffer: false, type: THREE.HalfFloatType }); this.rt.texture.name = 'Shafts'; this.mat = new THREE.NodeMaterial(); this.mat.name = 'Shafts'; this.mat.depthTest = this.mat.depthWrite = false; this.tn = (passTexture as any)(this, this.rt.texture); this.pi = uniform(cam.projectionMatrixInverse); this.mw = uniform(cam.matrixWorld); this.cp = uniform(new THREE.Vector3());
  }
  setSize(w: number, h: number) { const k = Math.min(this.scale, 960 / w); this.rt.setSize(Math.max(1, Math.round(w * k)), Math.max(1, Math.round(h * k))); }
  updateBefore(f: any) { const r = f.renderer as THREE.WebGPURenderer; r.getDrawingBufferSize(size); this.setSize(size.x, size.y); this.cp.value.setFromMatrixPosition(this.cam.matrixWorld); const o = r.getRenderTarget(), m = r.getMRT(), tm = r.toneMapping, ac = r.autoClear; r.setMRT(null); r.toneMapping = THREE.NoToneMapping; r.autoClear = true; quad.material = this.mat; r.setRenderTarget(this.rt); quad.render(r); r.setRenderTarget(o); r.setMRT(m); r.toneMapping = tm; r.autoClear = ac; }
  setup(b: any) {
    const u = uv() as any;
    const sunAt = (P: any): any => { const L = this.lights().filter((l: any) => l.shadow?.map?.depthTexture); let v: any = float(1); // beyond the last cascade the air counts as lit
      for (let i = L.length - 1; i >= 0; i--) { const s = L[i].shadow, q = (uniform(s.matrix) as any).mul(vec4(P, 1)), c = vec3(q.x, q.y.oneMinus(), q.z), ins = c.x.greaterThan(.01).and(c.x.lessThan(.99)).and(c.y.greaterThan(.01)).and(c.y.lessThan(.99)).and(c.z.lessThan(1)); v = select(ins, (texture(s.map.depthTexture, c.xy) as any).compare(c.z).level(0).r, v); } return v; };
    this.mat.fragmentNode = Fn(() => {
      const d = (this.depthNode as any).sample(u).r, vp = (getViewPosition as any)(u, d, this.pi), wp = this.mw.mul(vec4(vp, 1)).xyz, ray = wp.sub(this.cp).toVar(), len = ray.length(), D = ray.div(max(len, .001)).toVar(), reach = mix(float(150), float(46), U.beam.greaterThan(0).select(1, 0)), Lm = min(len, reach).toVar(), n = this.steps, acc = vec3(0).toVar(), T = float(1).toVar(), j = (interleavedGradientNoise as any)(screenCoordinate.xy), mu = dot(D, U.sunDir as any), g = .62, ph = float((1 - g * g) / 12.566).div((mu as any).mul(-2 * g).add(1 + g * g).pow(1.5)).add(.02), out = vec4(0, 0, 0, 1).toVar(), sig = U.fogD.mul(2.6).add(.0004).add(U.rain.mul(.0008)), up = max((U.sunDir as any).y, 0), low = up.div(.4).oneMinus().clamp(0, 1).mul(1.3).add(1);
      Loop({ start: 0, end: n, type: 'int', condition: '<' } as any, ({ i }: any) => {
        const a = float(i).add(j).div(n), t = a.mul(a).mul(Lm).toVar(), dt = a.mul(2).div(n).mul(Lm), P = this.cp.add(D.mul(t)).toVar(), e = exp(t.mul(sig).negate());
        If(U.beam.greaterThan(0), () => { const k = float(-4.2).sub(P.z).div(34), hw = k.mul(6.7), hh = k.mul(2.82), x = P.x.add(4.85).div(max(hw, .02)), y = P.y.sub(U.beamY).sub(mix(float(7.4), float(3.06), k)).div(max(hh, .02)); If(k.greaterThan(.015).and(k.lessThan(.985)).and(x.abs().lessThan(1)).and(y.abs().lessThan(1)), () => { const s = sin(x.mul(9.7).add(sin(y.mul(6.1)).mul(2))).mul(sin(y.mul(13).add(x.mul(4.3)))).mul(.4).add(.75); acc.addAssign(vec3(.72, .82, 1).mul(s).mul(dt).mul(.05).mul(U.beam).div(k.mul(1.6).add(.25))); }); })
          .Else(() => { const m = float(0).toVar(); If(U.mist.greaterThan(.01), () => { /* fog: banks drifting along the ground, thinner with height */ const w = vec3(time.mul(.9), time.mul(-.12), time.mul(.5)), b = (texture3D(this.vol, P.add(w).div(vec3(96, 38, 96)), 0) as any).r, s = (texture3D(this.vol, P.add(w.mul(1.7)).div(vec3(27, 15, 27)), 0) as any).g; m.assign(b.sub(s.mul(.3)).sub(.18).mul(2.6).clamp(0, 1.4).mul(exp(P.y.sub(this.cp.y).max(-8).div(-17))).mul(U.mist).mul(.024)); }); const st = exp(m.mul(dt).negate()), lit = (U.fogC as any).mul(.95).add((U.sunC as any).mul(sunAt(P)).mul(ph).mul(.8)).add(LAMP_COL.mul(lampAir(P)).mul(.9)); acc.addAssign(lit.mul(st.oneMinus()).mul(T)); T.mulAssign(st); If(up.greaterThan(.01), () => { acc.addAssign((U.sunC as any).mul(sunAt(P)).mul(ph).mul(sig).mul(low).mul(dt).mul(e)); }); If(U.night.greaterThan(.05), () => { acc.addAssign(LAMP_COL.mul(lampAir(P)).mul(dt).mul(e).mul(U.rain.mul(.4).add(1)).mul(.022)); }); }); });
      out.assign(vec4(acc.min(4), T)); return out; })();
    this.mat.needsUpdate = true; b.getNodeProperties(this).textureNode = this.tn; const px = vec2(1).div((this.tn as any).size() as any); let s: any = vec4(0); // small tent blur hides the per-pixel jitter
    for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) s = s.add((this.tn as any).sample(u.add(px.mul(vec2(x * 1.5, y * 1.5)))).mul((2 - Math.abs(x)) * (2 - Math.abs(y)) / 16)); return vec4(s.rgb.mul(this.amount), mix(float(1), s.a, this.amount));
  }
  dispose() { super.dispose(); this.rt.dispose(); this.mat.dispose(); }
}
