import { inPark, medaOpen } from './places'; import { bahtiGround, bahtiOpen, repave } from './bahti'; import { footing } from './footing'; import { hollow, sunk } from './grandmosque'; import { fetchBin } from './geo'; import { cloudNoise } from './noise';
import { parse, groundMesh, building, Buf, cellOf, cut, softGround, type GenOut, type Ctx, type Mesh } from './worldgen';
type Tile = ReturnType<typeof parse>; const cache = new Map<string, Tile>(); let cfg: { base: string; T: number; named: Record<number, [number, number, number, number][]>; generic: number; skip: string[]; cafe: number[] };
let skip = new Set<string>(), cafe = new Set<number>();
const packs = new Map<string, Promise<ArrayBuffer>>();
const pack = (o: GenOut) => ({ city: o.city.out(), glass: o.glass.out(), sign: o.sign.out() }), bufs = (m: Mesh | undefined): ArrayBuffer[] => m ? [m.pos.buffer, m.nrm.buffer, m.col.buffer, m.uv.buffer, m.idx.buffer, ...(m.win ? [m.win.buffer] : [])] as ArrayBuffer[] : [];
async function load(key: string) {
  const [x, z] = key.split('_').map(Number), pk = `${Math.floor(x / 2)}_${Math.floor(z / 2)}`; let q = packs.get(pk);
  if (!q) { q = fetchBin(`${cfg.base}world/p/${pk}.bin`); packs.set(pk, q); q.catch(() => packs.delete(pk)); if (packs.size > 12) packs.delete(packs.keys().next().value!); }
  const P = await q, n = new Uint32Array(P, 0, 1)[0], h = JSON.parse(new TextDecoder().decode(new Uint8Array(P, 4, n)))[key]; let b = P.slice(4 + n + h[0], 4 + n + h[0] + h[1]); const u = new Uint8Array(b, 0, 2);
  if (u[0] === 0x1f && u[1] === 0x8b) b = await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return parse(b);
}
const paved = (x: number, z: number) => bahtiGround(x, z) > .3 || medaOpen(x, z);
/** Corrections to the mapped ground that photographs and the satellite image call for: asphalt at Bahti Meskerem and Meda Eritrea. */
function adapt(t: Tile, c: Ctx) {
  if (c.ox === 0 && (c.oz === -160 || c.oz === -320)) { hollow(t, c.ox, c.oz); t.json.t = t.json.t.filter(q => !sunk(q[0] + c.ox, q[1] + c.oz)); }
  if (c.ox > 300 && c.ox < 640 && Math.abs(c.oz) < 200) { repave(t, c.ox, c.oz, (x, z) => bahtiGround(x, z) > .3, [2, 3], 0); t.json.t = t.json.t.filter(q => !bahtiOpen(q[0] + c.ox, q[1] + c.oz)); }
  if (Math.abs(c.ox + 80) < 90 && c.oz < -300 && c.oz > -500) { for (let i = 0; i < t.kind.length; i++) if (t.kind[i] && t.kind[i] !== 7 && medaOpen(c.ox + t.pos[i * 3] / 100, c.oz + t.pos[i * 3 + 2] / 100)) t.pos[i * 3 + 1] -= 15; repave(t, c.ox, c.oz, medaOpen, [1, 2, 3, 4, 5, 6], 0); }
}
/** City Park is watered: greener than the dry grass elsewhere. The shade of green is estimated. */
const lawn = (m: Mesh, c: Ctx) => { if (c.ox === -800 && c.oz === 0) for (let i = 0; i < m.pos.length / 3; i++) if (Math.round(m.col[i * 4 + 3] / 8) === 12 && inPark(c.ox + m.pos[i * 3], c.oz + m.pos[i * 3 + 2])) { m.col[i * 4] = 178; m.col[i * 4 + 1] = 240; m.col[i * 4 + 2] = 132; } return m; };
export async function handle(d: any): Promise<[any, ArrayBuffer[]]> {
  if (d.t === 'init') { cfg = d.cfg; skip = new Set(cfg.skip); cafe = new Set(cfg.cafe); return [{ id: d.id }, []]; }
  if (d.t === 'noise') { const n = cloudNoise(); return [{ id: d.id, n }, [n.buffer as ArrayBuffer]]; }
  if (d.t === 'drop') { cache.delete(d.key); return [{ id: d.id }, []]; }
  const [tx, tz] = d.key.split('_').map(Number), ctx: Ctx = { ox: tx * cfg.T, oz: tz * cfg.T, named: cfg.named, generic: cfg.generic, cafe }, props: number[] = [], gen = (q: number, det: boolean) => { const o: GenOut = { city: new Buf(true), glass: new Buf(), sign: new Buf(), props }; for (const b of cache.get(d.key)!.json.b) if (cellOf(b, cfg.T) === q && !(b.o && skip.has(b.o.split('@')[0])) && !cut(b, ctx.ox, ctx.oz)) building(b, det, o, ctx); return pack(o); };
  if (d.t === 'load') { const t = await load(d.key); cache.set(d.key, t); adapt(t, ctx); const ground = lawn(groundMesh(t), ctx), far = [0, 1, 2, 3].map(q => gen(q, false).city), soft = softGround(ground, t.json, cfg.T), _ = soft && soft.k.forEach((v, i) => { if (v && paved(ctx.ox + i % cfg.T + .5, ctx.oz + Math.floor(i / cfg.T) + .5)) soft.k[i] = 0; }), foot = footing(ground, t.json, cfg.T, ctx.ox, ctx.oz, b => cut(b, ctx.ox, ctx.oz) || !!b.o?.startsWith('w278139357@')); t.idx = new Uint32Array(0); t.pos = new Int16Array(0); return [{ id: d.id, ground, far, json: t.json, props, gk: soft?.k, gy: soft?.y, foot }, [foot.buffer as ArrayBuffer, ...(soft ? [soft.k.buffer, soft.y.buffer] as ArrayBuffer[] : []), ...bufs(ground), ...far.flatMap(bufs)]]; }
  if (!cache.has(d.key)) cache.set(d.key, await load(d.key)); const m = gen(d.q, true); return [{ id: d.id, ...m }, [...bufs(m.city), ...bufs(m.glass), ...bufs(m.sign)]];
}
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) self.onmessage = async e => { try { const [r, t] = await handle(e.data); (self as any).postMessage(r, t); } catch (err) { (self as any).postMessage({ id: e.data.id, error: String(err) }); } };
declare const WorkerGlobalScope: any;
