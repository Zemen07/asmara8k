/** Geography shared by the 3D world, the map and the search index. x = east, y = up, z = south, metres from Cinema Impero. */
export interface Manifest { lon0: number; lat0: number; mx: number; my: number; tile: number; radius: number; base: number; height: { n: number; step: number; origin: number }; tiles: [number, number][]; sat: { half: number } }
export class Geo {
  h!: Int16Array;
  constructor(public m: Manifest, buf: ArrayBuffer) { this.h = new Int16Array(buf); }
  toLL(x: number, z: number): [number, number] { return [this.m.lon0 + x / this.m.mx, this.m.lat0 - z / this.m.my]; }
  toXZ(lon: number, lat: number): [number, number] { return [(lon - this.m.lon0) * this.m.mx, (this.m.lat0 - lat) * this.m.my]; }
  /** Terrain height (m, relative to Impero) – bilinear, identical to the ground mesh. */
  over: ((x: number, z: number) => number | undefined) | null = null;
  ht(x: number, z: number) { return this.over?.(x, z) ?? this.raw(x, z); }
  raw(x: number, z: number) {
    const { n, step, origin } = this.m.height; let u = Math.min(Math.max((x - origin) / step, 0), n - 1.001), v = Math.min(Math.max((z - origin) / step, 0), n - 1.001);
    const i = u | 0, j = v | 0; u -= i; v -= j; const h = this.h, k = j * n + i;
    return (h[k] * (1 - u) * (1 - v) + h[k + 1] * u * (1 - v) + h[k + n] * (1 - u) * v + h[k + n + 1] * u * v) / 100;
  }
}
export const asset = (p: string) => new URL(p, document.baseURI).href;

/** Binary assets. Hosts that only serve web file types get the VITE_PACKED build, where each binary is a JSON file holding base64. */
export const PACKED = !!(import.meta as any).env?.VITE_PACKED;
const early = new Map<string, Promise<ArrayBuffer>>();
/** Start downloads before they are needed, so that they run side by side instead of one after another. */
export const prefetch = (paths: string[]) => { for (const p of paths) { const u = asset(p); if (!early.has(u)) { const q = load(u); q.catch(() => {}); early.set(u, q); } } };
export function fetchBin(url: string): Promise<ArrayBuffer> { const q = early.get(url); if (q) { early.delete(url); return q; } return load(url); }
async function load(url: string): Promise<ArrayBuffer> { const r = await fetch(PACKED && /\.(bin|glb|ktx2)$/.test(url) ? url + '.json' : url); if (!r.ok) throw new Error(`${url} ${r.status}`); if (!r.url.endsWith('.json') || !PACKED || !/\.(bin|glb|ktx2)$/.test(url)) return r.arrayBuffer(); const b = (await r.json()).base64 as string, F = (Uint8Array as any).fromBase64; if (F) return F.call(Uint8Array, b).buffer; const s = atob(b), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u.buffer; }
