/** Reads a position out of what people paste: "15.3425, 38.9364", 15°20'33"N 38°56'11"E, geo: links and OpenStreetMap / Google / Apple map links. */
export function parseCoords(q: string): { lat: number; lon: number } | null {
  let s = q.trim(); try { s = decodeURIComponent(s); } catch { /* keep as typed */ }
  const N = '(-?\\d{1,3}(?:\\.\\d+)?)', fin = (a: string | number, b: string | number) => { let lat = +a, lon = +b; if (lat > 38 && lat < 40 && lon > 14 && lon < 17) [lat, lon] = [lon, lat]; return Math.abs(lat) <= 90 && Math.abs(lon) <= 180 ? { lat, lon } : null; };
  const pin = new RegExp(`mlat=${N}.*?mlon=${N}`).exec(s) || new RegExp(`!3d${N}!4d${N}`).exec(s) || new RegExp(`[?&](?:q|ll|query|destination)=${N},\\s*\\+?${N}`).exec(s); if (pin) return fin(pin[1], pin[2]);
  const at = new RegExp(`map=[\\d.]+/${N}/${N}`).exec(s) || new RegExp(`@${N},${N}`).exec(s) || new RegExp(`^geo:${N},${N}`).exec(s); if (at) return fin(at[1], at[2]);
  if (/^https?:/i.test(s)) return null;
  const d = [...s.matchAll(/(\d{1,3})\s*[°º]\s*(\d{1,2}(?:\.\d+)?)\s*['′’]\s*(?:(\d{1,2}(?:\.\d+)?)\s*(?:"|″|”|''))?\s*([NSEW])?/gi)]; if (d.length === 2) { const v = d.map(m => (+m[1] + +m[2] / 60 + +(m[3] || 0) / 3600) * (/[SW]/i.test(m[4] || '') ? -1 : 1)); return /[EW]/i.test(d[0][4] || '') ? fin(v[1], v[0]) : fin(v[0], v[1]); }
  const m = new RegExp(`^${N}\\s*°?\\s*N?\\s*[,;\\s]\\s*${N}\\s*°?\\s*E?$`, 'i').exec(s); return m && (m[1] + m[2]).includes('.') ? fin(m[1], m[2]) : null;
}
