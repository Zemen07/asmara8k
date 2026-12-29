import { useEffect, useRef } from 'react';
import type { Engine, HudState } from '../engine/Engine';
/** The round corner map for phones: drawn from the streets and houses already in memory, so it needs no second graphics context and no download. A tap opens the full map. */
export function MiniMap({ e, hud, label, onExpand }: { e: Engine; hud: HudState | null; label: string; onExpand: () => void }) {
  const cv = useRef<HTMLCanvasElement>(null), last = useRef([1e9, 0, 0, 0, 0]);
  useEffect(() => {
    const c = cv.current; if (!c || !hud) return; const now = performance.now(), L = last.current, n = e.world.tiles.size + e.routePts.length; if (now - L[3] < 280 || (Math.hypot(hud.x - L[0], hud.z - L[1]) < .6 && Math.abs(hud.heading - L[2]) < 2 && L[4] === n)) return; last.current = [hud.x, hud.z, hud.heading, now, n];
    const S = 208, R = 150, k = S / 2 / R, x = c.getContext('2d')!; if (c.width !== S) c.width = c.height = S; x.setTransform(1, 0, 0, 1, 0, 0); x.fillStyle = '#14302b'; x.fillRect(0, 0, S, S); x.translate(S / 2, S / 2); x.rotate(-hud.heading / 57.29578); x.scale(k, k); x.translate(-hud.x, -hud.z); x.lineCap = x.lineJoin = 'round';
    x.strokeStyle = '#5e7f76'; for (const s of e.nav.e) { const p = s.pts; if (Math.min(Math.abs(p[0] - hud.x), Math.abs(p[p.length - 2] - hud.x)) > R * 2.4 || Math.min(Math.abs(p[1] - hud.z), Math.abs(p[p.length - 1] - hud.z)) > R * 2.4) continue; x.lineWidth = Math.max(2, s.w); x.beginPath(); for (let i = 0; i < p.length; i += 2) x.lineTo(p[i], p[i + 1]); x.stroke(); }
    x.fillStyle = '#d9e4d4'; for (const t of e.world.near(hud.x, hud.z, R * 1.1)) { x.beginPath(); for (const b of t.json.b) { const p = b.p; for (let i = 0; i < p.length; i += 2) { const a = p[i] / 100 + t.x, d = p[i + 1] / 100 + t.z; if (i) x.lineTo(a, d); else x.moveTo(a, d); } x.closePath(); } x.fill(); }
    if (e.routePts.length > 1) { x.strokeStyle = '#f2c230'; x.lineWidth = 6; x.beginPath(); for (const p of e.routePts) x.lineTo(p[0], p[1]); x.stroke(); }
    x.setTransform(1, 0, 0, 1, S / 2, S / 2); x.fillStyle = '#f2c230'; x.strokeStyle = '#0d1f1c'; x.lineWidth = 2; x.beginPath(); x.moveTo(0, -12); x.lineTo(9, 10); x.lineTo(0, 5); x.lineTo(-9, 10); x.closePath(); x.fill(); x.stroke();
  }, [e, hud]);
  return <div className="map mini"><canvas ref={cv} className="mapc" style={{ width: '100%', height: '100%' }} /><button className="mapopen" onClick={onExpand} aria-label={label} /></div>;
}
