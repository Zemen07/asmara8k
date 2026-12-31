/**
 * How a rider and bicycle move. The same rules drive the player and everybody else.
 * All power figures are simulation values worked out from the game ratings and the published body mass. They are not measurements of the real athletes.
 */
export const KEYS = ['acc', 'spr', 'end', 'pun', 'cli', 'tt', 'fla', 'rec', 'aer', 'cor', 'des', 'bre', 'tac', 'con', 'fat', 'fin', 'dra'] as const; export type Key = typeof KEYS[number]; export type Ratings = Record<Key, number>;
export interface Engine_ { mass: number; h: number; cda: number; cp: number; wp: number; p5: number; p60: number; curve: number[]; grip: number; r: Ratings }
const G = 9.81, RHO = 1.225 * .79 /* thin air at 2 325 m */; export const clamp = (v: number, a: number, b: number) => v < a ? a : v > b ? b : v, BIKE = 7.8;
/** Watts for 5 s, 15 s, 30 s, 1 min, 5 min, 20 min and 3 hours. */
export const DUR = [5, 15, 30, 60, 300, 1200, 10800];
export function body(r: Ratings, kg: number, cm: number): Engine_ {
  const w = [9.2 + .124 * r.acc, 7.6 + .092 * r.spr, 7.7 + .020 * r.spr + .020 * r.pun, 6.2 + .032 * r.pun, 4.15 + .0085 * r.pun + .0165 * r.cli, 3.55 + .0215 * r.cli + .0035 * r.fla], fl = 1 + (r.fla - 70) * .0012; const curve = w.map((q, i) => q * kg * fl * (i > 2 ? (62 / kg) ** .3 : 1)); curve.push(curve[5] * (.70 + .0017 * r.end));
  const cp = curve[5] * .955; return { mass: kg + BIKE, h: cm / 100, cda: (.0276 * (cm / 100) ** .725 * kg ** .425 + .1647) * (1.03 - (r.aer - 60) * .0016) * .80 + .015, cp, wp: Math.max(9000, (curve[4] - cp) * 300), p5: curve[0], p60: curve[3], curve, grip: .90 + r.cor * .0018, r };
}
export interface Body { v: number; W: number; /** short store for the last kick, 0..1 */ A: number; /** work done, kJ */ kj: number; p: number; stand: number; drop: number; cad: number; gear: number; crank: number; wheel: number; tired: number }
export const fresh = (e: Engine_): Body => ({ v: 0, W: e.wp, A: 1, kj: 0, p: 0, stand: 0, drop: 0, cad: 0, gear: 5, crank: Math.random() * 6, wheel: 0, tired: 0 });
/** Threshold falls slowly with the work already done; endurance and fatigue resistance decide how slowly. */
export const cpNow = (e: Engine_, b: Body, day = 1) => e.cp * day * (1 - Math.min(.32, b.kj / 1000 * (.034 - .00021 * e.r.end - .00006 * e.r.fat)));
/** What the legs can give at this moment. */
export const cap = (e: Engine_, b: Body, day = 1) => { const c = cpNow(e, b, day), f = clamp(b.W / (e.wp * .28), 0, 1), top = e.p60 + (e.p5 - e.p60) * b.A; return c * (.90 + .10 * f) + (top * day - c) * f; };
export const GEARS = [34 / 30, 34 / 27, 34 / 24, 34 / 21, 34 / 19, 34 / 17, 50 / 21, 50 / 19, 50 / 17, 50 / 15, 50 / 14, 50 / 13, 50 / 12, 50 / 11]; const ROLL = 2.105;
export interface Air { grade: number; /** 0 none .. 1 perfectly sheltered */ draft: number; wet: number; wind: number }
/** Forward force the road and air take away. */
export const resist = (e: Engine_, b: Body, a: Air, v = b.v) => { const cda = e.cda * (1 - .10 * b.drop + .10 * b.stand) * (1 - a.draft * (.40 + .0014 * (e.r.dra - 60))), va = v + a.wind; return .5 * RHO * cda * va * Math.abs(va) + e.mass * G * (.0042 + a.grade); };
/** Moves the speed on by dt with this much power and braking (m/s²). */
export function ride(e: Engine_, b: Body, want: number, brake: number, a: Air, dt: number, day = 1, manual = false) {
  const lim = cap(e, b, day), p = clamp(want, 0, lim), cp = cpNow(e, b, day); b.p += (p - b.p) * Math.min(1, dt * 7); if (want <= 0) b.p = 0; const F = Math.min(b.p * .975 / Math.max(b.v, 1.6), 260 + e.r.acc * 1.1) - resist(e, b, a); let v = b.v + F / e.mass * dt; const mu = 5.6 * (1 - a.wet * .35); if (brake > 0) v -= Math.min(mu, brake) * dt; b.v = v < .02 && (brake > 0 || want <= 0) ? Math.max(0, v) : Math.max(0, v);
  if (b.p > cp) b.W = Math.max(0, b.W - (b.p - cp) * dt); else { const full = 1 - b.W / e.wp; b.W = Math.min(e.wp, b.W + (cp - b.p) * (.75 + .0115 * e.r.rec) * Math.sqrt(full + .02) * dt); } const over = (b.p - e.p60) / Math.max(1, e.p5 - e.p60); b.A = over > 0 ? Math.max(0, b.A - over / (9 + e.r.spr * .09) * dt) : Math.min(1, b.A + dt / (75 - e.r.rec * .35) * clamp(1.4 - b.p / cp, .15, 1.2)); b.kj += b.p * dt / 1000; b.tired = 1 - b.W / e.wp;
  if (!manual) { const c = b.v / (GEARS[b.gear] * ROLL) * 60, hi = b.stand > .5 ? 118 : 104, lo = b.stand > .5 ? 74 : 82; if (c > hi && b.gear < GEARS.length - 1) b.gear++; else if (c < lo && b.gear > 0) b.gear--; } const raw = b.v / (GEARS[b.gear] * ROLL) * 60; b.cad = b.p > 5 ? clamp(raw, 28, 135) : 0; b.crank += (b.cad || 0) / 60 * 6.28318 * dt; b.wheel += b.v / .335 * dt; return b.p;
}
/** Power that holds a speed. */
export const hold = (e: Engine_, b: Body, a: Air, v: number) => Math.max(0, resist(e, b, a, v) * v / .975);
