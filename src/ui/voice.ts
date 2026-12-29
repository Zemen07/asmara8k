import type { Speech } from '../engine/residents';
/** Spoken replies. Every sentence goes only to a voice made for its language: with a wrong one Tigrinya comes out as noise, so then the English meaning is spoken instead. */
const wait = (ms: number) => new Promise<null>(r => setTimeout(() => r(null), ms)), S = () => window.speechSynthesis as SpeechSynthesis | undefined;
let host: any, hostP: Promise<any> | null = null; const hosted = () => (hostP ??= (async () => { const c = (window as any).claude; if (!c?.use) return null; try { host = await Promise.race([c.use('tts'), wait(3000)]); } catch { host = null; } return host; })());
let list: SpeechSynthesisVoice[] = []; const voices = async () => { const s = S(); if (!s) return []; list = s.getVoices(); for (let i = 0; i < 8 && !list.length; i++) { await wait(120); list = s.getVoices(); } return list; };
const F = /female|woman|samantha|karen|moira|tessa|fiona|victoria|allison|ava|susan|zira|aria|jenny|sonia|libby|hazel|serena|kate|nicky|catherine|google us english/i, M = /\bmale|\bman\b|daniel|alex|fred|aaron|arthur|oliver|tom|rishi|gordon|lee|david|mark|guy|ryan|george|james|uk english male/i, ODD = /bells|boing|bubbles|cellos|whisper|zarvox|trinoids|albert|bad news|good news|jester|organ|superstar|wobble|eddy|flo|grandma|grandpa|reed|rocko|sandy|shelley|espeak|ralph|junior|kathy|bahh/i;
const fine = (v: SpeechSynthesisVoice) => (ODD.test(v.name) ? -5 : 0) + (/natural|neural|premium|enhanced|siri/i.test(v.name) ? 3 : 0) + (/google|microsoft/i.test(v.name) ? 1 : 0);
export interface Who { f: boolean; age: number; pid: number }
/** Phones only allow speech after a touch; an empty sentence at the first touch opens the way. */
export const unlock = () => { const f = () => { const s = S(); if (s) try { const u = new SpeechSynthesisUtterance(' '); u.volume = 0; s.speak(u); } catch { /* no voice here */ } void hosted(); }; window.addEventListener('pointerup', f, { once: true }); window.addEventListener('keydown', f, { once: true }); };
let turn = 0;
export const hush = () => { turn++; try { S()?.cancel(); } catch { /* */ } try { host?.stop?.(); } catch { /* */ } };
/** What can be said aloud: the line itself when a voice for it exists, else its English meaning, else nothing. */
export async function aloud(text: string, en: string, l: Speech): Promise<{ text: string; l: Speech } | null> { const has = (await voices()).some(v => v.lang.toLowerCase().startsWith(l)), h = await hosted(); if (l === 'en' || has || (l === 'ar' && h)) return { text, l }; return en ? { text: en, l: 'en' } : null; }
/** Resolves 'en' when the meaning was spoken in place of the line, 'none' when nothing could be. */
export async function speak(text: string, en: string, l: Speech, p: Who, on: (talking: boolean, seconds: number) => void): Promise<'ok' | 'en' | 'none'> {
  hush(); const me = turn, a = await aloud(text, en, l); if (me !== turn) return 'ok'; if (!a) return 'none'; const kind = a.l === l ? 'ok' : 'en', secs = a.text.length * .068 + .4, start = () => { if (me === turn) on(true, secs); }, stop = () => { if (me === turn) on(false, 0); };
  if (host) try { start(); await host.speak(a.text, { voice: p.f ? 'airy' : 'rounded', rate: p.age > 60 ? .97 : 1.05 }); stop(); return kind; } catch (x: any) { stop(); if (me !== turn || !['not_granted', 'rate_limited', 'busy', 'unavailable', 'failed'].includes(x?.code)) return kind; }
  const s = S(), V = list.filter(v => v.lang.toLowerCase().startsWith(a.l)).sort((x, y) => fine(y) - fine(x)); if (!s) return 'none'; const same = V.filter(v => (p.f ? F.test(v.name) : M.test(v.name) && !F.test(v.name)) && fine(v) >= 0), pick = same.length ? same[p.pid % Math.min(3, same.length)] : V[0]; if (!pick && a.l !== 'en') return 'none';
  const u = new SpeechSynthesisUtterance(a.text); if (pick) { u.voice = pick; u.lang = pick.lang; } else u.lang = 'en-US'; u.rate = p.age > 60 ? .95 : 1.02; u.pitch = (same.length ? 1 : p.f ? 1.12 : .82) + ((p.pid * 37) % 9 - 4) * .012 - (p.age > 60 ? .06 : 0); return new Promise(r => { u.onstart = start; u.onend = () => { stop(); r(kind); }; u.onerror = () => { stop(); r(me === turn ? 'none' : kind); }; s.speak(u); });
}
