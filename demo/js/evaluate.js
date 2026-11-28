// Fair-comparison harness shared by the demo (batch button) and tools/eval.mjs.
// Both controllers get the same command stream and the same speed targets; each trial starts from a
// random DB frame of the walk/run clips with a random lead-in, so the gait phase at the command differs.

export const SCENARIOS = [
  { name: '180° 반전 (달리기)', segs: [[2.5, 0, 2], [4.5, 180, 2]] },
  { name: '90° 좌·우 (걷기)', segs: [[2.5, 0, 1], [3.5, 90, 1], [3.5, 0, 1], [3.5, -90, 1]] },
  { name: '지그재그 ±60° (달리기)', segs: [[2.5, 0, 2], [2, 60, 2], [2, -60, 2], [2, 60, 2], [2, -60, 2]] },
  { name: '정지 ↔ 출발', segs: [[2.5, 0, 2], [3, null, 0], [3, 0, 2], [3, null, 0], [3.5, 135, 1]] },
];
// command -> desired speed (m/s) for [idle, walk, run]
export const TARGETS = { fair: [0, 1.1, 2.5], orig: [0, 2.0, 5.0] };
import { trajPos } from './mmctl.js';
const DT = 1 / 30, DEG = 180 / Math.PI;
const VEL_HL = 0.2, HZ = [10, 20, 30];
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };

export function mulberry32(seed) {
  return function () { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
// random starts: frame inside walk1/run1 (+mirrors) away from clip ends, lead-in jitter in seconds
export function randomStarts(A, n, seed = 1) {
  const rnd = mulberry32(seed), clips = [0, 1, 2, 3], out = [];
  for (let i = 0; i < n; i++) {
    const c = clips[Math.floor(rnd() * clips.length)], s = A.starts[c] + 60, e = A.stops[c] - 400;
    out.push({ g: s + Math.floor(rnd() * (e - s)), lead: (rnd() - 0.5) * 1.5 });
  }
  return out;
}

// agent adapters: {reset(g), step(cmd), yaw(), vel() -> [vx, vy]}
export function mmAgent(mm, targets) {
  return {
    reset: (g) => mm.reset(g),
    step: (cmd) => { const s = targets[cmd.gait]; mm.step(cmd.dir && s > 0 ? [cmd.dir[0] * s, cmd.dir[1] * s, 0] : [0, 0, 0], [0, 0, 0]); },
    yaw: () => mm.rootYaw, vel: () => [mm.rootVel[0], mm.rootVel[1]], pos: () => mm.rootPos,
  };
}
export function mfAgent(mf) {
  return { reset: (g) => mf.reset(g), step: (cmd) => mf.step(cmd.dir, cmd.gait), yaw: () => mf.rootYaw, vel: () => mf.velWorld, pos: () => mf.rootPos };
}

// one trial of one scenario -> per-segment metrics (all measured against the common TARGETS.fair speeds)
export function runTrial(agent, scen, start) {
  agent.reset(start.g);
  const y0 = agent.yaw();
  let t0 = 0, prevYaw = y0, prevGait = null; const segs = [];
  scen.segs.forEach(([d, rel, gait], k) => {
    const dur = k === 0 ? d + start.lead : d;
    const yaw = rel === null ? prevYaw : y0 + rel / DEG;
    const turn = rel !== null && Math.abs(wrap(yaw - prevYaw)) > 20 / DEG;
    const kind = turn ? 'heading' : (prevGait !== null && gait === 0 && prevGait !== 0) ? 'stop' : (prevGait === 0 && gait !== 0) ? 'start' : null;
    segs.push({ t0, t1: t0 + dur, yaw, gait, dirOn: rel !== null, kind });
    t0 += dur; prevYaw = yaw; prevGait = gait;
  });
  const res = segs.map((s) => ({ kind: s.kind, gait: s.gait, resp: null, moveResp: null, hErr: [], mErr: [], sErr: [], tErr: [] }));
  const track = [];   // per step: segment, position, desired 1-s trajectory (MM's spring, common to both methods)
  const steps = Math.round(t0 / DT);
  let dirYaw = y0;
  for (let i = 0; i < steps; i++) {
    const t = i * DT, si = segs.findIndex((q) => t >= q.t0 && t < q.t1); if (si < 0) break;
    const s = segs[si], r = res[si];
    if (s.dirOn) dirYaw = s.yaw;
    agent.step({ gait: s.gait, dir: s.gait > 0 || s.dirOn ? [Math.cos(dirYaw), Math.sin(dirYaw)] : null });
    const yaw = agent.yaw(), v = agent.vel(), spd = Math.hypot(v[0], v[1]), tt = t + DT - s.t0;
    if (agent.pos) {
      const p = agent.pos(), ds = TARGETS.fair[s.gait], dv = [Math.cos(dirYaw) * ds, Math.sin(dirYaw) * ds, 0];
      track.push({ si, p: [p[0], p[1]], want: HZ.map((h) => trajPos([p[0], p[1], 0], [v[0], v[1], 0], [0, 0, 0], dv, VEL_HL, h * DT)[0]) });
    }
    const he = Math.abs(wrap(dirYaw - yaw)), me = spd > 0.3 ? Math.abs(wrap(dirYaw - Math.atan2(v[1], v[0]))) : null;
    if (s.kind === 'heading') {
      if (r.resp === null && he < 10 / DEG) r.resp = tt;
      if (r.moveResp === null && me !== null && me < 20 / DEG) r.moveResp = tt;
    } else if (s.kind === 'stop' && r.resp === null && spd < 0.3) r.resp = tt;
    else if (s.kind === 'start' && r.resp === null && spd > 0.8) r.resp = tt;
    if (s.t1 - (t + DT) < 1.0) {                       // steady state: last 1 s of the segment
      r.hErr.push(he * DEG); r.sErr.push(Math.abs(spd - TARGETS.fair[s.gait]));
      if (s.gait > 0 && me !== null) r.mErr.push(me * DEG);
    }
  }
  // trajectory tracking: where MM's desired trajectory said we should be after 10/20/30 frames vs where we are
  for (let i = 0; i + 30 < track.length; i++) {
    if (track[i + 30].si !== track[i].si) continue;            // command constant over the next second only
    let e = 0; HZ.forEach((h, k) => { const w = track[i].want[k], q = track[i + h].p; e += Math.hypot(w[0] - q[0], w[1] - q[1]); });
    res[track[i].si].tErr.push(e / HZ.length);
  }
  return res;
}

const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN;
const std = (a) => { if (a.length < 2) return 0; const m = mean(a); return Math.sqrt(a.reduce((x, y) => x + (y - m) * (y - m), 0) / (a.length - 1)); };
function stat(vals, total) { return { mean: mean(vals), std: std(vals), n: vals.length, total, success: total ? vals.length / total : NaN }; }

// aggregate many trials of one scenario
export function summarize(trials) {
  const pick = (kind, key) => { const v = [], all = []; trials.forEach((tr) => tr.forEach((s) => { if (s.kind === kind) { all.push(s); if (s[key] !== null) v.push(s[key]); } })); return stat(v, all.length); };
  const steady = (key) => { const v = []; trials.forEach((tr) => tr.forEach((s) => { if (s[key].length) v.push(mean(s[key])); })); return stat(v, v.length); };
  return {
    heading: pick('heading', 'resp'), move: pick('heading', 'moveResp'), stop: pick('stop', 'resp'), start: pick('start', 'resp'),
    hErr: steady('hErr'), mErr: steady('mErr'), sErr: steady('sErr'), tErr: steady('tErr'),
  };
}

export function fmt(st, digits = 2, unit = '') {
  if (!st || !st.total) return '—';
  const s = isFinite(st.mean) ? `${st.mean.toFixed(digits)}±${st.std.toFixed(digits)}${unit}` : '—';
  return st.success < 1 ? `${s} (${Math.round(st.success * 100)}%)` : s;
}
