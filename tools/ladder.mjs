// MF -> MM ladder evaluation: each rung of demo/js/ladder.js over N random starts x 4 scenarios.
// Reports task metrics, similarity to MM under identical commands, and jump rate / inertialization load.
// Usage: node tools/ladder.mjs [N=20] [seed=1] [sweep]   ("sweep" = lambda_pose sweep for the V+pose rung)
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), D = path.join(ROOT, 'demo/data');
const { MMController } = await import(path.join(ROOT, 'demo/js/mmctl.js'));
const { MFController } = await import(path.join(ROOT, 'demo/js/mfctl.js'));
const L = await import(path.join(ROOT, 'demo/js/ladder.js'));
const E = await import(path.join(ROOT, 'demo/js/evaluate.js'));
const N = +(process.argv[2] || 20), SEED = +(process.argv[3] || 1), SWEEP = process.argv[4] === 'sweep';
const ONLY = process.argv[4] && process.argv[4].startsWith('only=') ? process.argv[4].slice(5).split(',') : null;
const rd = (f) => fs.readFileSync(path.join(D, f)), ab = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const mmMeta = JSON.parse(rd('mm.json')), mfMeta = JSON.parse(rd('mf.json')), mmBin = ab(rd('mm.bin'));
const A = {}; for (const [n, h] of Object.entries(mmMeta.arrays)) { const TA = h.dtype === 'int32' ? Int32Array : Float32Array; A[n] = new TA(mmBin, h.offset, h.shape.reduce((a, b) => a * b, 1)); }
const vdef = mfMeta.variants.find((v) => v.name === mfMeta.default_variant);
const mf = new MFController(mmMeta, A, mfMeta, ab(rd('mf.bin')), ab(rd(vdef.file)));
const mm = new MMController(mmMeta, A), mmA = E.mmAgent(mm, E.TARGETS.fair);
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };
const starts = E.randomStarts(A, N, SEED);

function commands(sc, st, y0) {
  let t0 = 0, prevYaw = y0; const segs = [];
  sc.segs.forEach(([d, rel, gait], k) => { const yaw = rel === null ? prevYaw : y0 + rel * Math.PI / 180; segs.push({ t0, t1: t0 + (k ? d : d + st.lead), yaw, gait, on: rel !== null }); t0 = segs.at(-1).t1; prevYaw = yaw; });
  const out = []; let dirYaw = y0;
  for (let i = 0; i / 30 < t0; i++) { const t = i / 30, s = segs.find((q) => t >= q.t0 && t < q.t1); if (!s) break; if (s.on) dirYaw = s.yaw; out.push({ gait: s.gait, dir: s.gait > 0 || s.on ? [Math.cos(dirYaw), Math.sin(dirYaw)] : null }); }
  return out;
}
const vBufs = Object.fromEntries(mfMeta.variants.map((v) => [v.name, ab(rd(v.file))]));
function evalRung(rung) {
  const vn = rung.variant || mfMeta.default_variant; mf.setVariant(mfMeta.variants.find((v) => v.name === vn), vBufs[vn]);
  const R = L.makeRight(rung, { mmMeta, A, mf });
  const res = {}; for (const sc of E.SCENARIOS) res[sc.name] = E.summarize(starts.map((st) => E.runTrial(R, sc, st)));
  let dy = 0, ds = 0, same = 0, n = 0, jumps = 0, off = 0;
  for (const sc of E.SCENARIOS) for (const st of starts) {
    mmA.reset(st.g); R.reset(st.g);
    for (const cmd of commands(sc, st, mm.rootYaw)) {
      mmA.step(cmd); R.step(cmd);
      dy += Math.abs(wrap(mm.rootYaw - R.yaw())); ds += Math.abs(mm.speed - R.speed()); same += mm.clipOf(mm.animFrame) === R.clip() ? 1 : 0; n++;
      if (R.jumped()) jumps++; if (R.kind === 'mm') off += R.cont();
    }
  }
  return { id: rung.id, step: rung.step, label: rung.label, kind: rung.kind, results: res,
    sim: { heading: dy / n * 180 / Math.PI, speed: ds / n, sameClip: same / n },
    jumpsPerSec: R.kind === 'mm' ? jumps / (n / 30) : null, meanOffset: R.kind === 'mm' ? off / n : null };
}
const avg = (r, k) => { const v = Object.values(r.results).map((x) => x[k]).filter((x) => x.total && isFinite(x.mean)); return v.reduce((p, x) => p + x.mean, 0) / v.length; };
const line = (r) => `${(r.step + ' ' + r.label).slice(0, 44).padEnd(44)} track ${avg(r, 'tErr').toFixed(3)}m h ${avg(r, 'hErr').toFixed(1).padStart(5)}° m ${avg(r, 'mErr').toFixed(1).padStart(5)}° v ${avg(r, 'sErr').toFixed(2)}  resp ${avg(r, 'heading').toFixed(2)}s | vs MM ${r.sim.heading.toFixed(1).padStart(5)}° ${(r.sim.sameClip * 100).toFixed(0).padStart(3)}% | jumps ${r.jumpsPerSec === null ? '  -  ' : r.jumpsPerSec.toFixed(2)} off ${r.meanOffset === null ? '  -  ' : r.meanOffset.toFixed(3)}`;

if (SWEEP) {
  const base = L.RUNGS.find((r) => r.id === 'mmvp');
  for (const lp of [0, 0.01, 0.03, 0.1, 0.3]) console.log(line({ ...evalRung({ ...base, h: { ...base.h, lambdaPose: lp } }), step: 'λp=' + lp }));
  console.log(line(evalRung(L.RUNGS.find((r) => r.id === 'mm'))));
} else {
  const out = { meta: { n: N, seed: SEED, date: new Date().toISOString().slice(0, 10), scenarios: E.SCENARIOS.map((s) => s.name) }, rungs: [] };
  const prev = ONLY && fs.existsSync(path.join(D, 'ladder.json')) ? JSON.parse(rd('ladder.json')) : null;
  for (const rung of L.RUNGS) {
    if (ONLY && !ONLY.includes(rung.id)) { const old = prev && prev.rungs.find((r) => r.id === rung.id); if (old) out.rungs.push(old); continue; }
    const t0 = Date.now(); const r = evalRung(rung); out.rungs.push(r); console.log(line(r), `(${((Date.now() - t0) / 1000).toFixed(0)}s)`);
  }
  fs.writeFileSync(path.join(D, 'ladder.json'), JSON.stringify(out));
  console.log('wrote demo/data/ladder.json');
}
