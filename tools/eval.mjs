// Offline fair comparison: N random starts x 4 scenarios for MM / MF configurations (incl. sensitivity).
// Writes demo/data/eval.json, which the demo shows as the precomputed results table.
// Usage: node tools/eval.mjs [N=20] [seed=1]
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const D = path.join(ROOT, 'demo/data');
const { MMController } = await import(path.join(ROOT, 'demo/js/mmctl.js'));
const { MFController } = await import(path.join(ROOT, 'demo/js/mfctl.js'));
const E = await import(path.join(ROOT, 'demo/js/evaluate.js'));

const N = +(process.argv[2] || 20), SEED = +(process.argv[3] || 1);
const rd = (f) => fs.readFileSync(path.join(D, f));
const ab = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const mmMeta = JSON.parse(rd('mm.json')), mfMeta = JSON.parse(rd('mf.json'));
const mmBin = ab(rd('mm.bin'));
const A = {};
for (const [n, h] of Object.entries(mmMeta.arrays)) { const TA = h.dtype === 'int32' ? Int32Array : Float32Array; A[n] = new TA(mmBin, h.offset, h.shape.reduce((a, b) => a * b, 1)); }
const vFile = (name) => ab(rd(mfMeta.variants.find((v) => v.name === name).file));
const mm = new MMController(mmMeta, A);
const mf = new MFController(mmMeta, A, mfMeta, ab(rd('mf.bin')), vFile(mfMeta.default_variant));
const starts = E.randomStarts(A, N, SEED);

const configs = [
  { id: 'mm_fair', label: 'MM · 공정 (목표 1.1/2.5, 검색 0.15s)', group: 'MM', make: () => { Object.assign(mm, { SEARCH_TIME: mm.defaults.searchTime }); return E.mmAgent(mm, E.TARGETS.fair); } },
  { id: 'mm_orig', label: 'MM · 원본 목표 속도 (2/5 m/s)', group: 'MM', make: () => { Object.assign(mm, { SEARCH_TIME: mm.defaults.searchTime }); return E.mmAgent(mm, E.TARGETS.orig); } },
  { id: 'mm_s2', label: 'MM · 검색 간격 0.067s (2f)', group: 'MM', make: () => { mm.SEARCH_TIME = 2 / 30; return E.mmAgent(mm, E.TARGETS.fair); } },
  { id: 'mm_s9', label: 'MM · 검색 간격 0.3s (9f)', group: 'MM', make: () => { mm.SEARCH_TIME = 0.3; return E.mmAgent(mm, E.TARGETS.fair); } },
  ...mfMeta.variants.map((v) => ({ id: 'mf_' + v.name, label: 'MF · ' + v.label, group: 'MF',
    make: () => { mf.setVariant(v, vFile(v.name)); mf.policy = 'value'; mf.oneHot = false; mf.pullChosen = false; mf.delta = mfMeta.delta; return E.mfAgent(mf); } })),
  { id: 'mf_greedy', label: 'MF · greedy (R만, V 없음)', group: 'MF',
    make: () => { const v = mfMeta.variants.find((q) => q.name === mfMeta.default_variant); mf.setVariant(v, vFile(v.name)); mf.policy = 'greedy'; return E.mfAgent(mf); } },
];

const out = { meta: { n: N, seed: SEED, date: new Date().toISOString().slice(0, 10), scenarios: E.SCENARIOS.map((s) => s.name),
  targets: E.TARGETS, note: '각 trial은 walk/run 클립의 무작위 프레임에서 시작, 첫 구간 길이 ±0.75s 무작위. 오차는 공통 목표(1.1/2.5 m/s) 기준.' }, configs: [] };
for (const cfg of configs) {
  const t0 = Date.now(), agent = cfg.make(), res = {};
  for (const sc of E.SCENARIOS) res[sc.name] = E.summarize(starts.map((st) => E.runTrial(agent, sc, st)));
  out.configs.push({ id: cfg.id, label: cfg.label, group: cfg.group, results: res });
  const h = E.SCENARIOS.map((sc) => E.fmt(res[sc.name].heading)).join(' | ');
  console.log(`${cfg.label.padEnd(46)} heading resp: ${h}   (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
}
fs.writeFileSync(path.join(D, 'eval.json'), JSON.stringify(out));
console.log('wrote demo/data/eval.json');
