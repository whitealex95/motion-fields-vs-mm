// Side-by-side Motion Matching vs Motion Fields on the motionmatching-g1 database.
// Both controllers step at 30 Hz with identical commands; the inspectors show how each one
// transitions between database frames (MM: discrete jumps; MF: per-frame neighbour re-weighting).

import * as THREE from 'three';
import { MMController } from './mmctl.js';
import { MFController } from './mfctl.js';
import { fk } from './fk.js';
import * as VZ from './viz.js';
import { SCENARIOS, TARGETS, randomStarts, runTrial, summarize, fmt, mmAgent } from './evaluate.js';
import { RUNGS, GROUPS, LADDER_LAST, makeRight, rungTarget, targetText } from './ladder.js';
import { rollout, clipContinuation } from './predict.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const $ = (id) => document.getElementById(id);
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };
const DEG = 180 / Math.PI;
const GAIT_TXT = ['정지', '걷기', '달리기'];

function loadDB(meta, buf) {
  const A = {};
  for (const [name, h] of Object.entries(meta.arrays)) {
    const TA = h.dtype === 'int32' ? Int32Array : Float32Array;
    const count = h.shape.reduce((a, b) => a * b, 1);
    A[name] = count ? new TA(buf, h.offset, count) : new TA(0);
  }
  return A;
}

async function boot() {
  if (location.protocol === 'file:') {
    $('bootMsg').innerHTML = '<b>로컬 서버가 필요합니다.</b><br>브라우저는 <code>file://</code>에서 모듈과 데이터 파일을 읽지 못합니다. 터미널에서 다음을 실행한 뒤 <code>http://localhost:8765/demo/</code>를 여세요.<br><br><code>sh ' +
      decodeURIComponent(location.pathname.replace(/\/[^/]*$/, '')) + '/serve.sh</code>';
    return;
  }
  const get = async (u, bin) => { const r = await fetch('./data/' + u); if (!r.ok) throw new Error(u + ' ' + r.status); return bin ? r.arrayBuffer() : r.json(); };
  const [model, mmMeta, mmBin, meshMeta, meshBin, mfMeta, gBin] = await Promise.all([
    get('model.json'), get('mm.json'), get('mm.bin', 1), get('mesh.json'), get('mesh.bin', 1), get('mf.json'), get('mf.bin', 1)]);
  const vCache = {};
  const loadV = async (name) => { if (!vCache[name]) vCache[name] = await get(mfMeta.variants.find((v) => v.name === name).file, 1); return vCache[name]; };
  const vDefault = await loadV(mfMeta.default_variant);
  const evalData = await get('eval.json').catch(() => null);
  const ladderData = await get('ladder.json').catch(() => null);
  const A = loadDB(mmMeta, mmBin);
  const mm = new MMController(mmMeta, A);
  const mf = new MFController(mmMeta, A, mfMeta, gBin, vDefault);
  console.log('MF feature parity (max abs err vs python):', mf.parityErr);
  $('boot').style.display = 'none';
  start({ model, mm, mf, meshMeta, meshBin, A, mmMeta, mfMeta, gBin, loadV, evalData, ladderData });
}

function start({ model, mm, mf, meshMeta, meshBin, A, mmMeta, mfMeta, gBin, loadV, evalData, ladderData }) {
  const bodies = model.bodies, DT = mm.DT;
  const view = $('view');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  view.prepend(renderer.domElement);

  // ---- shared geometry ----
  const geos = meshMeta.geoms.map((gm) => {
    const pos = new Float32Array(meshBin, gm.vstart * 12, gm.vcount * 3);
    const idx = new Uint16Array(meshBin, meshMeta.idx_byte_offset + gm.istart * 2, gm.icount);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeVertexNormals();
    return { g, gm };
  });
  function buildRobot(ghostColor, opacity = 0.22) {
    const root = new THREE.Group(), groups = bodies.map(() => { const g = new THREE.Group(); root.add(g); return g; });
    const ghostMat = ghostColor ? new THREE.MeshBasicMaterial({ color: ghostColor, transparent: true, opacity, depthWrite: false }) : null;
    for (const { g, gm } of geos) {
      const mat = ghostMat || new THREE.MeshStandardMaterial({ color: new THREE.Color(gm.rgba[0], gm.rgba[1], gm.rgba[2]), metalness: 0.55, roughness: 0.45, flatShading: true });
      const m = new THREE.Mesh(g, mat); if (!ghostColor) { m.castShadow = true; m.receiveShadow = true; }
      groups[gm.body].add(m);
    }
    return { root, groups };
  }
  function placeRobot(rb, qpos) {
    const { wp, wq } = fk(bodies, qpos);
    for (let i = 0; i < bodies.length; i++) { rb.groups[i].position.set(wp[i][0], wp[i][1], wp[i][2]); rb.groups[i].quaternion.set(wq[i][1], wq[i][2], wq[i][3], wq[i][0]); }
  }
  function floorTex() {
    const cv = document.createElement('canvas'); cv.width = cv.height = 256; const cx = cv.getContext('2d');
    cx.fillStyle = '#56524b'; cx.fillRect(0, 0, 256, 256); cx.fillStyle = '#433f39'; cx.fillRect(0, 0, 128, 128); cx.fillRect(128, 128, 128, 128);
    const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(100, 100); t.anisotropy = 8; return t;
  }
  function makeWorld(accent) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x2a2824); scene.fog = new THREE.Fog(0x2a2824, 22, 70);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x4a4238, 0.95));
    const sun = new THREE.DirectionalLight(0xffffff, 1.35); sun.castShadow = true;
    Object.assign(sun.shadow.camera, { top: 6, bottom: -6, left: -6, right: 6 }); sun.shadow.mapSize.set(1024, 1024);
    scene.add(sun); scene.add(sun.target);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.MeshStandardMaterial({ map: floorTex(), roughness: 0.95 }));
    floor.receiveShadow = true; scene.add(floor);
    const robot = buildRobot(null), ghost = buildRobot(accent);
    scene.add(robot.root); scene.add(ghost.root);
    // look-ahead ghosts (+0.33 / +0.66 / +1.0 s) and the predicted root path
    const future = [0.32, 0.22, 0.14].map((op) => { const g = buildRobot(accent, op); g.root.visible = false; scene.add(g.root); return g; });
    const pathGeo = new THREE.BufferGeometry(); pathGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * 31), 3));
    const path = new THREE.Line(pathGeo, new THREE.LineDashedMaterial({ color: accent, dashSize: 0.08, gapSize: 0.06 }));
    path.frustumCulled = false; path.visible = false; scene.add(path);
    const marks = [0, 1, 2].map(() => { const m = new THREE.Mesh(new THREE.RingGeometry(0.06, 0.09, 24), new THREE.MeshBasicMaterial({ color: accent })); m.visible = false; m.position.z = 0.012; scene.add(m); return m; });
    const trailGeo = new THREE.BufferGeometry(); const trailPos = new Float32Array(3 * 900);
    trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPos, 3));
    const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: accent, transparent: true, opacity: 0.85 }));
    trail.frustumCulled = false; scene.add(trail);
    const gizmo = new THREE.Group(); scene.add(gizmo);
    const cam = new THREE.PerspectiveCamera(50, 1, 0.05, 200); cam.up.set(0, 0, 1);
    return { scene, sun, robot, ghost, future, path, pathGeo, marks, trail, trailGeo, trailPos, trailPts: [], gizmo, cam, target: new THREE.Vector3(0, 0, 0.8) };
  }
  const W = { mm: makeWorld(VZ.MM_COLOR), mf: makeWorld(VZ.MF_COLOR) };

  // MM gizmo: desired trajectory (3 spheres + facing sticks); jump ring
  const red = new THREE.MeshBasicMaterial({ color: 0xff5a36 });
  const gizS = [0, 1, 2].map(() => { const m = new THREE.Mesh(new THREE.SphereGeometry(0.05, 10, 10), red); W.mm.gizmo.add(m); return m; });
  const gizK = [0, 1, 2].map(() => { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 1, 6), red); W.mm.gizmo.add(m); return m; });
  // the same spring/damper 3-point target on the right (MF with MM-cost reward, or DB-playback rungs)
  const gizSR = [0, 1, 2].map(() => { const m = new THREE.Mesh(new THREE.SphereGeometry(0.05, 10, 10), red); W.mf.gizmo.add(m); return m; });
  const gizKR = [0, 1, 2].map(() => { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 1, 6), red); W.mf.gizmo.add(m); return m; });
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.38, 48), new THREE.MeshBasicMaterial({ color: VZ.MM_COLOR, transparent: true, opacity: 0, depthWrite: false }));
  ring.position.z = 0.01; W.mm.scene.add(ring);
  const ringR = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.38, 48), new THREE.MeshBasicMaterial({ color: VZ.MF_COLOR, transparent: true, opacity: 0, depthWrite: false }));
  ringR.position.z = 0.01; W.mf.scene.add(ringR);
  let R = makeRight(RUNGS[0], { mmMeta, A, mf });          // right-hand controller (ladder rung)
  // MF gizmo: desired heading (teal) + current heading (white)
  // arrows: teal = heading/speed target (only for 'task' targets, length ∝ v*), gray = raw command direction,
  // white = current facing. Red spheres = spring 3-point target (only where the controller actually uses it).
  const arrDes = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.9, 0x4fc7b8, 0.18, 0.1);
  const arrCur = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.7, 0xffffff, 0.14, 0.08);
  const arrCmdR = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.8, 0x9a968c, 0.14, 0.08);
  W.mf.gizmo.add(arrDes, arrCur, arrCmdR);
  const arrDesMM = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.8, 0x9a968c, 0.14, 0.08);
  const arrCurMM = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.7, 0xffffff, 0.14, 0.08);
  W.mm.gizmo.add(arrDesMM, arrCurMM);
  const _yA = new THREE.Vector3(0, 1, 0), vP = new THREE.Vector3(), vC = new THREE.Vector3(), vM = new THREE.Vector3(), vD = new THREE.Vector3();

  // ---- camera orbit (shared by both views) ----
  const orbit = { az: -2.4, el: 0.36, dist: 4.4 };
  let drag = null;
  renderer.domElement.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY }; renderer.domElement.setPointerCapture(e.pointerId); });
  renderer.domElement.addEventListener('pointermove', (e) => {
    if (!drag) return; orbit.az -= (e.clientX - drag.x) * 0.006; orbit.el = Math.min(1.35, Math.max(0.05, orbit.el + (e.clientY - drag.y) * 0.004));
    drag = { x: e.clientX, y: e.clientY };
  });
  renderer.domElement.addEventListener('pointerup', () => { drag = null; });
  renderer.domElement.addEventListener('wheel', (e) => { e.preventDefault(); orbit.dist = Math.min(14, Math.max(1.6, orbit.dist * Math.exp(e.deltaY * 0.001))); }, { passive: false });
  function placeCam(w) {
    const t = w.target, c = Math.cos(orbit.el);
    w.cam.position.set(t.x + orbit.dist * c * Math.cos(orbit.az), t.y + orbit.dist * c * Math.sin(orbit.az), t.z + orbit.dist * Math.sin(orbit.el));
    w.cam.lookAt(t);
  }

  // ---- input ----
  const held = new Set(); let shift = false;
  const isField = (el) => el && (el.tagName === 'SELECT' || (el.tagName === 'INPUT' && el.type !== 'range' && el.type !== 'checkbox'));
  addEventListener('keydown', (e) => {
    shift = e.shiftKey; if (isField(e.target)) return;
    if (e.code === 'KeyP') { togglePlay(); return; }
    if (e.code === 'Period') { stepOnce(); return; }
    if (e.code === 'Space') { e.preventDefault(); resetAll(); return; }
    if (['KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(e.code)) { held.add(e.code); if (scen) stopScenario(); }
  });
  addEventListener('keyup', (e) => { shift = e.shiftKey; held.delete(e.code); });
  addEventListener('blur', () => held.clear());
  function keyboardCommand() {
    const fx = -Math.cos(orbit.az), fy = -Math.sin(orbit.az), rx = fy, ry = -fx;
    let x = 0, y = 0;
    if (held.has('KeyW')) { x += fx; y += fy; } if (held.has('KeyS')) { x -= fx; y -= fy; }
    if (held.has('KeyD')) { x += rx; y += ry; } if (held.has('KeyA')) { x -= rx; y -= ry; }
    const n = Math.hypot(x, y);
    if (n < 1e-6) return { gait: 0, dir: null };
    return { gait: shift ? 1 : 2, dir: [x / n, y / n] };
  }

  // ---- simulation state / history ----
  let playing = true, timeScale = 1, acc = 0, last = performance.now() / 1000, simT = 0;
  let desYaw = mm.rootYaw, lastCmd = { gait: -1, dir: null };
  let curMM, prevMM, curMF, prevMF, ghostMM, ghostMF;
  // render-time interpolation of everything drawn from the 30 Hz sim (ghosts, arrows, trajectory gizmo)
  let visPrev = null, visCur = null;
  let ghostMode = 'now', predMM = null, predR = null, rollEvery = 3, rollMs = 0, stepCount = 0;
  const snapshot = () => ({ mmRoot: [...mm.rootPos], mmYaw: mm.rootYaw, rRoot: [...R.pos()], rYaw: R.yaw(), tR: R.target(),
    T: mm.Tpos.map((p) => [...p]), D: mm.Tdir.map((d) => [...d]), gMM: ghostMM, gMF: ghostMF, fMM: predMM, fR: predR,
    TR: (() => { const t = R.targets && R.targets(); return t && t.p ? { p: t.p.map((x) => [...x]), d: t.d.map((x) => [...x]) } : null; })() });
  // display-only smoothing of the MF ghost (its reference DB frame hops ~27x/s): same half-life as MM's
  // inertialization, applied in the character's root frame so the ghost does not lag behind the body
  const GHOST_A = 1 - Math.pow(2, -DT / 0.075), ZAX = new THREE.Vector3(0, 0, 1);
  let ghostLocal = null;
  function smoothGhost(target, root, yaw) {
    const qy = new THREE.Quaternion().setFromAxisAngle(ZAX, -yaw);
    const ql = new THREE.Quaternion(target[4], target[5], target[6], target[3]).premultiply(qy);
    const off = [target[0] - root[0], target[1] - root[1]];
    if (!ghostLocal) ghostLocal = { off, z: target[2], q: ql, j: Float64Array.from(target.subarray(7)) };
    else {
      const g = ghostLocal; g.off = [g.off[0] + GHOST_A * (off[0] - g.off[0]), g.off[1] + GHOST_A * (off[1] - g.off[1])];
      g.z += GHOST_A * (target[2] - g.z); g.q.slerp(ql, GHOST_A);
      for (let i = 0; i < 29; i++) g.j[i] += GHOST_A * (target[7 + i] - g.j[i]);
    }
    const g = ghostLocal, out = new Float64Array(36), qw = g.q.clone().premultiply(qy.invert());
    out[0] = root[0] + g.off[0]; out[1] = root[1] + g.off[1]; out[2] = g.z;
    out[3] = qw.w; out[4] = qw.x; out[5] = qw.y; out[6] = qw.z; out.set(g.j, 7);
    return out;
  }
  const HIST = 12 * 30;
  let H;
  function clearHist() { H = { t: [], eMM: [], eMF: [], mMM: [], mMF: [], sMM: [], sMF: [], tgMM: [], tgMF: [], off: [], drift: [], clipMM: [], mix: [], jump: [], jumpR: [], marks: [], mmFrames: [], mfDom: [] }; }
  let targetMode = 'fair';                     // 'fair': both target 1.1/2.5 m/s; 'orig': MM uses motionmatching-g1's 2/5 m/s
  clearHist();
  function pushH(k, v) { H[k].push(v); if (H[k].length > HIST) H[k].shift(); }
  let ringT = -1, flashT = -1, ringRT = -1, flashRT = -1;

  // ---- scenario ----
  let scen = null;
  function startScenario(i) {
    resetAll();
    const sc = SCENARIOS[i], y0 = mm.rootYaw;
    let t = 0;
    const segs = sc.segs.map(([d, rel, gait], k) => { const s = { t0: t, t1: t + d, rel, gait, yaw: rel === null ? null : y0 + rel * Math.PI / 180 }; t += d; return s; });
    // response metric per segment
    let prevYaw = y0, prevGait = 0;
    segs.forEach((s) => {
      if (s.yaw !== null && Math.abs(wrap(s.yaw - prevYaw)) > 20 / DEG) s.metric = 'heading';
      else if (s.gait === 0 && prevGait !== 0) s.metric = 'stop';
      else if (s.gait !== 0 && prevGait === 0) s.metric = 'start';
      else s.metric = null;
      if (s.yaw !== null) prevYaw = s.yaw; prevGait = s.gait; s.rMM = null; s.rMF = null;
    });
    scen = { i, sc, segs, T: t, seg: 0 };
    $('bScen').textContent = '■ 시나리오 중지'; $('results').style.display = 'block';
    renderResults();
    if (!playing) togglePlay();
  }
  function stopScenario() { scen = null; $('bScen').textContent = '▶ 시나리오 실행'; }
  function scenarioCommand() {
    const s = scen.segs.find((q) => simT >= q.t0 && simT < q.t1);
    if (!s) { const done = scen; stopScenario(); renderResults(done); return { gait: 0, dir: null }; }
    scen.seg = scen.segs.indexOf(s);
    return { gait: s.gait, dir: s.yaw === null ? null : [Math.cos(s.yaw), Math.sin(s.yaw)], seg: s };
  }
  function scoreScenario(seg) {
    if (!seg || !seg.metric) return;
    const dt = simT - seg.t0;
    const test = (yaw, spd) => seg.metric === 'heading' ? Math.abs(wrap(seg.yaw - yaw)) < 10 / DEG
      : seg.metric === 'stop' ? spd < 0.3 : spd > 0.8;
    if (seg.rMM === null && test(mm.rootYaw, mm.speed)) seg.rMM = dt;
    if (seg.rMF === null && test(R.yaw(), R.speed())) seg.rMF = dt;
  }
  function renderResults(done) {
    const s = done || scen; if (!s) return;
    $('resTitle').textContent = `시나리오 결과: ${s.sc.name}` + (done ? ' (완료)' : ' (진행 중)');
    const mt = { heading: 'heading 오차 < 10°', stop: '속도 < 0.3 m/s', start: '속도 > 0.8 m/s' };
    const f = (x) => x === null ? '<span style="color:var(--faint)">—</span>' : x.toFixed(2) + ' s';
    let rows = '<tr><th>구간</th><th>명령</th><th>측정</th><th>MM 응답</th><th>MF 응답</th></tr>';
    const both = { mm: [], mf: [] };
    s.segs.forEach((g, k) => {
      const cmd = (g.rel === null ? '' : `${g.rel}° `) + GAIT_TXT[g.gait];
      rows += `<tr><td>${k + 1}</td><td>${cmd}</td><td>${g.metric ? mt[g.metric] : '<span style="color:var(--faint)">(측정 없음)</span>'}</td><td class="mm">${g.metric ? f(g.rMM) : ''}</td><td class="mf">${g.metric ? f(g.rMF) : ''}</td></tr>`;
      if (g.metric && g.rMM !== null) both.mm.push(g.rMM); if (g.metric && g.rMF !== null) both.mf.push(g.rMF);
    });
    const avg = (a) => a.length ? (a.reduce((x, y) => x + y, 0) / a.length).toFixed(2) + ' s' : '—';
    rows += `<tr><td></td><td><b>평균</b></td><td></td><td class="mm"><b>${avg(both.mm)}</b></td><td class="mf"><b>${avg(both.mf)}</b></td></tr>`;
    $('resTable').innerHTML = rows;
  }

  // ---- step ----
  function mmVel(cmd) {
    if (!cmd.dir || cmd.gait === 0) return [0, 0, 0];
    const s = TARGETS[targetMode][cmd.gait];
    return [cmd.dir[0] * s, cmd.dir[1] * s, 0];
  }
  const moveErr = (v) => Math.hypot(v[0], v[1]) > 0.3 ? Math.abs(wrap(desYaw - Math.atan2(v[1], v[0]))) * DEG : null;
  function simStep() {
    const cmd = scen ? scenarioCommand() : keyboardCommand();
    if (cmd.dir) desYaw = Math.atan2(cmd.dir[1], cmd.dir[0]);
    const changed = cmd.gait !== lastCmd.gait || (cmd.dir && (!lastCmd.dir || Math.abs(wrap(Math.atan2(cmd.dir[1], cmd.dir[0]) - Math.atan2(lastCmd.dir[1], lastCmd.dir[0]))) > 0.02));
    if (changed) pushH('marks', { t: simT, label: GAIT_TXT[cmd.gait] + (cmd.dir ? ` ${Math.round(desYaw * DEG)}°` : '') });
    lastCmd = cmd;
    prevMM = curMM; curMM = mm.step(mmVel(cmd), [0, 0, 0]);
    prevMF = curMF; curMF = R.step(cmd);
    simT += DT;
    if (scen && cmd.seg) { scoreScenario(cmd.seg); if (Math.round(simT * 30) % 6 === 0) renderResults(); }
    ghostMM = mm.qpos(false);
    const gT = R.ghost();
    ghostMF = R.kind === 'mf' && $('cGhostSmooth').checked ? smoothGhost(gT, R.pos(), R.yaw()) : (ghostLocal = null, gT);
    // look-ahead ghosts: data continuation every step (cheap), rollouts every few steps (30 sim steps each)
    stepCount++;
    if (ghostMode === 'cont') { predMM = clipContinuation(A, mm.animFrame, mm.rootPos, mm.rootYaw); predR = R.predictCont(); }
    else if (ghostMode === 'rollout' && (!predMM || stepCount % rollEvery === 0)) {
      const t0 = performance.now();
      predMM = rollout(mm.cloneForRollout(), (c) => c.step(mmVel(cmd), [0, 0, 0])); predR = R.predictRollout(cmd);
      rollMs = performance.now() - t0; rollEvery = rollMs > 14 ? 6 : rollMs > 6 ? 3 : 1;
    } else if (ghostMode !== 'rollout' && ghostMode !== 'cont') { predMM = predR = null; }
    visPrev = visCur; visCur = snapshot();
    pushH('t', simT);
    pushH('eMM', Math.abs(wrap(desYaw - mm.rootYaw)) * DEG); pushH('eMF', Math.abs(wrap(desYaw - R.yaw())) * DEG);
    pushH('mMM', cmd.gait > 0 ? moveErr(mm.rootVel) : null); pushH('mMF', cmd.gait > 0 ? moveErr(R.vel()) : null);
    pushH('sMM', mm.speed); pushH('sMF', R.speed());
    pushH('tgMM', Math.hypot(...mmVel(cmd))); pushH('tgMF', mf.speeds[cmd.gait]);
    pushH('off', mm.offsetNorm); pushH('drift', R.cont());
    pushH('clipMM', mm.clipOf(mm.animFrame)); pushH('mix', R.mix()); pushH('jump', mm.justJumped); pushH('jumpR', R.jumped());
    pushH('mmFrames', mm.animFrame); pushH('mfDom', R.dom());
    for (const [w, q] of [[W.mm, curMM], [W.mf, curMF]]) {
      w.trailPts.push(q[0], q[1], 0.02); if (w.trailPts.length > 900 * 3) w.trailPts.splice(0, 3);
    }
    if (mm.justJumped) {
      ringT = 0; flashT = 0;
      const e = mm.events[0];
      $('flash').textContent = `JUMP ${VZ.CLIP_SHORT[e.fromClip]}·${e.from - A.starts[e.fromClip]} → ${VZ.CLIP_SHORT[e.toClip]}·${e.to - A.starts[e.toClip]}`;
    }
    if (R.jumped()) {
      ringRT = 0; flashRT = 0; const e = R.ctrl.events[0];
      $('flashR').textContent = `JUMP ${VZ.CLIP_SHORT[e.fromClip]}·${e.from - A.starts[e.fromClip]} → ${VZ.CLIP_SHORT[e.toClip]}·${e.to - A.starts[e.toClip]}`;
    }
    if (ringT >= 0) ringT += DT; if (flashT >= 0) flashT += DT; if (ringRT >= 0) ringRT += DT; if (flashRT >= 0) flashRT += DT;
    $('cmdTxt').textContent = (scen ? `[${scen.sc.name} · 구간 ${scen.seg + 1}/${scen.segs.length}] ` : '') + GAIT_TXT[cmd.gait] + (cmd.dir ? ` · 방향 ${Math.round(desYaw * DEG)}°(월드)` : '');
    drawInspectors();
  }
  function stepOnce() { if (playing) togglePlay(); simStep(); }
  function togglePlay() { playing = !playing; $('bPlay').textContent = playing ? '⏸ 일시정지' : '▶ 재생'; $('bPlay').classList.toggle('on', !playing); }
  function resetAll() {
    stopScenario(); mm.reset(); R.reset(); simT = 0; desYaw = mm.rootYaw; lastCmd = { gait: -1, dir: null }; clearHist();
    W.mm.trailPts.length = 0; W.mf.trailPts.length = 0; ringT = -1; flashT = -1; ringRT = -1; flashRT = -1;
    curMM = prevMM = mm.qpos(true); curMF = prevMF = R.qpos();
    ghostMM = mm.qpos(false); ghostMF = curMF; ghostLocal = null; visPrev = visCur = null; predMM = predR = null; stepCount = 0;
    simStep();
  }

  // ---- UI wiring ----
  $('bPlay').onclick = togglePlay; $('bStep').onclick = stepOnce; $('bReset').onclick = resetAll;
  $('sSpeed').onchange = (e) => { timeScale = +e.target.value; };
  $('bScen').onclick = () => { if (scen) stopScenario(); else startScenario(+$('sScen').value); };
  const bindRange = (id, get, set, fmt) => {
    const r = $(id), v = $('v' + id.slice(1));
    const sync = () => { r.value = get(); v.textContent = fmt(get()); };
    r.oninput = () => { set(+r.value); v.textContent = fmt(+r.value); }; sync(); return sync;
  };
  const syncSearch = bindRange('rSearch', () => mm.SEARCH_TIME, (x) => { mm.SEARCH_TIME = x; }, (x) => `${Math.round(x * 1000)}ms (${(x * 30).toFixed(1)}f)`);
  const syncInert = bindRange('rInert', () => mm.INERT, (x) => { mm.INERT = x; }, (x) => `${x.toFixed(3)}s`);
  const syncBias = bindRange('rBias', () => mm.CURRENT_BIAS, (x) => { mm.CURRENT_BIAS = x; }, (x) => x.toFixed(2));
  const syncDelta = bindRange('rDelta', () => mf.delta, (x) => { mf.delta = x; }, (x) => x.toFixed(2));
  $('sPolicy').onchange = (e) => { mf.policy = e.target.value; };
  $('sAct').onchange = (e) => { mf.oneHot = e.target.value === 'onehot'; };
  $('sPull').onchange = (e) => { mf.pullChosen = e.target.value === 'chosen'; };
  const syncMF = () => { $('sPolicy').value = mf.policy; $('sAct').value = mf.oneHot ? 'onehot' : 'convex'; $('sPull').value = mf.pullChosen ? 'chosen' : 'nearest'; syncDelta(); };
  $('pMF').onclick = () => { mf.policy = 'value'; mf.oneHot = false; mf.pullChosen = false; mf.delta = mf.P.delta; syncMF(); };
  $('pMF2MM').onclick = () => { mf.policy = 'value'; mf.oneHot = true; mf.pullChosen = true; mf.delta = 1; syncMF(); };
  $('pMM').onclick = () => { mm.SEARCH_TIME = mm.defaults.searchTime; mm.INERT = mm.defaults.inert; mm.CURRENT_BIAS = mm.defaults.bias; syncSearch(); syncInert(); syncBias(); };
  ['cGizmo', 'cTrail'].forEach((id) => { $(id).onchange = applyToggles; });
  $('sGhostMode').onchange = (e) => { ghostMode = e.target.value; predMM = predR = null; applyToggles(); if (!playing) simStep(); };
  function applyToggles() {
    W.mm.ghost.root.visible = W.mf.ghost.root.visible = ghostMode === 'now';
    $('cGhostSmooth').parentElement.style.display = ghostMode === 'now' ? '' : 'none';
    W.mm.gizmo.visible = W.mf.gizmo.visible = $('cGizmo').checked;
    W.mm.trail.visible = W.mf.trail.visible = $('cTrail').checked;
  }
  applyToggles();

  // ---- fairness controls: speed targets + MF reward variant ----
  $('sTarget').onchange = (e) => { targetMode = e.target.value; };
  $('sVariant').innerHTML = mfMeta.variants.map((v) => `<option value="${v.name}">[${v.reward === 'mmcost' ? 'spring 3점' : 'heading·속도'}] ${v.label}</option>`).join('');
  $('sVariant').value = mf.variant.name;
  $('sVariant').onchange = async (e) => {
    const meta = mfMeta.variants.find((v) => v.name === e.target.value);
    mf.setVariant(meta, await loadV(meta.name));
  };

  // ---- batch evaluation (random starts, current settings) ----
  let mmB = null, mfB = null, batchRunning = false;
  async function runBatch() {
    if (batchRunning) return; batchRunning = true; $('bBatch').disabled = true;
    const sc = SCENARIOS[+$('sScen').value], N = 20, seed = 1 + Math.floor(Math.random() * 1e6);
    const starts = randomStarts(A, N, seed);
    mmB = mmB || new MMController(mmMeta, A);
    Object.assign(mmB, { SEARCH_TIME: mm.SEARCH_TIME, INERT: mm.INERT, CURRENT_BIAS: mm.CURRENT_BIAS });
    const vBuf = await loadV(mf.variant.name);
    mfB = mfB || new MFController(mmMeta, A, mfMeta, gBin, vBuf);
    mfB.setVariant(mf.variant, vBuf);
    const agMF = makeRight(R.rung, { mmMeta, A, mf: mfB });
    if (R.kind === 'mf') Object.assign(mfB, { policy: mf.policy, oneHot: mf.oneHot, pullChosen: mf.pullChosen, delta: mf.delta });
    const agMM = mmAgent(mmB, TARGETS[targetMode]), tMM = [], tMF = [];
    for (let i = 0; i < N; i++) {
      $('batchStatus').textContent = `실행 중 ${i + 1}/${N}…`;
      await new Promise((r) => setTimeout(r, 0));
      tMM.push(runTrial(agMM, sc, starts[i])); tMF.push(runTrial(agMF, sc, starts[i]));
    }
    const a = summarize(tMM), b = summarize(tMF);
    const rows = [['궤적 추종 오차 (m)', 'tErr', 3], ['heading 응답 (s)', 'heading', 2], ['이동 방향 응답 (s)', 'move', 2], ['정지 응답 (s)', 'stop', 2], ['출발 응답 (s)', 'start', 2],
      ['정상상태 heading 오차 (°)', 'hErr', 1], ['정상상태 이동 방향 오차 (°)', 'mErr', 1], ['정상상태 속도 오차 (m/s)', 'sErr', 2]];
    $('batchTable').innerHTML = `<tr><th>지표 (평균±표준편차, 괄호 = 도달률)</th><th>Motion Matching<br><small>목표: spring 3점</small></th><th>오른쪽: ${R.rung.step} ${R.rung.label}<br><small>목표: ${targetText(R.target()).tag}</small></th></tr>` +
      rows.filter(([, k]) => a[k].total || b[k].total).map(([lbl, k, d]) => `<tr><td>${lbl}</td><td class="mm">${fmt(a[k], d)}</td><td class="mf">${fmt(b[k], d)}</td></tr>`).join('');
    $('batchStatus').textContent = `${sc.name} · ${N}회 · seed ${seed} · 목표 속도 ${targetMode === 'fair' ? '공정(1.1/2.5)' : 'MM 원본(2/5)'} · 오른쪽 ${R.rung.step} ${R.rung.label} (V: ${mf.variant.name})`;
    batchRunning = false; $('bBatch').disabled = false;
  }
  $('bBatch').onclick = runBatch;

  // ---- MF -> MM ladder ----
  const tgtTag = (r) => (rungTarget(r, mfMeta.variants) === 'traj3' ? 'spring 3점' : 'heading·속도');
  const refTxt = (r) => (r.ref ? `수식 유도 페이지 ${r.ref}단계` : '');
  $('sRung').innerHTML = Object.entries(GROUPS).map(([g, G]) => `<optgroup label="${G.name}${g === 'ladder' ? ` (0 = MF 원본 → ${LADDER_LAST} = MM, 한 단계씩 누적)` : ''}">` +
    RUNGS.filter((r) => r.group === g).map((r) => `<option value="${r.id}">${g === 'ladder' ? r.n + ' · ' : ''}${r.label} [목표: ${tgtTag(r)}]</option>`).join('') + '</optgroup>').join('');
  // clickable strip: the ladder as a path MF -> MM, then the off-ladder experiments
  const chip = (r) => `<button class="rchip${r.group === 'ladder' ? '' : ' x'}" data-id="${r.id}" title="${r.label}">${r.group === 'ladder' ? `<b>${r.n}</b> ` : ''}${r.short}</button>`;
  $('rungStrip').innerHTML = `<div class="rrow"><span class="rlab">사다리</span>${RUNGS.filter((r) => r.group === 'ladder').map(chip).join('<span class="rarr">→</span>')}</div>` +
    `<div class="rrow"><span class="rlab">추가 실험</span>${RUNGS.filter((r) => r.group !== 'ladder').map(chip).join('')}</div>`;
  document.querySelectorAll('#rungStrip .rchip').forEach((b) => { b.onclick = () => setRung(b.dataset.id); });
  async function setRung(id, noReset) {
    const rung = RUNGS.find((r) => r.id === id) || RUNGS[0];
    const vn = rung.variant || mfMeta.default_variant;          // each rung fixes its reward / value table
    if (mf.variant.name !== vn) mf.setVariant(mfMeta.variants.find((v) => v.name === vn), await loadV(vn));
    $('sVariant').value = vn;
    R = makeRight(rung, { mmMeta, A, mf });
    $('sRung').value = rung.id; syncMF();
    const isMF = rung.kind === 'mf';
    $('vlabelR').textContent = `${rung.step} · ${rung.label}`;
    const G = GROUPS[rung.group], lad = rung.group === 'ladder';
    $('rungDesc').innerHTML = `<b>${lad ? `사다리 ${rung.n}/${LADDER_LAST}` : G.name}</b> · ${rung.label}<br>` +
      `<b>${lad ? (rung.n === 0 ? '설명' : '앞 단계에서 바뀐 것') : '무엇을 바꿨나'}</b>: ${rung.change} ${rung.desc}` +
      (rung.ref ? ` <span style="color:var(--faint)">(<a href="../greedy.html">${refTxt(rung)}</a>에 해당)</span>` : '') +
      (isMF ? '' : ' <span style="color:var(--faint)">(아래 MF 설정 중 reward/V 변형만 적용됩니다)</span>');
    document.querySelectorAll('#rungStrip .rchip').forEach((b) => b.classList.toggle('on', b.dataset.id === rung.id));
    $('titleR').textContent = !isMF ? 'DB 재생형 컨트롤러: 전환 = 점프' : rung.id === 'snap' ? 'MF (snap): 매 프레임 이웃 하나로 이동'
      : rung.variant && rung.variant.startsWith('mm') ? 'Motion Fields (reward = MM 비용): 전환 = 흐름' : 'Motion Fields: 전환 = 흐름';
    $('subR').innerHTML = isMF
      ? '매 프레임 현재 상태의 k=15 이웃을 찾고, 15개 후보 action 각각에 대해 <b>R + γV(다음 상태)</b>를 계산해서 최댓값을 고릅니다.'
      : `상태가 DB 프레임이고 MM처럼 재생합니다. ${rung.h.SEARCH_TIME < 0.05 ? '매 프레임' : '0.15초마다'} <b>${rung.h.cand === 'knn' ? 'kNN 15개' : 'DB 전체'}</b> 후보를 <b>${rung.h.score === 'traj' ? 'MM 궤적 비용' : 'R + γV' + (rung.h.lambdaPose ? ' − 포즈 벌점' : '')}</b>으로 비교해 점프합니다.`;
    $('capTLR').textContent = isMF ? 'DB 타임라인: 이웃 15개 (크기 = 선택한 action의 가중치)' : 'DB 타임라인: 재생 위치 · 최근 점프 · 마지막 결정 후보';
    $('capQR').textContent = isMF ? '이번 프레임의 action 점수 Q = R + γV' : '마지막 결정: 계속 재생 vs 상위 5개 후보';
    $('logRWrap').style.display = isMF ? 'none' : 'block';
    document.querySelectorAll('#ladderTable tr[data-id]').forEach((tr) => tr.classList.toggle('cur', tr.dataset.id === rung.id));
    if (!noReset) resetAll();
  }
  $('sRung').onchange = (e) => setRung(e.target.value);
  if (ladderData) {
    const sn = ladderData.meta.scenarios;
    const avg = (r, k) => { const v = sn.map((s) => r.results[s][k]).filter((x) => x.total && isFinite(x.mean)); return v.length ? v.reduce((p, x) => p + x.mean, 0) / v.length : NaN; };
    const rows = RUNGS.map((g) => ladderData.rungs.find((r) => r.id === g.id)).filter(Boolean), cols = [
      ['궤적 추종 오차 (m)', (r) => avg(r, 'tErr'), 3, 'min'], ['heading 응답 (s)', (r) => avg(r, 'heading'), 2, 'min'], ['heading 오차 (°)', (r) => avg(r, 'hErr'), 1, 'min'], ['이동 방향 오차 (°)', (r) => avg(r, 'mErr'), 1, 'min'],
      ['속도 오차 (m/s)', (r) => avg(r, 'sErr'), 2, 'min'], ['출발 (s)', (r) => r.results[sn[sn.length - 1]].start, 2, null],
      ['MM과 heading 차이 (°)', (r) => r.sim.heading, 1, null], ['MM과 같은 클립', (r) => r.sim.sameClip, 0, null],
      ['점프/s', (r) => r.jumpsPerSec, 1, null], ['평균 오프셋 (rad)', (r) => r.meanOffset, 2, null]];
    const best = cols.map(([, f, , m]) => m ? Math.min(...rows.map(f).filter((x) => isFinite(x))) : null);
    const tgt = (id) => { const rg = RUNGS.find((x) => x.id === id); if (!rg) return ''; const k = rungTarget(rg, mfMeta.variants); return k === 'traj3' ? '<span class="sw red"></span>spring 3점' : '<span class="sw teal"></span>heading·속도'; };
    const nCol = cols.length + 3;
    let lastG = null;
    $('ladderTable').innerHTML = '<tr><th>단계</th><th>컨트롤러</th><th>추종 목표</th>' + cols.map((c) => `<th>${c[0]}</th>`).join('') + '</tr>' +
      rows.map((r) => {
        const rg = RUNGS.find((x) => x.id === r.id), G = GROUPS[rg.group];
        const head = rg.group !== lastG ? `<tr class="lgrp"><td colspan="${nCol}"><b>${G.name}</b> · ${G.note}</td></tr>` : ''; lastG = rg.group;
        const stepCell = rg.group === 'ladder' ? `<b>${rg.n}</b>${rg.ref ? `<br><small>유도 ${rg.ref}</small>` : ''}` : '실험';
        return head + `<tr data-id="${r.id}" title="${rg.change.replace(/<[^>]+>/g, '').replace(/"/g, '&quot;')}"><td>${stepCell}</td><td>${rg.label}</td><td>${tgt(r.id)}</td>` + cols.map(([, f, d], k) => {
        const v = f(r);
        if (v === null || v === undefined) return '<td style="color:var(--faint)">—</td>';
        if (typeof v === 'object') return `<td>${fmt(v, d)}</td>`;
        const txt = k === 7 ? `${Math.round(v * 100)}%` : v.toFixed(d);
        return `<td class="${best[k] !== null && Math.abs(v - best[k]) < 1e-9 ? 'best' : ''}">${txt}</td>`;
      }).join('') + '</tr>';
      }).join('');
    document.querySelectorAll('#ladderTable tr[data-id]').forEach((tr) => { tr.onclick = () => { setRung(tr.dataset.id); $('view').scrollIntoView({ behavior: 'smooth' }); }; });
    $('ladderMeta').textContent = `${ladderData.meta.n}회 × ${sn.length} 시나리오 · seed ${ladderData.meta.seed} · ${ladderData.meta.date} · 초록 = 열에서 가장 좋은 값 · "MM과 차이"는 같은 시작점·같은 명령에서 왼쪽 MM과의 평균 차이 · 점프/오프셋은 DB 재생형 단계만 (tools/ladder.mjs)`;
  } else $('ladderMeta').textContent = 'ladder.json 없음 (node tools/ladder.mjs로 생성)';
  setRung(RUNGS[0].id, true);                 // initial UI only; resetAll() runs at the end of start()

  // ---- precomputed fair comparison (tools/eval.mjs) ----
  if (evalData) {
    const sn = evalData.meta.scenarios, cfgs = evalData.configs;
    const cls = (c) => (c.group === 'MM' ? 'mm' : 'mf') + (c.id === 'mm_fair' || c.id === 'mf_fair' ? ' def' : '');
    const cfgTarget = (c) => {
      const vname = c.id.startsWith('mf_') ? c.id.slice(3).replace(/_greedy$|_acc0$/, '') : null;
      const v = vname ? mfMeta.variants.find((x) => x.name === vname) : null;
      const traj = c.group === 'MM' || (v && v.reward === 'mmcost') || /mmcost|mmtraj/.test(c.id);
      return traj ? '<span class="sw red"></span>spring 3점' : '<span class="sw teal"></span>heading·속도';
    };
    $('evalA').innerHTML = '<tr><th>설정</th><th>추종 목표</th>' + sn.map((s) => `<th>${s}</th>`).join('') + '</tr>' +
      cfgs.map((c) => `<tr class="${cls(c)}"><td>${c.label}</td><td>${cfgTarget(c)}</td>` + sn.map((s) => `<td>${fmt(c.results[s].heading)}</td>`).join('') + '</tr>').join('');
    const avg = (c, k) => { const v = sn.map((s) => c.results[s][k]).filter((x) => x.total && isFinite(x.mean)); return v.length ? v.reduce((p, x) => p + x.mean, 0) / v.length : NaN; };
    const last = sn[sn.length - 1];
    $('evalB').innerHTML = '<tr><th>설정</th><th>추종 목표</th><th>궤적 추종 오차 (m)</th><th>출발 응답 (s)</th><th>정지 응답 (s)</th><th>이동 방향 응답 (s)</th><th>heading 오차 (°)</th><th>이동 방향 오차 (°)</th><th>속도 오차 (m/s)</th></tr>' +
      cfgs.map((c) => `<tr class="${cls(c)}"><td>${c.label}</td><td>${cfgTarget(c)}</td><td>${avg(c, 'tErr').toFixed(3)}</td><td>${fmt(c.results[last].start)}</td><td>${fmt(c.results[last].stop)}</td>` +
        `<td>${avg(c, 'move').toFixed(2)}</td><td>${avg(c, 'hErr').toFixed(1)}</td><td>${avg(c, 'mErr').toFixed(1)}</td><td>${avg(c, 'sErr').toFixed(2)}</td></tr>`).join('');
    $('evalMeta').textContent = `${evalData.meta.n}회 × ${sn.length} 시나리오 · seed ${evalData.meta.seed} · ${evalData.meta.date} · ${evalData.meta.note}`;
  } else $('evalMeta').textContent = 'eval.json 없음 (node tools/eval.mjs로 생성)';

  // ---- inspectors ----
  const SC = Array.from(A.search_clips), starts = A.starts, stops = A.stops;
  const fic = (g) => g - starts[A.clip_id[g]];
  const lbl = (g) => `${VZ.CLIP_SHORT[A.clip_id[g]]}·${fic(g)}`;
  // MM-style panel (left MM, or right ladder rungs that play DB frames)
  function drawMMSide(c, ids, color, framesKey) {
    const ls = c.lastSearch, fr = H[framesKey], n = fr.length;
    { const { ctx, w, h } = VZ.fitCanvas($(ids.tl)); const geo = VZ.timelineGeom(w, h, starts, stops, SC); VZ.drawTimelineBase(ctx, w, h, geo);
      for (let i = Math.max(0, n - 150); i < n; i++) { const g = fr[i], cl = A.clip_id[g]; if (!SC.includes(cl)) continue; ctx.globalAlpha = 0.15 + 0.85 * (i - (n - 150)) / 150; VZ.dot(ctx, geo.x(g, cl), geo.y(cl), 1.6, color); }
      ctx.globalAlpha = 1;
      for (const e of c.events) { const age = simT - e.t; if (age > 8) break; VZ.arc(ctx, geo.x(e.from, e.fromClip), geo.y(e.fromClip), geo.x(e.to, e.toClip), geo.y(e.toClip), '#ffffff', Math.max(0.15, 1 - age / 8)); }
      if (ls) ls.cands.forEach((q, r) => { VZ.dot(ctx, geo.x(q.f, q.clip), geo.y(q.clip), 4.5, null, r === 0 ? '#ffd166' : '#bdb8ad'); ctx.fillStyle = '#d8d3c8'; ctx.textAlign = 'left'; ctx.fillText(String(r + 1), geo.x(q.f, q.clip) + 5, geo.y(q.clip) - 6); });
      const g = c.animFrame, cl = A.clip_id[g];
      if (SC.includes(cl)) { const x = geo.x(g, cl), y = geo.y(cl); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y - geo.rowH * 0.5); ctx.lineTo(x, y + geo.rowH * 0.5); ctx.stroke(); VZ.dot(ctx, x, y, 4, color); }
    }
    { const { ctx, w, h } = VZ.fitCanvas($(ids.zoom)); const g = c.animFrame, cl = A.clip_id[g];
      const x = VZ.drawZoomBase(ctx, w, h, cl, g, 45, starts[cl], stops[cl]);
      if (ls) ls.cands.forEach((q, r) => { if (q.clip === cl && Math.abs(q.f - g) <= 45) VZ.dot(ctx, x(q.f), h / 2, 4, null, r === 0 ? '#ffd166' : '#bdb8ad'); });
      const e = c.events[0]; if (e && simT - e.t < 3 && e.toClip === cl && Math.abs(e.to - g) <= 45) { ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.fillText('↓점프 도착', x(e.to), 7); }
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x(g), 3); ctx.lineTo(x(g), h - 3); ctx.stroke();
      ctx.fillStyle = VZ.INK; ctx.textAlign = 'left'; ctx.fillText('재생 위치 →1f/step', Math.min(w - 120, x(g) + 6), h - 7);
    }
    { const { ctx, w, h } = VZ.fitCanvas($(ids.cost));
      if (!ls) { ctx.fillStyle = VZ.MUTED; ctx.textAlign = 'left'; ctx.fillText('첫 검색 대기', 8, h / 2); }
      else if (ls.type === 'value') {               // ladder rungs scored by R + γV (− pose penalty)
        const rows = [{ name: `계속 ${lbl(ls.from)}`, p: ls.cur, isCur: true }, ...ls.cands.map((q, r) => ({ name: `#${r + 1} ${lbl(q.f)}`, p: q, f: q.f }))];
        const qs = rows.filter((r) => r.p).map((r) => r.p.Q), lo = Math.min(...qs, ls.thr), hi = Math.max(...qs, ls.thr), rg = (hi - lo) || 1;
        const L = 150, rh = (h - 22) / rows.length, Wb = w - L - 190;
        rows.forEach((r, i) => {
          const y = 4 + i * rh, picked = ls.jumped ? r.f === ls.to : r.isCur;
          ctx.fillStyle = picked ? VZ.INK : VZ.MUTED; ctx.textAlign = 'left'; ctx.fillText((picked ? '▶ ' : '  ') + r.name, 2, y + rh / 2);
          if (!r.p) { ctx.fillStyle = VZ.FAINT; ctx.fillText('V 없음 (클립 끝)', L, y + rh / 2); return; }
          ctx.fillStyle = picked ? color : '#3e6f69'; ctx.fillRect(L, y + rh * 0.18, Math.max(1, (r.p.Q - lo) / rg * Wb), rh * 0.64);
          ctx.fillStyle = picked ? VZ.INK : VZ.FAINT;
          ctx.fillText(`Q ${r.p.Q.toFixed(2)}  R ${r.p.R.toFixed(2)} γV ${r.p.gV.toFixed(1)}${r.p.P ? ' 포즈 −' + r.p.P.toFixed(2) : ''}`, w - 186, y + rh / 2);
        });
        if (isFinite(ls.thr)) { const x = L + (ls.thr - lo) / rg * Wb; ctx.strokeStyle = '#ffd166'; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(x, 2); ctx.lineTo(x, h - 18); ctx.stroke(); ctx.setLineDash([]); }
        ctx.fillStyle = VZ.MUTED; ctx.textAlign = 'left';
        ctx.fillText(`점수 = R + γV${c.lambdaPose ? ' − λ‖φ(i)−φ(j)‖²' : ''} · 후보 ${ls.nCand}개 (${c.cand === 'knn' ? 'kNN' : 'DB 전체'}) · 노란 점선 = 계속 + bias · ${ls.jumped ? '결과: 점프' : '결과: 유지'}`, 2, h - 8);
      } else {
        const rows = [{ name: `계속 ${lbl(ls.from)}`, p: ls.cur, isCur: true }, ...ls.cands.map((q, r) => ({ name: `#${r + 1} ${lbl(q.f)}`, p: q, f: q.f }))];
        const mx = Math.max(...rows.map((r) => (r.p ? r.p.total : 0))) * 1.08 || 1;
        const L = 150, rh = (h - 22) / rows.length, Wb = w - L - 70;
        const thr = isFinite(ls.curScore) && ls.curScore > 0 ? ls.curScore * ls.curScore : null;
        rows.forEach((r, i) => {
          const y = 4 + i * rh, picked = ls.jumped ? r.f === ls.to : r.isCur;
          ctx.fillStyle = picked ? VZ.INK : VZ.MUTED; ctx.textAlign = 'left'; ctx.fillText((picked ? '▶ ' : '  ') + r.name, 2, y + rh / 2);
          if (!r.p) { ctx.fillStyle = VZ.FAINT; ctx.fillText('클립 끝 근처: 강제 검색', L, y + rh / 2); return; }
          const pw = r.p.pose / mx * Wb, tw = r.p.traj / mx * Wb;
          ctx.fillStyle = picked ? '#bfbab0' : '#77736b'; ctx.fillRect(L, y + rh * 0.18, pw, rh * 0.64);
          ctx.fillStyle = picked ? color : '#9a5a37'; ctx.fillRect(L + pw, y + rh * 0.18, tw, rh * 0.64);
          ctx.fillStyle = VZ.INK; ctx.fillText(r.p.total.toFixed(2), L + pw + tw + 5, y + rh / 2);
        });
        if (thr !== null) { const x = L + thr / mx * Wb; ctx.strokeStyle = '#ffd166'; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(x, 2); ctx.lineTo(x, h - 18); ctx.stroke(); ctx.setLineDash([]); }
        ctx.fillStyle = VZ.MUTED; ctx.textAlign = 'left';
        const scope = ls.nCand ? ` · 후보 ${ls.nCand}개 (${c.cand === 'knn' ? 'kNN' : 'DB 전체'})` : '';
        ctx.fillText(`노란 점선 = (√현재비용 − bias)²${scope} · ${ls.jumped ? '결과: 점프' : '결과: 유지'}`, 2, h - 8);
      }
    }
    $(ids.log).innerHTML = c.events.slice(0, 14).map((e) => `<li>${e.t.toFixed(2)}s <b>${lbl(e.from)}</b> → <b>${lbl(e.to)}</b> · ${isFinite(e.curCost) ? e.curCost.toFixed(2) : '∞'} → ${e.newCost.toFixed(2)}</li>`).join('') || '<li>아직 점프 없음</li>';
  }

  // ---- tracking-target labelling (legends, panel box, HUD) ----
  let lastTargetKey = '';
  function hudTarget() {
    const t = R.target();
    if (t.kind === 'task') return `[목표: heading·속도] θ*=${Math.round(t.thetaStar * DEG)}° v*=${(t.vStar || 0).toFixed(1)}`;
    return t.kind === 'traj3' ? '[목표: spring 3점]' : '[목표 없음: passive]';
  }
  function updateTargetUI() {
    const t = R.target(), tx = targetText(t), key = JSON.stringify([tx, R.rung.id]);
    if (key === lastTargetKey) return; lastTargetKey = key;
    $('legL').innerHTML = '<b>추종 목표: spring 3점 궤적 τ̂</b><br><span class="sw red"></span>τ̂ (+0.33/0.66/1.0초) <span class="sw gray"></span>명령 방향 <span class="sw white"></span>현재 facing';
    $('legR').innerHTML = t.kind === 'traj3'
      ? '<b>추종 목표: spring 3점 궤적 τ̂ (MM과 같은 식)</b><br><span class="sw red"></span>τ̂ (+0.33/0.66/1.0초) <span class="sw gray"></span>명령 방향 <span class="sw white"></span>현재 facing'
      : t.kind === 'task'
        ? `<b>추종 목표: ${tx.tag}</b><br><span class="sw teal"></span>θ* (길이 ∝ v*)${t.lm > 0 ? ' · 이동 방향도 θ*' : ''} <span class="sw white"></span>현재 facing · 3점 궤적 목표 없음`
        : '<b>추종 목표 없음 (passive flow)</b><br><span class="sw gray"></span>명령 방향 <span class="sw white"></span>현재 facing';
    $('targetR').innerHTML = `<b>추종 목표</b>: ${tx.short}<br><code>${tx.formula}</code>`;
  }

  function drawInspectors() {
    updateTargetUI();
    const ls = mm.lastSearch;
    $('mmStats').textContent =
      `재생 ${lbl(mm.animFrame)}   속도 ${mm.speed.toFixed(2)} m/s   heading 오차 ${H.eMM.at(-1).toFixed(0)}°\n` +
      `다음 검색 ${Math.max(0, mm.searchTimer * 1000).toFixed(0)} ms   오프셋 ‖o‖ ${mm.offsetNorm.toFixed(3)} rad   ` +
      (ls ? `마지막 결정(${ls.t.toFixed(2)}s): ${ls.jumped ? '점프 → ' + lbl(ls.to) : '유지'}` : '');
    $('hudMM').textContent = `[목표: spring 3점]\n${lbl(mm.animFrame)}\n${mm.speed.toFixed(2)} m/s  err ${H.eMM.at(-1).toFixed(0)}°\n오프셋 ${mm.offsetNorm.toFixed(2)}`;
    drawMMSide(mm, { tl: 'mmTL', zoom: 'mmZoom', cost: 'mmCost', log: 'mmLog' }, VZ.MM_COLOR, 'mmFrames');

    if (R.kind === 'mm') {
      const c = R.ctrl, l2 = c.lastSearch;
      $('mfStats').textContent =
        `재생 ${lbl(c.animFrame)}   속도 ${c.speed.toFixed(2)} m/s   heading 오차 ${H.eMF.at(-1).toFixed(0)}°\n` +
        `다음 결정 ${Math.max(0, c.searchTimer * 1000).toFixed(0)} ms   오프셋 ‖o‖ ${c.offsetNorm.toFixed(3)} rad   ` +
        (l2 ? `마지막 결정(${l2.t.toFixed(2)}s): ${l2.jumped ? '점프 → ' + lbl(l2.to) : '유지'}` : '');
      $('hudMF').textContent = `${hudTarget()}\n${R.rung.step} · ${lbl(c.animFrame)}\n${c.speed.toFixed(2)} m/s  err ${H.eMF.at(-1).toFixed(0)}°\n오프셋 ${c.offsetNorm.toFixed(2)}`;
      drawMMSide(c, { tl: 'mfTL', zoom: 'mfZoom', cost: 'mfQ', log: 'mfLog' }, VZ.MF_COLOR, 'mfDom');
      const { ctx, w, h } = VZ.fitCanvas($('mfMix')); const cl = c.clipOf(c.animFrame);
      ctx.fillStyle = VZ.CLIP_COLORS[cl]; ctx.fillRect(0, 2, w, h - 4); ctx.fillStyle = '#111'; ctx.textAlign = 'left'; ctx.fillText(`${VZ.CLIP_SHORT[cl]} 100% (DB 프레임 재생)`, 4, h / 2);
      drawSeriesPanel(); return;
    }
    const d = mf.diag;
    const chosen = d.chosen >= 0 ? d.acts.find((a) => a.j === d.chosen) : d.acts[0];
    $('mfStats').textContent =
      `최근접 ${lbl(d.nearestG)} (d=${d.nearestD.toFixed(3)})   속도 ${mf.speed.toFixed(2)} m/s   heading 오차 ${H.eMF.at(-1).toFixed(0)}°\n` +
      `θc ${(d.theta * DEG).toFixed(0)}°   선택 ${d.chosen >= 0 ? `a(j=${d.chosen}: ${lbl(d.nbG[d.chosen])})` : 'passive a=w'}   R ${chosen.R.toFixed(3)}  γV ${chosen.gV.toFixed(2)}  Q ${chosen.Q.toFixed(2)}   [V: ${mf.variant.name}]`;
    $('hudMF').textContent = `${hudTarget()}\n${R.rung.step} · 최근접 ${lbl(d.nearestG)}\n${mf.speed.toFixed(2)} m/s  err ${H.eMF.at(-1).toFixed(0)}°\ndrift ${d.nearestD.toFixed(2)}`;
    // MF timeline
    const aW = d.chosenA;
    { const { ctx, w, h } = VZ.fitCanvas($('mfTL')); const geo = VZ.timelineGeom(w, h, starts, stops, SC); VZ.drawTimelineBase(ctx, w, h, geo);
      const fr = H.mfDom, n = fr.length;
      for (let i = Math.max(0, n - 150); i < n; i++) { const g = fr[i], c = A.clip_id[g]; ctx.globalAlpha = 0.12 + 0.6 * (i - (n - 150)) / 150; VZ.dot(ctx, geo.x(g, c), geo.y(c), 1.5, VZ.MF_COLOR); }
      ctx.globalAlpha = 1;
      d.nbG.forEach((g, l) => { const c = A.clip_id[g]; VZ.dot(ctx, geo.x(g, c), geo.y(c), 2 + 9 * Math.sqrt(aW[l]), VZ.MF_COLOR + 'cc', l === d.chosen ? '#ffd166' : null); });
      const g0 = d.nearestG, c0 = A.clip_id[g0]; VZ.dot(ctx, geo.x(g0, c0), geo.y(c0), 7, null, '#ffffff');
    }
    // MF zoom
    { const { ctx, w, h } = VZ.fitCanvas($('mfZoom')); const g = d.dominantG, c = A.clip_id[g];
      const x = VZ.drawZoomBase(ctx, w, h, c, g, 45, starts[c], stops[c]);
      let inWin = 0;
      d.nbG.forEach((q, l) => { if (A.clip_id[q] === c && Math.abs(q - g) <= 45) { inWin++; VZ.dot(ctx, x(q), h / 2, 2 + 7 * Math.sqrt(aW[l]), VZ.MF_COLOR + 'cc', l === d.chosen ? '#ffd166' : null); } });
      if (A.clip_id[d.nearestG] === c && Math.abs(d.nearestG - g) <= 45) VZ.dot(ctx, x(d.nearestG), h / 2, 6, null, '#fff');
      ctx.fillStyle = VZ.MUTED; ctx.textAlign = 'right'; ctx.fillText(`이 창 안의 이웃 ${inWin}/15`, w - 6, h - 7);
    }
    // MF action scores
    { const { ctx, w, h } = VZ.fitCanvas($('mfQ'));
      const acts = d.acts;
      if (acts.length === 1) { ctx.fillStyle = VZ.MUTED; ctx.textAlign = 'left'; ctx.fillText('passive: a = w (similarity weight 그대로, 선택 없음)', 6, 12); }
      const minQ = Math.min(...acts.map((a) => a.Q)), maxQ = Math.max(...acts.map((a) => a.Q)), rng = (maxQ - minQ) || 1;
      const rh = (h - 4) / 15, L = 132, Wb = w - L - 150;
      ctx.font = '10.5px ui-monospace, Menlo, monospace';
      for (let l = 0; l < 15; l++) {
        const y = 2 + l * rh, act = acts.find((a) => a.j === l), picked = l === d.chosen;
        ctx.fillStyle = '#3a3935'; ctx.fillRect(2, y + rh * 0.25, 30, rh * 0.5);
        ctx.fillStyle = VZ.MF_COLOR + '99'; ctx.fillRect(2, y + rh * 0.25, 30 * Math.min(1, d.w[l]), rh * 0.5);
        ctx.fillStyle = picked ? '#ffd166' : VZ.MUTED; ctx.textAlign = 'left'; ctx.fillText((picked ? '▶' : ' ') + lbl(d.nbG[l]), 36, y + rh / 2);
        if (!act) continue;
        const bw = Math.max(1, (act.Q - minQ) / rng * Wb);
        ctx.fillStyle = picked ? VZ.MF_COLOR : '#3e6f69'; ctx.fillRect(L, y + rh * 0.15, bw, rh * 0.7);
        ctx.fillStyle = picked ? VZ.INK : VZ.FAINT; ctx.fillText(`R ${act.R.toFixed(2)} γV ${act.gV.toFixed(1)}`, w - 146, y + rh / 2);
      }
    }
    // MF mixture
    { const { ctx, w, h } = VZ.fitCanvas($('mfMix')); let x = 0;
      d.mix.forEach((m, c) => { if (m <= 0) return; ctx.fillStyle = VZ.CLIP_COLORS[c]; ctx.fillRect(x, 2, m * w, h - 4); if (m > 0.12) { ctx.fillStyle = '#111'; ctx.textAlign = 'left'; ctx.fillText(`${VZ.CLIP_SHORT[c]} ${(m * 100).toFixed(0)}%`, x + 4, h / 2); } x += m * w; });
    }
    drawSeriesPanel();
  }

  function drawSeriesPanel() {
    const { ctx, w, h } = VZ.fitCanvas($('ts'));
    const L = 46, RM = 12, gap = 18, tMax = Math.max(10, simT), tMin = tMax - 10;
    const ph = [(h - 3 * gap - 30) * 0.3, (h - 3 * gap - 30) * 0.24, (h - 3 * gap - 30) * 0.24, (h - 3 * gap - 30) * 0.22];
    let y = 6; const pw = w - L - RM;
    VZ.drawSeries(ctx, L, y, pw, ph[0], [{ t: H.t, v: H.mMM, color: VZ.MM_COLOR, dash: [2, 3], width: 1.1 }, { t: H.t, v: H.mMF, color: VZ.MF_COLOR, dash: [2, 3], width: 1.1 },
      { t: H.t, v: H.eMM, color: VZ.MM_COLOR }, { t: H.t, v: H.eMF, color: VZ.MF_COLOR }],
      { tMin, tMax, yMin: 0, yMax: 180, unit: '°', title: '① |heading 오차| (실선) · |이동 방향 오차| (점선) — 공통 평가 지표, 명령 방향 기준', marks: H.marks });
    y += ph[0] + gap;
    VZ.drawSeries(ctx, L, y, pw, ph[1], [{ t: H.t, v: H.tgMM, color: VZ.MM_COLOR, dash: [4, 4], width: 1 }, { t: H.t, v: H.tgMF, color: VZ.MF_COLOR, dash: [4, 4], width: 1 },
      { t: H.t, v: H.sMM, color: VZ.MM_COLOR }, { t: H.t, v: H.sMF, color: VZ.MF_COLOR }],
      { tMin, tMax, yMin: 0, yMax: 5, unit: '', title: '② 속도 m/s (점선 = 각자의 목표)', marks: H.marks });
    y += ph[1] + gap;
    const offMax = Math.max(0.2, ...H.off), drMax = Math.max(0.5, ...H.drift);
    VZ.drawSeries(ctx, L, y, pw, ph[2], [{ t: H.t, v: H.off.map((v) => v / offMax), color: VZ.MM_COLOR }, { t: H.t, v: H.drift.map((v) => v / drMax), color: VZ.MF_COLOR }],
      { tMin, tMax, yMin: 0, yMax: 1, unit: '', title: `③ MM inertialization 오프셋 ‖o‖ (max ${offMax.toFixed(2)} rad) · 오른쪽 ${R.kind === 'mf' ? 'MF drift d(m,m̄)' : 'inertialization 오프셋'} (max ${drMax.toFixed(2)})`, marks: H.marks });
    // jump ticks on panel 3
    const X = (t) => L + (t - tMin) / (tMax - tMin) * pw;
    for (let i = 0; i < H.t.length; i++) if (H.t[i] >= tMin) {
      if (H.jump[i]) { ctx.fillStyle = VZ.MM_COLOR; ctx.fillRect(X(H.t[i]) - 0.5, y + ph[2] - 6, 1.5, 6); }
      if (H.jumpR[i]) { ctx.fillStyle = VZ.MF_COLOR; ctx.fillRect(X(H.t[i]) - 0.5, y + ph[2] - 12, 1.5, 6); }
    }
    y += ph[2] + gap;
    // panel 4: clip bands
    ctx.strokeStyle = VZ.GRID; ctx.strokeRect(L, y, pw, ph[3]);
    ctx.fillStyle = VZ.MUTED; ctx.textAlign = 'right'; ctx.fillText('MM', L - 4, y + ph[3] * 0.25); ctx.fillText(R.kind === 'mf' ? 'MF' : '오른쪽', L - 4, y + ph[3] * 0.75);
    const half = ph[3] / 2 - 1, sw = pw / 300 + 0.6;
    for (let i = 0; i < H.t.length; i++) {
      if (H.t[i] < tMin) continue; const x = X(H.t[i]) - sw / 2;
      ctx.fillStyle = VZ.CLIP_COLORS[H.clipMM[i]] || '#888'; ctx.fillRect(x, y + 1, sw, half);
      if (H.jump[i]) { ctx.fillStyle = '#fff'; ctx.fillRect(x, y + 1, 1.5, half); }
      let yy = y + half + 2;
      H.mix[i].forEach((m, c) => { if (m <= 0) return; ctx.fillStyle = VZ.CLIP_COLORS[c]; ctx.fillRect(x, yy, sw, m * half); yy += m * half; });
      if (H.jumpR[i]) { ctx.fillStyle = '#fff'; ctx.fillRect(x, y + half + 2, 1.5, half); }
    }
    ctx.fillStyle = VZ.MUTED; ctx.textAlign = 'left'; ctx.fillText(`④ 출처 클립: MM = 재생 중인 클립(흰 틱 = 점프) · 오른쪽 = ${R.kind === 'mf' ? '이웃 가중치의 클립별 혼합' : '재생 중인 클립'}`, L + 4, y - 7);
    VZ.legend(ctx, L, h - 9, [{ label: 'Motion Matching', color: VZ.MM_COLOR }, { label: `오른쪽: ${R.rung.step} ${R.rung.label}`, color: VZ.MF_COLOR },
      ...VZ.CLIP_SHORT.map((s, c) => ({ label: s, color: VZ.CLIP_COLORS[c] }))]);
  }

  // ---- render loop ----
  const _q0 = new THREE.Quaternion(), _q1 = new THREE.Quaternion(), _qi = new THREE.Quaternion();
  function interp(a, b, t) {
    if (!a) return b; const r = new Float64Array(36);
    for (let i = 0; i < 3; i++) r[i] = a[i] + (b[i] - a[i]) * t;
    _q0.set(a[4], a[5], a[6], a[3]); _q1.set(b[4], b[5], b[6], b[3]); _qi.slerpQuaternions(_q0, _q1, t);
    r[3] = _qi.w; r[4] = _qi.x; r[5] = _qi.y; r[6] = _qi.z;
    for (let i = 7; i < 36; i++) r[i] = a[i] + (b[i] - a[i]) * t;
    return r;
  }
  function updateWorld(w, q, ghostQ) {
    placeRobot(w.robot, q); placeRobot(w.ghost, ghostQ);
    const goal = new THREE.Vector3(q[0], q[1], 0.8);
    if (w.target.distanceTo(goal) > 2.5) w.target.copy(goal); else w.target.lerp(goal, 0.18);   // snap after reset / fast-forward
    w.sun.position.set(w.target.x + 4, w.target.y - 6, 8); w.sun.target.position.set(w.target.x, w.target.y, 0);
    const pts = w.trailPts, n = pts.length / 3; w.trailPos.set(pts); w.trailGeo.setDrawRange(0, n); w.trailGeo.attributes.position.needsUpdate = true;
  }
  function frame() {
    const now = performance.now() / 1000;
    if (playing) { acc += Math.min(now - last, 0.1) * timeScale; while (acc >= DT) { simStep(); acc -= DT; } }
    last = now;
    const a = playing ? acc / DT : 1;
    const qMM = interp(prevMM, curMM, a), qMF = interp(prevMF, curMF, a);
    const vc = visCur, vp = visPrev || visCur;
    const L2 = (p, q) => [p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a];
    updateWorld(W.mm, qMM, interp(vp.gMM, vc.gMM, a)); updateWorld(W.mf, qMF, interp(vp.gMF, vc.gMF, a));
    for (const [w, cur, prev] of [[W.mm, vc.fMM, vp.fMM], [W.mf, vc.fR, vp.fR]]) {
      const on = !!cur && (ghostMode === 'rollout' || ghostMode === 'cont');
      w.path.visible = on;
      w.future.forEach((g, k) => { g.root.visible = on; if (on) placeRobot(g, interp(prev && prev.poses[k], cur.poses[k], a)); });
      w.marks.forEach((m, k) => { m.visible = on; if (on) { const p = cur.path[[9, 19, 29][k]]; m.position.x = p[0]; m.position.y = p[1]; } });
      if (on) {
        const pos = w.pathGeo.attributes.position, root = w === W.mm ? vc.mmRoot : vc.rRoot;
        pos.setXYZ(0, root[0], root[1], 0.015);
        cur.path.forEach((p, i) => pos.setXYZ(i + 1, p[0], p[1], 0.015));
        pos.needsUpdate = true; w.pathGeo.setDrawRange(0, cur.path.length + 1); w.path.computeLineDistances();
      }
    }
    // MM gizmo
    for (let k = 0; k < 3; k++) {
      const p = L2(vp.T[k], vc.T[k]), dir = L2(vp.D[k], vc.D[k]); gizS[k].position.set(p[0], p[1], 0.05);
      vP.set(p[0], p[1], 0.05); vC.set(p[0] + 0.3 * dir[0], p[1] + 0.3 * dir[1], 0.05);
      vM.addVectors(vP, vC).multiplyScalar(0.5); gizK[k].position.copy(vM); vD.subVectors(vC, vP).normalize(); gizK[k].quaternion.setFromUnitVectors(_yA, vD); gizK[k].scale.set(1, vP.distanceTo(vC), 1);
    }
    for (let k = 0; k < 3; k++) {
      const tr = vc.TR, tp = vp.TR || vc.TR, on = !!tr;
      gizSR[k].visible = gizKR[k].visible = on; if (!on) continue;
      const p = L2(tp.p[k], tr.p[k]), dir = L2(tp.d[k], tr.d[k]); gizSR[k].position.set(p[0], p[1], 0.05);
      vP.set(p[0], p[1], 0.05); vC.set(p[0] + 0.3 * dir[0], p[1] + 0.3 * dir[1], 0.05);
      vM.addVectors(vP, vC).multiplyScalar(0.5); gizKR[k].position.copy(vM); vD.subVectors(vC, vP).normalize(); gizKR[k].quaternion.setFromUnitVectors(_yA, vD); gizKR[k].scale.set(1, vP.distanceTo(vC), 1);
    }
    const mr = L2(vp.mmRoot, vc.mmRoot), my = vp.mmYaw + wrap(vc.mmYaw - vp.mmYaw) * a;
    arrDesMM.position.set(mr[0], mr[1], 0.04); arrDesMM.setDirection(new THREE.Vector3(Math.cos(desYaw), Math.sin(desYaw), 0));
    arrCurMM.position.set(mr[0], mr[1], 0.06); arrCurMM.setDirection(new THREE.Vector3(Math.cos(my), Math.sin(my), 0));
    const rp = L2(vp.rRoot, vc.rRoot), ry = vp.rYaw + wrap(vc.rYaw - vp.rYaw) * a, tR = vc.tR || { kind: 'none' };
    arrDes.visible = tR.kind === 'task'; arrCmdR.visible = tR.kind !== 'task';
    if (tR.kind === 'task') {
      arrDes.position.set(rp[0], rp[1], 0.045); arrDes.setDirection(new THREE.Vector3(Math.cos(tR.thetaStar), Math.sin(tR.thetaStar), 0));
      const len = 0.35 + 0.3 * (tR.vStar || 0); arrDes.setLength(len, Math.min(0.2, len * 0.4), 0.11);
    }
    arrCmdR.position.set(rp[0], rp[1], 0.04); arrCmdR.setDirection(new THREE.Vector3(Math.cos(desYaw), Math.sin(desYaw), 0));
    arrCur.position.set(rp[0], rp[1], 0.06); arrCur.setDirection(new THREE.Vector3(Math.cos(ry), Math.sin(ry), 0));
    // jump ring / flash (sim-time based so slow motion shows them longer)
    if (ringT >= 0 && ringT < 0.6) { ring.visible = true; ring.position.x = qMM[0]; ring.position.y = qMM[1]; ring.scale.setScalar(1 + ringT * 2.5); ring.material.opacity = 0.9 * (1 - ringT / 0.6); } else ring.visible = false;
    $('flash').style.opacity = flashT >= 0 && flashT < 0.5 ? 1 : 0;
    if (ringRT >= 0 && ringRT < 0.6) { ringR.visible = true; ringR.position.x = qMF[0]; ringR.position.y = qMF[1]; ringR.scale.setScalar(1 + ringRT * 2.5); ringR.material.opacity = 0.9 * (1 - ringRT / 0.6); } else ringR.visible = false;
    $('flashR').style.opacity = flashRT >= 0 && flashRT < 0.5 ? 1 : 0;

    const Wd = view.clientWidth, Hd = view.clientHeight;
    if (renderer.domElement.width !== Math.round(Wd * renderer.getPixelRatio()) || renderer.domElement.height !== Math.round(Hd * renderer.getPixelRatio())) renderer.setSize(Wd, Hd, false);
    renderer.domElement.style.width = '100%'; renderer.domElement.style.height = '100%';
    const half = Math.floor(Wd / 2);
    renderer.setScissorTest(true);
    for (const [w, x0, ww] of [[W.mm, 0, half], [W.mf, half, Wd - half]]) {
      w.cam.aspect = ww / Hd; w.cam.updateProjectionMatrix(); placeCam(w);
      renderer.setViewport(x0, 0, ww, Hd); renderer.setScissor(x0, 0, ww, Hd); renderer.render(w.scene, w.cam);
    }
    requestAnimationFrame(frame);
  }
  addEventListener('resize', () => { if (!playing) drawInspectors(); });
  resetAll();
  frame();
  window.__demo = { mm, mf, R: () => R, H: () => H, startScenario, simStep, togglePlay, setRung };
  // URL options: ?scenario=0..3 starts a scenario; &speed=0.25 sets the time scale
  const qs = new URLSearchParams(location.search);
  if (qs.has('speed')) { timeScale = +qs.get('speed') || 1; $('sSpeed').value = String(timeScale); }
  (async () => {                         // URL options run in order (setRung may load a value table first)
    if (qs.has('ghost')) { ghostMode = qs.get('ghost'); $('sGhostMode').value = ghostMode; applyToggles(); }
    if (qs.has('rung')) await setRung(qs.get('rung'));
    if (qs.has('scenario')) { $('sScen').value = qs.get('scenario'); startScenario(+qs.get('scenario')); }
    // ?ff=N fast-forwards N steps (e.g. to inspect a moment of a scenario); &pause pauses afterwards
    if (qs.has('ff')) { for (let i = 0; i < (+qs.get('ff') || 0); i++) simStep(); }
    if (qs.has('pause') && playing) togglePlay();
    if (qs.has('batch')) runBatch();                       // ?batch runs the random-20 evaluation on load
  })();
}

boot().catch((e) => { $('bootMsg').textContent = '오류: ' + e.message; console.error(e); });
