// MF -> MM ladder (greedy.html steps applied cumulatively).
// HybridController = MM-style controller (DB playback, inertialization, MM root) whose decision step can
// use MF's local k-NN candidates and/or MF's reward + learned V instead of MM's trajectory cost.

import { MMController } from './mmctl.js';
import { quat } from './quat.js';
import { rollout, clipContinuation } from './predict.js';

const VD = 38, FPS = 30;
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };

export class HybridController extends MMController {
  constructor(mmMeta, A, mf, opts = {}) {
    super(mmMeta, A);
    this.mf = mf; this.cand = 'knn'; this.score = 'value'; this.biasV = 0.02; this.lambdaPose = 0;
    Object.assign(this, opts);
    this.globalTraj = []; for (const [, rs, re] of this.search) for (let f = rs; f < re - this.H; f++) this.globalTraj.push(f);
    this.globalVal = Array.from(mf.vidx).filter((g) => mf.g2v[g + 1] >= 0);
    this.sBin = 0; this.sDes = 0;
  }
  setTask(gait) { this.sBin = gait; this.sDes = this.mf.speeds[gait]; }
  _pose(i, j) { const X = this.X; let s = 0; for (let k = 0; k < 15; k++) { const d = X[i * 27 + k] - X[j * 27 + k]; s += d * d; } return s; }
  // MF reward of moving to f+1 (+ gamma V(f+1)), optionally minus a pose-continuity penalty (greedy.html step 4)
  _qParts(f, theta, cur, Xq) {
    const mf = this.mf, v = mf.vel, o = f * VD, dyaw = v[o + 37], spd = Math.hypot(v[o + 35], v[o + 36]) * FPS;
    const nx = mf.g2v[f + 1]; if (nx < 0) return null;
    const th2 = wrap(theta - dyaw);
    let R;
    if (Xq) { const p = this._parts(Xq, f); R = -(mf.poseW * p.pose + p.traj); }   // "MM cost" variant: MM's matching cost
    else {
      const em = this.sDes > 0 ? Math.abs(wrap(theta - Math.atan2(v[o + 36], v[o + 35]))) : 0;
      R = -(Math.abs(th2) + mf.lambdaS * Math.abs(spd - this.sDes) + mf.lambdaM * em);
    }
    const gV = mf.gamma * mf._valueAt([nx], [1], th2, this.sBin);
    const P = this.lambdaPose > 0 && f !== cur ? this.lambdaPose * this._pose(cur, f) : 0;
    return { R, gV, P, Q: R + gV - P };
  }
  _candidates(cur) {
    const mf = this.mf, vi = mf.g2v[cur];
    if (this.cand === 'knn' && vi >= 0) return Array.from({ length: mf.K }, (_, q) => mf.vidx[mf.G[vi * mf.KG + q]]);
    return this.score === 'traj' ? this.globalTraj : this.globalVal;
  }
  _search() {
    const cur = this.animFrame, TK = 5, cands = this._candidates(cur), top = [];
    const insert = (item, key, asc) => {
      let p = top.length; while (p > 0 && (asc ? top[p - 1][key] > item[key] : top[p - 1][key] < item[key])) p--;
      if (p < TK) { top.splice(p, 0, item); if (top.length > TK) top.pop(); }
    };
    if (this.score === 'traj') {
      const Xq = this._runtimeFeatures(quat.yaw(this.rootYaw));
      const okF = (f) => f < this.stops[this.clipOf(f)] - this.H;
      const curParts = okF(cur) ? this._parts(Xq, cur) : null;
      const curScore = curParts ? Math.sqrt(curParts.total) - this.CURRENT_BIAS : Infinity;
      for (const f of cands) { if (okF(f)) insert({ f, clip: this.clipOf(f), ...this._parts(Xq, f) }, 'total', true); }
      const best = top[0], jumped = !!best && curScore > 0 && best.total < curScore * curScore && best.f !== cur;
      this.lastSearch = { type: 'traj', t: this.t, from: cur, fromClip: this.clipOf(cur), cur: curParts, curScore, cands: top, jumped, to: jumped ? best.f : cur, nCand: cands.length };
      if (jumped) this._jump(cur, best.f, curParts ? curParts.total : NaN, best.total);
    } else {
      const theta = wrap(Math.atan2(this.desiredDir[1], this.desiredDir[0]) - this.rootYaw);
      const mmc = this.mf.rewardKind === 'mmcost', Xq = mmc ? this._runtimeFeatures(quat.yaw(this.rootYaw)) : null;
      const okF = (f) => !mmc || f < this.stops[this.clipOf(f)] - this.H;      // MM's own search range for its cost
      const curQ = this.mf.g2v[cur] >= 0 && okF(cur) ? this._qParts(cur, theta, cur, Xq) : null;
      for (const f of (mmc && this.cand !== 'knn' ? this.globalTraj : cands)) { if (!okF(f)) continue; const q = this._qParts(f, theta, cur, Xq); if (q) insert({ f, clip: this.clipOf(f), ...q }, 'Q', false); }
      const thr = curQ ? curQ.Q + this.biasV : -Infinity, best = top[0];
      const jumped = !!best && best.f !== cur && best.Q > thr;
      this.lastSearch = { type: 'value', t: this.t, from: cur, fromClip: this.clipOf(cur), cur: curQ, thr, cands: top, jumped, to: jumped ? best.f : cur, nCand: cands.length };
      if (jumped) this._jump(cur, best.f, curQ ? curQ.Q : NaN, best.Q);
    }
  }
}

// cumulative steps of greedy.html; `kind` decides how the right-hand panel is drawn
export const RUNGS = [
  { id: 'mf', step: '0', label: 'MF (논문 그대로)', kind: 'mf', mf: { policy: 'value', oneHot: false, pullChosen: false, delta: 0.1 },
    desc: '매 프레임 kNN 15개의 볼록결합 action 중 R+γV 최대를 고르고, 이웃 velocity 블렌드를 적분합니다. 점프가 없습니다.' },
  { id: 'snap', step: '1+2', label: 'one-hot + 고른 프레임으로 snap', kind: 'mf', mf: { policy: 'value', oneHot: true, pullChosen: true, delta: 1 },
    desc: '이웃 하나만 골라 그 다음 DB 프레임으로 순간이동합니다(m_{t+1} = m_{j+1}). 아직 inertialization이 없어서 떨립니다.' },
  { id: 'idx', step: '3', label: 'DB 재생 + inertialization · kNN·V · 매 프레임', kind: 'mm', h: { cand: 'knn', score: 'value', SEARCH_TIME: 1 / 30 },
    desc: '상태가 DB 인덱스가 되고, 화면은 inertialization으로 매끄럽게 합니다. 후보는 여전히 kNN 15개, 점수는 R+γV, 매 프레임 결정합니다.' },
  { id: 'commit', step: '7', label: '+ 0.15초마다 결정 (commit)', kind: 'mm', h: { cand: 'knn', score: 'value', SEARCH_TIME: 0.15 },
    desc: '결정 사이에는 클립을 그대로 재생합니다. 점프가 초당 25번에서 약 6번으로 줄어듭니다.' },
  { id: 'localmm', step: '5+6', label: '+ V 대신 1초 궤적 비용 (kNN 안의 MM)', kind: 'mm', h: { cand: 'knn', score: 'traj', SEARCH_TIME: 0.15 },
    desc: 'V를 버리고 MM의 궤적 비용(φ + τ)으로 고릅니다. 후보가 kNN뿐이라 오히려 나빠집니다. V를 버리려면 전역 점프가 함께 필요합니다.' },
  { id: 'mm', step: '4', label: '+ 후보를 DB 전체로 = MM', kind: 'mm', h: { cand: 'global', score: 'traj', SEARCH_TIME: 0.15 },
    desc: '후보를 DB 전체로 넓히면 왼쪽 MM과 프레임 단위로 같아집니다(두 화면이 똑같이 움직임).' },
  { id: 'mmv', step: '곁가지', label: '전역 후보 + V (포즈 항 없음)', kind: 'mm', h: { cand: 'global', score: 'value', SEARCH_TIME: 0.15 },
    desc: 'MM의 전역 점프에 MF의 R+γV 점수를 씁니다. 지표는 좋지만 포즈 연속성 항이 없어서 큰 점프가 잦습니다.' },
  { id: 'mfmmc', step: "0'", label: 'MF · reward = MM 매칭 비용', kind: 'mf', variant: 'mmcost', mf: { policy: 'value', oneHot: false, pullChosen: false, delta: 0.1 },
    desc: 'MF 그대로이되 reward를 MM의 매칭 비용(포즈 φ + 1초 궤적 τ, 같은 feature·같은 spring)으로 바꾸고 V를 다시 학습했습니다. 목표가 MM과 같아서 기계(국소 블렌딩 + V vs 전역 점프)의 차이만 남습니다.' },
  { id: 'mfmmt', step: "0''", label: 'MF · reward = MM 궤적 비용만 (포즈 항 제외)', kind: 'mf', variant: 'mmtraj', mf: { policy: 'value', oneHot: false, pullChosen: false, delta: 0.1 },
    desc: "0'에서 포즈 항을 뺀 것입니다. MM은 포즈 비용을 점프할 때 한 번만 내지만 MF는 매 프레임 누적하므로, 포즈 항이 '바뀌지 말라'는 관성 벌점으로 변합니다. 그 효과를 분리해서 봅니다." },
  { id: 'mmvmmc', step: '곁가지', label: 'MM + V (MM 비용으로 학습한 장기 가치)', kind: 'mm', variant: 'mmcost', h: { cand: 'global', score: 'value', SEARCH_TIME: 0.15 },
    desc: 'MM과 완전히 같은 비용으로 고르되, 1초 너머의 결과를 V로 더합니다: −c(i,j) + γV(j+1). 목표가 같을 때 "장기 가치"만의 효과를 봅니다.' },
  { id: 'mmvp', step: '곁가지', label: '전역 후보 + V + 포즈 항 (λ=0.1)', kind: 'mm', h: { cand: 'global', score: 'value', SEARCH_TIME: 0.15, lambdaPose: 0.1 },
    desc: '위에 greedy.html 4단계의 포즈 벌점 −λ‖φ(i)−φ(j)‖²를 더합니다. 점프 크기를 MM 수준으로 줄이면서 V의 이점이 남는지 봅니다.' },
];

// What a controller is trying to follow ("tracking target"):
//   'task'  : heading θ* (= command direction) + speed v* (+ movement direction if λ_m > 0), scored by R(+γV)
//   'traj3' : MM's spring/damper 3-point future trajectory τ̂ (+0.33/0.66/1.0 s positions + facings)
//   'none'  : passive flow (no objective)
export function rungTarget(rung, variants) {
  const v = rung.variant ? variants.find((x) => x.name === rung.variant) : null;
  if (rung.kind === 'mm') return (rung.h.score === 'traj' || (v && v.reward === 'mmcost')) ? 'traj3' : 'task';
  return v && v.reward === 'mmcost' ? 'traj3' : 'task';
}
export function targetText(t) {
  if (!t || t.kind === 'none') return { tag: '없음', short: '목표 없음 (passive flow)', formula: 'a = w (similarity weight 그대로)' };
  if (t.kind === 'traj3') {
    const f = t.mmCost ? 'MM 비용 ‖x̂ − x_j‖² = ‖φ(i)−φ(j)‖² + ‖τ̂ − τ(j)‖²'
      : `R = −(${t.pose ? 'Σ a_l‖φ̄ − φ_l‖² + ' : ''}‖τ̂ − Σ a_l τ_l‖²)`;
    return { tag: 'spring 3점', short: 'MM과 같은 spring 3점 궤적 τ̂ (+0.33/0.66/1.0초 위치·방향)' + (t.V ? ' + 장기 가치 V' : ''), formula: f + (t.V ? ' + γV' : '') };
  }
  const lm = t.lm > 0;
  return { tag: lm ? 'heading·속도·이동방향' : 'heading·속도', short: `heading θ* + 속도 v*${lm ? ' + 이동 방향' : ''} (명령 방향·명령 속도)` + (t.V ? ' + 장기 가치 V' : ''),
    formula: `R = −(|θ* − ψ'| + ${t.ls}|v − v*|${lm ? ` + ${t.lm}|θ* − θ_move|` : ''})` + (t.V ? ' + γV' : '') };
}

// uniform wrapper for the right-hand controller (also an agent for evaluate.runTrial)
export function makeRight(rung, { mmMeta, A, mf }) {
  if (rung.kind === 'mf') {
    Object.assign(mf, rung.mf);
    const onehot = () => mf.diag ? mf.diag.mix : [];
    return {
      kind: 'mf', rung, ctrl: mf,
      reset: (g) => mf.reset(g),
      step: (cmd) => mf.step(cmd.dir, cmd.gait),
      yaw: () => mf.rootYaw, speed: () => mf.speed, vel: () => mf.velWorld, pos: () => mf.rootPos,
      qpos: () => mf.qpos(), ghost: () => mf.ghostQpos(mf.diag ? mf.diag.nearestG : 30),
      cont: () => (mf.diag ? mf.diag.nearestD : 0), mix: onehot, dom: () => (mf.diag ? mf.diag.dominantG : 30),
      clip: () => A.clip_id[mf.diag ? mf.diag.nearestG : 30], jumped: () => false,
      target: () => (mf.policy === 'passive' ? { kind: 'none' }
        : mf.rewardKind === 'mmcost' ? { kind: 'traj3', pose: (mf.poseW ?? 1) > 0, V: mf.policy === 'value' }
          : { kind: 'task', ls: mf.lambdaS, lm: mf.lambdaM, V: mf.policy === 'value', thetaStar: mf.desiredYaw, vStar: mf.sDesCur ?? 0 }),
      targets: () => (mf.rewardKind === 'mmcost' && mf.policy !== 'passive' && mf.Tpos ? { p: mf.Tpos, d: mf.Tdir } : null),
      predictRollout: (cmd) => rollout(mf.cloneForRollout(), (c) => c.step(cmd.dir, cmd.gait)),
      predictCont: () => clipContinuation(A, mf.diag ? mf.diag.dominantG : 30, mf.rootPos, mf.rootYaw),
    };
  }
  const h = new HybridController(mmMeta, A, mf, rung.h);
  return {
    kind: 'mm', rung, ctrl: h,
    reset: (g) => h.reset(g),
    step: (cmd) => { h.setTask(cmd.gait); const s = mf.speeds[cmd.gait]; return h.step(cmd.dir && s > 0 ? [cmd.dir[0] * s, cmd.dir[1] * s, 0] : [0, 0, 0], [0, 0, 0]); },
    yaw: () => h.rootYaw, speed: () => h.speed, vel: () => [h.rootVel[0], h.rootVel[1]], pos: () => h.rootPos,
    qpos: () => h.qpos(true), ghost: () => h.qpos(false),
    cont: () => h.offsetNorm, mix: () => { const m = new Array(A.starts.length).fill(0); m[h.clipOf(h.animFrame)] = 1; return m; }, dom: () => h.animFrame,
    clip: () => h.clipOf(h.animFrame), jumped: () => h.justJumped,
    target: () => (h.score === 'traj' ? { kind: 'traj3', mmCost: true, V: false }
      : mf.rewardKind === 'mmcost' ? { kind: 'traj3', mmCost: true, V: true }
        : { kind: 'task', ls: mf.lambdaS, lm: mf.lambdaM, V: true, thetaStar: Math.atan2(h.desiredDir[1], h.desiredDir[0]), vStar: h.sDes }),
    targets: () => ((h.score === 'traj' || mf.rewardKind === 'mmcost') ? { p: h.Tpos, d: h.Tdir } : null),
    predictRollout: (cmd) => rollout(h.cloneForRollout(), (c) => { c.setTask(cmd.gait); const s = mf.speeds[cmd.gait]; return c.step(cmd.dir && s > 0 ? [cmd.dir[0] * s, cmd.dir[1] * s, 0] : [0, 0, 0], [0, 0, 0]); }),
    predictCont: () => clipContinuation(A, h.animFrame, h.rootPos, h.rootYaw),
  };
}
