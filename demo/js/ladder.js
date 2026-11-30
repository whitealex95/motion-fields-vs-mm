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

// Controllers selectable on the right.
//  group 'ladder': MF (0) -> MM (5); each rung keeps every change of the previous one and adds one more.
//                  `ref` = the matching step(s) of the derivation page greedy.html (its numbering differs).
//  group 'goal'  : off-ladder experiment, MF with MM's matching cost as reward (same target as MM).
//  group 'value' : off-ladder experiment, MM's global jumps scored with MF's learned long-term value V.
export const LADDER_LAST = 5;
export const GROUPS = {
  ladder: { name: 'MF → MM 사다리', note: 'MF 원본(0)에서 출발해 한 번에 한 가지씩 바꾸어 MM(5)에 도달합니다. 각 단계는 앞 단계의 변경을 모두 포함합니다.' },
  goal: { name: '추가 실험 · MF에 MM과 같은 목표', note: '사다리 밖 실험입니다. MF는 그대로 두고 reward만 MM의 매칭 비용으로 바꿔, 목표 차이를 없앤 뒤 방법 차이만 봅니다.' },
  value: { name: '추가 실험 · MM에 MF의 V 붙이기', note: '사다리 밖 실험입니다. MM의 전역 점프는 그대로 두고, 고르는 점수에 MF가 학습한 장기 가치 V를 씁니다.' },
};
export const RUNGS = [
  { id: 'mf', group: 'ladder', n: 0, short: 'MF 원본', label: 'MF 원본 (논문 그대로)', ref: '', kind: 'mf', mf: { policy: 'value', oneHot: false, pullChosen: false, delta: 0.1 },
    change: '출발점입니다. 논문의 Motion Fields 그대로입니다.',
    desc: '매 프레임 kNN 15개 이웃을 섞은 action 중 R+γV가 가장 큰 것을 고르고, 이웃들의 velocity를 섞어 적분합니다. 점프가 없습니다.' },
  { id: 'snap', group: 'ladder', n: 1, short: '이웃 하나 + snap', label: '이웃 하나만 골라 그 프레임으로 이동', ref: '1·2', kind: 'mf', mf: { policy: 'value', oneHot: true, pullChosen: true, delta: 1 },
    change: '여러 이웃을 섞던 action을 이웃 하나만 고르는 것(one-hot)으로 바꾸고, 섞은 velocity를 적분하는 대신 고른 이웃의 다음 DB 프레임으로 바로 옮깁니다(snap, m<sub>t+1</sub> = m<sub>j+1</sub>).',
    desc: '아직 inertialization이 없어서 매 프레임 이웃 사이를 건너뛰며 떨립니다.' },
  { id: 'idx', group: 'ladder', n: 2, short: 'DB 재생', label: 'DB 클립 재생 + inertialization', ref: '3', kind: 'mm', h: { cand: 'knn', score: 'value', SEARCH_TIME: 1 / 30 },
    change: '상태를 "DB 프레임 번호"로 바꿔 클립을 그대로 재생하고, 건너뛸 때 생기는 포즈 차이는 inertialization으로 부드럽게 지웁니다.',
    desc: '후보(kNN 15개), 점수(R+γV), 매 프레임 결정은 그대로입니다.' },
  { id: 'commit', group: 'ladder', n: 3, short: '0.15초마다 결정', label: '0.15초마다만 결정', ref: '7', kind: 'mm', h: { cand: 'knn', score: 'value', SEARCH_TIME: 0.15 },
    change: '매 프레임 대신 0.15초마다 결정하고, 그 사이에는 클립을 그대로 재생합니다.',
    desc: '점프가 초당 약 25번에서 약 6번으로 줄어듭니다.' },
  { id: 'localmm', group: 'ladder', n: 4, short: '궤적 비용', label: 'V 대신 MM의 1초 궤적 비용으로 선택', ref: '5·6', kind: 'mm', h: { cand: 'knn', score: 'traj', SEARCH_TIME: 0.15 },
    change: '점수를 R+γV에서 MM의 매칭 비용(포즈 φ + 1초 궤적 τ)으로 바꿉니다. 추종 목표도 heading·속도에서 spring 3점 궤적으로 바뀝니다.',
    desc: '후보가 아직 kNN 15개뿐이라 오히려 나빠집니다. V를 버리려면 다음 단계의 전역 후보가 함께 필요합니다.' },
  { id: 'mm', group: 'ladder', n: 5, short: '전역 후보 = MM', label: '후보를 DB 전체로 넓힘 = MM', ref: '4', kind: 'mm', h: { cand: 'global', score: 'traj', SEARCH_TIME: 0.15 },
    change: '후보를 kNN 15개에서 DB 전체로 넓힙니다.',
    desc: '이제 왼쪽 MM과 프레임 단위로 같습니다. 두 화면이 똑같이 움직입니다.' },
  { id: 'mfmmc', group: 'goal', short: 'MF + MM 비용', label: 'MF + reward = MM 매칭 비용', variant: 'mmcost', kind: 'mf', mf: { policy: 'value', oneHot: false, pullChosen: false, delta: 0.1 },
    change: 'MF 원본(사다리 0)에서 reward만 MM의 매칭 비용(포즈 φ + 1초 궤적 τ, 같은 feature·같은 spring)으로 바꾸고 V를 다시 학습했습니다.',
    desc: '목표가 MM과 같아서 방법(국소 블렌딩 + V vs 전역 점프)의 차이만 남습니다.' },
  { id: 'mfmmt', group: 'goal', short: 'MF + 궤적 비용만', label: 'MF + reward = MM 궤적 비용만 (포즈 항 제외)', variant: 'mmtraj', kind: 'mf', mf: { policy: 'value', oneHot: false, pullChosen: false, delta: 0.1 },
    change: '바로 위 실험(MF + MM 비용)에서 포즈 항을 뺐습니다.',
    desc: "MM은 포즈 비용을 점프할 때 한 번만 내지만 MF는 매 프레임 누적하므로, 포즈 항이 '바뀌지 말라'는 관성 벌점이 됩니다. 그 효과를 분리해서 봅니다." },
  { id: 'mmv', group: 'value', short: '전역 + V', label: 'MM 전역 점프 + V로 선택', kind: 'mm', h: { cand: 'global', score: 'value', SEARCH_TIME: 0.15 },
    change: '사다리 5(= MM)에서 점수만 MM 비용 대신 MF의 R+γV(heading·속도 reward)로 바꿉니다. 포즈 연속성 항은 없습니다.',
    desc: '지표는 좋지만 포즈 연속성 항이 없어서 큰 점프가 잦습니다.' },
  { id: 'mmvp', group: 'value', short: '전역 + V + 포즈', label: 'MM 전역 점프 + V + 포즈 벌점 (λ=0.1)', kind: 'mm', h: { cand: 'global', score: 'value', SEARCH_TIME: 0.15, lambdaPose: 0.1 },
    change: '바로 위 실험(전역 + V)에 포즈 벌점 −λ‖φ(i)−φ(j)‖²를 더합니다.',
    desc: '점프 크기를 MM 수준으로 줄이면서 V의 이점이 남는지 봅니다.' },
  { id: 'mmvmmc', group: 'value', short: 'MM 비용 + V', label: 'MM + V (MM 비용으로 학습한 V)', variant: 'mmcost', kind: 'mm', h: { cand: 'global', score: 'value', SEARCH_TIME: 0.15 },
    change: 'MM과 완전히 같은 비용으로 고르되, 1초 너머의 결과를 V로 더합니다: −c(i,j) + γV(j+1).',
    desc: '목표가 같을 때 "장기 가치"만의 효과를 봅니다.' },
];
// short tag used in labels / HUD: "사다리 2" or "추가 실험"
for (const r of RUNGS) r.step = r.group === 'ladder' ? `사다리 ${r.n}` : '추가 실험';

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
