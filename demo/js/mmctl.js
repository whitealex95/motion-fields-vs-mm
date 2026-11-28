// Motion Matching controller -- follows motionmatching-g1's js/mm.js (GenoView-style smoothed sim
// root + inertialization; https://jhkim.me/motionmatching-g1/) with the jump skill removed and
// extra instrumentation: every search records the current-frame cost, the top-5 candidates and the
// split of each cost into the pose part (features 0..14) and trajectory part (features 15..26).

import { quat, v3 } from './quat.js';

const FORWARD = [1, 0, 0];
const damp = (hl) => (4.0 * 0.69314718056) / (hl + 1e-5);
function decayPos(x, v, hl, dt) {
  const y = damp(hl) / 2, e = Math.exp(-y * dt), xo = [], vo = [];
  for (let i = 0; i < x.length; i++) { const j1 = v[i] + x[i] * y; xo[i] = e * (x[i] + j1 * dt); vo[i] = e * (v[i] - j1 * y * dt); }
  return [xo, vo];
}
function decayRot(x, v, hl, dt) {
  const y = damp(hl) / 2, e = Math.exp(-y * dt);
  const j0 = quat.toScaledAngleAxis(x);
  const j1 = [v[0] + j0[0] * y, v[1] + j0[1] * y, v[2] + j0[2] * y];
  const q = quat.fromScaledAngleAxis([e * (j0[0] + j1[0] * dt), e * (j0[1] + j1[1] * dt), e * (j0[2] + j1[2] * dt)]);
  return [q, [e * (v[0] - j1[0] * y * dt), e * (v[1] - j1[1] * y * dt), e * (v[2] - j1[2] * y * dt)]];
}
export function trajPos(pos, vel, acc, dvel, hl, dt) {
  const y = damp(hl) / 2, e = Math.exp(-y * dt), P = [], V = [], Ac = [];
  for (let i = 0; i < 3; i++) {
    const j0 = vel[i] - dvel[i], j1 = acc[i] + j0 * y;
    P[i] = e * ((-j1) / (y * y) + (-j0 - j1 * dt) / y) + j1 / (y * y) + j0 / y + dvel[i] * dt + pos[i];
    V[i] = e * (j0 + j1 * dt) + dvel[i];
    Ac[i] = e * (acc[i] - j1 * y * dt);
  }
  return [P, V, Ac];
}
export function trajRot(rot, ang, dRot, hl, dt) {
  const y = damp(hl) / 2, e = Math.exp(-y * dt);
  const j0 = quat.toScaledAngleAxis(quat.abs(quat.mul_inv(rot, dRot)));
  const j1 = [ang[0] + j0[0] * y, ang[1] + j0[1] * y, ang[2] + j0[2] * y];
  const q = quat.mul(quat.fromScaledAngleAxis([e * (j0[0] + j1[0] * dt), e * (j0[1] + j1[1] * dt), e * (j0[2] + j1[2] * dt)]), dRot);
  return [q, [e * (ang[0] - j1[0] * y * dt), e * (ang[1] - j1[1] * y * dt), e * (ang[2] - j1[2] * y * dt)]];
}
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

export class MMController {
  constructor(meta, A) {
    this.A = A;
    this.fps = meta.fps; this.DT = 1 / meta.fps;
    this.H = Math.max(...meta.horizons);
    this.Ttimes = meta.horizons.map((h) => h / meta.fps);
    this.MAX_SPEED = meta.max_speed; this.WALK_SCALE = meta.walk_scale;
    this.SEARCH_TIME = meta.search_time; this.CURRENT_BIAS = meta.current_bias;
    this.INERT = meta.inert_halflife; this.VEL_HL = meta.vel_halflife; this.ROT_HL = meta.rot_halflife;
    this.defaults = { searchTime: meta.search_time, bias: meta.current_bias, inert: meta.inert_halflife };
    this.clipNames = meta.clip_names;
    this.starts = A.starts; this.stops = A.stops;
    this.X = A.X; this.Xoffset = A.Xoffset; this.Xscale = A.Xscale;
    this.search = Array.from(A.search_clips, (ci) => [ci, A.starts[ci], A.stops[ci]]);
    this.reset();
  }
  // shallow clone for look-ahead rollouts: shares the database, owns every piece of mutable state
  cloneForRollout() {
    const c = Object.create(this);
    c.offDof = this.offDof.slice(); c.offDofVel = this.offDofVel.slice(); c.offPP = this.offPP.slice(); c.offPPVel = this.offPPVel.slice();
    c.offPR = this.offPR.slice(); c.offPAng = this.offPAng.slice(); c.events = []; c.lastSearch = null;
    return c;
  }
  _row(arr, d, f) { const b = f * d, r = new Array(d); for (let i = 0; i < d; i++) r[i] = arr[b + i]; return r; }
  dof(f) { return this._row(this.A.dof, 29, f); }
  dofVel(f) { return this._row(this.A.dofVel, 29, f); }
  simPos(f) { return this._row(this.A.simPos, 3, f); }
  simVel(f) { return this._row(this.A.simVel, 3, f); }
  simTheta(f) { return this.A.simTheta[f]; }
  yawRate(f) { return this.A.yawRate[f]; }
  pelvLocalPos(f) { return this._row(this.A.pelvLocalPos, 3, f); }
  pelvLocalVel(f) { return this._row(this.A.pelvLocalVel, 3, f); }
  pelvLocalRot(f) { return this._row(this.A.pelvLocalRot, 4, f); }
  pelvLocalAng(f) { return this._row(this.A.pelvLocalAng, 3, f); }
  clipOf(f) { return this.A.clip_id[f]; }

  reset(startFrame) {
    const sf = startFrame ?? Math.min(this.stops[0] - 1, this.starts[0] + 30);
    this.animRange = this.clipOf(sf); this.animFrame = sf;
    this.rootPos = this.simPos(sf); this.rootVel = [0, 0, 0]; this.rootAcc = [0, 0, 0]; this.rootAng = [0, 0, 0];
    this.rootYaw = this.simTheta(sf); this.rootRot = quat.yaw(this.rootYaw);
    this.desiredDir = quat.mulVec(this.rootRot, FORWARD);
    this.offDof = new Array(29).fill(0); this.offDofVel = new Array(29).fill(0);
    this.offPP = [0, 0, 0]; this.offPPVel = [0, 0, 0]; this.offPR = [1, 0, 0, 0]; this.offPAng = [0, 0, 0];
    this.searchTimer = 0;
    this.Tpos = [this.rootPos, this.rootPos, this.rootPos]; this.Tdir = [this.desiredDir, this.desiredDir, this.desiredDir];
    this.lastSearch = null; this.events = []; this.t = 0; this.justJumped = false; this.speed = 0;
  }

  _inertInto(b, rng) {
    const a = this.animFrame;
    const da = this.dof(a), db = this.dof(b), va = this.dofVel(a), vb = this.dofVel(b);
    for (let i = 0; i < 29; i++) { this.offDof[i] += da[i] - db[i]; this.offDofVel[i] += va[i] - vb[i]; }
    const pa = this.pelvLocalPos(a), pb = this.pelvLocalPos(b), qa = this.pelvLocalVel(a), qb = this.pelvLocalVel(b);
    for (let i = 0; i < 3; i++) { this.offPP[i] += pa[i] - pb[i]; this.offPPVel[i] += qa[i] - qb[i]; }
    this.offPR = quat.abs(quat.mul_inv(quat.mul(this.offPR, this.pelvLocalRot(a)), this.pelvLocalRot(b)));
    const aa = this.pelvLocalAng(a), ab = this.pelvLocalAng(b);
    for (let i = 0; i < 3; i++) this.offPAng[i] += aa[i] - ab[i];
    this.animRange = rng; this.animFrame = b;
  }

  _runtimeFeatures(qhCtrl) {
    const X = this.X, Xo = this.Xoffset, Xs = this.Xscale, base = this.animFrame * 27, q = new Array(27);
    for (let i = 0; i < 15; i++) q[i] = X[base + i] * Xs[i] + Xo[i];
    for (let k = 0; k < 3; k++) {
      const dp = quat.invMulVec(qhCtrl, v3.sub(this.Tpos[k], this.rootPos));
      q[15 + 2 * k] = dp[0]; q[16 + 2 * k] = dp[1];
      const dd = quat.invMulVec(qhCtrl, this.Tdir[k]);
      q[21 + 2 * k] = dd[0]; q[22 + 2 * k] = dd[1];
    }
    for (let i = 0; i < 27; i++) q[i] = (q[i] - Xo[i]) / Xs[i];
    return q;
  }
  _parts(Xq, f) {
    const X = this.X, b = f * 27; let p = 0, t = 0;
    for (let i = 0; i < 15; i++) { const d = Xq[i] - X[b + i]; p += d * d; }
    for (let i = 15; i < 27; i++) { const d = Xq[i] - X[b + i]; t += d * d; }
    return { pose: p, traj: t, total: p + t };
  }

  // one decision: compare 'keep playing' with the best DB frames and jump if better (overridable)
  _search() {
    const X = this.X, H = this.H;
    const Xq = this._runtimeFeatures(quat.yaw(this.rootYaw));
    const cur = this.animFrame, curValid = cur < this.stops[this.animRange] - H;
    const curParts = curValid ? this._parts(Xq, cur) : null;
    const curScore = curValid ? Math.sqrt(curParts.total) - this.CURRENT_BIAS : Infinity;
    // top-5 over all search clips (squared distance, pruned by the 5th best)
    const TK = 5, bi = new Int32Array(TK).fill(-1), bd = new Float64Array(TK).fill(Infinity);
    for (const [, rs, re] of this.search) {
      const lim = re - H;
      for (let f = rs; f < lim; f++) {
        const b = f * 27; let s = 0; const worst = bd[TK - 1];
        for (let i = 0; i < 27; i++) { const d = Xq[i] - X[b + i]; s += d * d; if (s >= worst) break; }
        if (s < worst) { let p = TK - 1; while (p > 0 && bd[p - 1] > s) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; } bd[p] = s; bi[p] = f; }
      }
    }
    const cands = Array.from(bi).filter((f) => f >= 0).map((f) => ({ f, clip: this.clipOf(f), ...this._parts(Xq, f) }));
    let jumped = false, to = cur;
    if (cands.length && curScore > 0 && cands[0].total < curScore * curScore && cands[0].f !== cur) {
      to = cands[0].f; jumped = true;
    }
    this.lastSearch = { t: this.t, from: cur, fromClip: this.clipOf(cur), cur: curParts, curScore, bias: this.CURRENT_BIAS, cands, jumped, to };
    if (jumped) this._jump(cur, to, curParts ? curParts.total : NaN, cands[0].total);
  }
  _jump(cur, to, curCost, newCost) {
    this.events.unshift({ t: this.t, from: cur, to, fromClip: this.clipOf(cur), toClip: this.clipOf(to), curCost, newCost });
    if (this.events.length > 40) this.events.pop();
    this._inertInto(to, this.clipOf(to)); this.justJumped = true;
  }

  step(desiredVel, desiredFace) {
    const X = this.X, H = this.H;
    this.justJumped = false;
    if (v3.norm(desiredFace) > 0.01) this.desiredDir = v3.scale(desiredFace, 1 / v3.norm(desiredFace));
    else if (v3.norm(desiredVel) > 0.01) this.desiredDir = v3.scale(desiredVel, 1 / v3.norm(desiredVel));
    const desiredRot = quat.yaw(Math.atan2(this.desiredDir[1], this.desiredDir[0]));
    this.Tpos = []; this.Tdir = [];
    for (let k = 0; k < 3; k++) {
      const [P] = trajPos(this.rootPos, this.rootVel, this.rootAcc, desiredVel, this.VEL_HL, this.Ttimes[k]);
      this.Tpos.push(P);
      const [Q] = trajRot(this.rootRot, this.rootAng, desiredRot, this.ROT_HL, this.Ttimes[k]);
      this.Tdir.push(quat.mulVec(Q, FORWARD));
    }

    if (this.searchTimer <= 0) { this._search(); this.searchTimer = this.SEARCH_TIME; }

    this.animFrame = clamp(this.animFrame + 1, this.starts[this.animRange], this.stops[this.animRange] - 1);
    this.searchTimer -= this.DT;
    if (this.animFrame >= this.stops[this.animRange] - 2) this.searchTimer = 0;
    const f = this.animFrame;

    const [, , acc] = trajPos(this.rootPos, this.rootVel, this.rootAcc, desiredVel, this.ROT_HL, this.DT);
    this.rootAcc = acc;
    const qhClip = quat.yaw(this.simTheta(f));
    const clipVelLocal = quat.invMulVec(qhClip, this.simVel(f));
    this.rootVel = quat.mulVec(this.rootRot, clipVelLocal);
    this.speed = Math.hypot(this.rootVel[0], this.rootVel[1]);
    this.rootAng = [0, 0, this.yawRate(f)];
    this.rootPos = v3.add(this.rootPos, v3.scale(this.rootVel, this.DT));
    this.rootYaw += this.yawRate(f) * this.DT;
    this.rootRot = quat.yaw(this.rootYaw);

    [this.offDof, this.offDofVel] = decayPos(this.offDof, this.offDofVel, this.INERT, this.DT);
    [this.offPP, this.offPPVel] = decayPos(this.offPP, this.offPPVel, this.INERT, this.DT);
    [this.offPR, this.offPAng] = decayRot(this.offPR, this.offPAng, this.INERT, this.DT);
    let on = 0; for (let i = 0; i < 29; i++) on += this.offDof[i] * this.offDof[i];
    this.offsetNorm = Math.sqrt(on);
    this.t += this.DT;
    return this.qpos(true);
  }

  qpos(withOffset) {
    const f = this.animFrame, dof = this.dof(f), out = new Float64Array(36);
    const plp = withOffset ? v3.add(this.pelvLocalPos(f), this.offPP) : this.pelvLocalPos(f);
    const plr = withOffset ? quat.mul(this.offPR, this.pelvLocalRot(f)) : this.pelvLocalRot(f);
    const pp = v3.add(this.rootPos, quat.mulVec(this.rootRot, plp)), pr = quat.mul(this.rootRot, plr);
    out[0] = pp[0]; out[1] = pp[1]; out[2] = pp[2]; out[3] = pr[0]; out[4] = pr[1]; out[5] = pr[2]; out[6] = pr[3];
    for (let i = 0; i < 29; i++) out[7 + i] = dof[i] + (withOffset ? this.offDof[i] : 0);
    return out;
  }
}
