// Motion Fields (Lee et al. 2010) controller on the motionmatching-g1 database.
// State m = (x, v): x = 29 dof + pelvis-local pos/rot + root (pos, yaw); v = per-frame difference.
// Every frame: k-NN neighbourhood -> k sampled actions (eq.8) -> integrate each (eq.3-6) ->
// score R + gamma V(next) with the value table precomputed by tools/build_mf.py -> apply the best.
// Feature code must match build_mf.py; boot() checks parity against mf.json.

import { trajPos } from './mmctl.js';

const FPS = 30;
const VD = 38;                          // velocity layout: 29 dof | 3 plp | 3 plr(log) | 2 root xy (local) | 1 yaw
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };

function qmul(a, b) {
  return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
          a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
          a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
          a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
}
const qinv = (q) => [q[0], -q[1], -q[2], -q[3]];
function qrot(q, v) {
  const u = [q[1], q[2], q[3]], w = q[0];
  const t = [2 * (u[1] * v[2] - u[2] * v[1]), 2 * (u[2] * v[0] - u[0] * v[2]), 2 * (u[0] * v[1] - u[1] * v[0])];
  return [v[0] + w * t[0] + (u[1] * t[2] - u[2] * t[1]),
          v[1] + w * t[1] + (u[2] * t[0] - u[0] * t[2]),
          v[2] + w * t[2] + (u[0] * t[1] - u[1] * t[0])];
}
function qlog(q) {                       // scaled angle-axis (2 log q)
  let w = q[0], x = q[1], y = q[2], z = q[3];
  if (w < 0) { w = -w; x = -x; y = -y; z = -z; }
  const l = Math.hypot(x, y, z);
  const h = l < 1e-6 ? 1.0 : Math.atan2(l, w) / l;
  return [2 * h * x, 2 * h * y, 2 * h * z];
}
function qexp(r) {
  const hx = r[0] / 2, hy = r[1] / 2, hz = r[2] / 2, a = Math.hypot(hx, hy, hz);
  const s = a < 1e-6 ? 1.0 : Math.sin(a) / a;
  return [Math.cos(a), s * hx, s * hy, s * hz];
}
function qnorm(q) { const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1; return [q[0] / n, q[1] / n, q[2] / n, q[3] / n]; }

export class MFController {
  constructor(mmMeta, A, mfMeta, gBuf, vBuf) {
    this.A = A; this.P = mfMeta;
    this.K = mfMeta.k; this.KG = mfMeta.kg; this.DIM = mfMeta.dim; this.NTH = mfMeta.n_theta;
    this.speeds = mfMeta.speeds; this.NS = this.speeds.length;
    this.gamma = mfMeta.gamma; this.eps = mfMeta.eps; this.cv = mfMeta.c_v;
    this.sb = Float32Array.from(mfMeta.beta, Math.sqrt);
    this.clipNames = mmMeta.clip_names; this.starts = A.starts; this.stops = A.stops;
    // MM feature database + spring constants (for the "MM cost" reward variant)
    this.X = A.X; this.Xo = A.Xoffset; this.Xs = A.Xscale;
    this.HOR = mmMeta.horizons.map((h) => h / mmMeta.fps);
    this.ROT_HLs = mmMeta.rot_halflife; this.springMode = 'mm';
    this.YV = (4 * 0.69314718056 / (mmMeta.vel_halflife + 1e-5)) / 2; this.YR = (4 * 0.69314718056 / (mmMeta.rot_halflife + 1e-5)) / 2;
    this.searchClips = Array.from(A.search_clips);
    // settings (UI)
    this.delta = mfMeta.delta; this.policy = 'value'; this.oneHot = false; this.pullChosen = false;

    // valid DB states: frames of search clips with two successors
    const vidx = [];
    for (const c of this.searchClips) for (let g = A.starts[c]; g < A.stops[c] - 2; g++) vidx.push(g);
    this.vidx = Int32Array.from(vidx); this.n = vidx.length;
    if (this.n !== mfMeta.n) throw new Error(`MF state count mismatch ${this.n} vs ${mfMeta.n}`);
    this.NA = mfMeta.na;
    this.g2v = new Int32Array(this.NA + 2).fill(-1);
    for (let i = 0; i < this.n; i++) this.g2v[vidx[i]] = i;
    this.clipOfG = A.clip_id;

    // per-frame velocities v_g = x_{g+1} (-) x_g
    const NA = this.NA, vel = new Float32Array(NA * VD);
    for (let g = 0; g < NA - 1; g++) {
      if (A.clip_id[g + 1] !== A.clip_id[g]) continue;
      const o = g * VD;
      for (let j = 0; j < 29; j++) vel[o + j] = A.dof[(g + 1) * 29 + j] - A.dof[g * 29 + j];
      for (let j = 0; j < 3; j++) vel[o + 29 + j] = A.pelvLocalPos[(g + 1) * 3 + j] - A.pelvLocalPos[g * 3 + j];
      const r = qlog(qmul(this.plr(g + 1), qinv(this.plr(g))));
      vel[o + 32] = r[0]; vel[o + 33] = r[1]; vel[o + 34] = r[2];
      const th = A.simTheta[g], c = Math.cos(-th), s = Math.sin(-th);
      const dx = A.simPos[(g + 1) * 3] - A.simPos[g * 3], dy = A.simPos[(g + 1) * 3 + 1] - A.simPos[g * 3 + 1];
      vel[o + 35] = c * dx - s * dy; vel[o + 36] = s * dx + c * dy;
      vel[o + 37] = wrap(A.simTheta[g + 1] - th);
    }
    this.vel = vel;

    // DB features
    this.F = new Float32Array(this.n * this.DIM); this.sq = new Float32Array(this.n);
    const tmpV = new Float32Array(VD);
    for (let i = 0; i < this.n; i++) {
      const g = vidx[i];
      for (let j = 0; j < VD; j++) tmpV[j] = vel[g * VD + j];
      this._feat(A.dof.subarray(g * 29, g * 29 + 29), this.plr(g), A.pelvLocalPos[g * 3 + 2], tmpV, this.F, i * this.DIM);
      let s = 0; for (let j = 0; j < this.DIM; j++) { const x = this.F[i * this.DIM + j]; s += x * x; } this.sq[i] = s;
    }
    // graph + value table (reward variant)
    const gh = mfMeta.arrays.G;
    this.G = new Uint16Array(gBuf, gh.offset, gh.shape[0] * gh.shape[1]);
    this.setVariant(mfMeta.variants.find((v) => v.name === mfMeta.default_variant), vBuf);
    // parity check against python features
    let maxErr = 0;
    mfMeta.parity.rows.forEach((row, r) => {
      for (let j = 0; j < this.DIM; j++) maxErr = Math.max(maxErr, Math.abs(this.F[row * this.DIM + j] - mfMeta.parity.F[r][j]));
    });
    this.parityErr = maxErr;

    this.stamp = new Int32Array(this.n); this.stampId = 1;
    this.reset();
  }

  // switch the value table + reward weights (V was learned offline for exactly these weights)
  setVariant(meta, vBuf) {
    const Vq = new Uint16Array(vBuf);
    if (Vq.length !== this.n * this.NTH * this.NS) throw new Error('value table size mismatch');
    const V = new Float32Array(Vq.length), vr = (meta.v_max - meta.v_min) / 65535;
    for (let i = 0; i < Vq.length; i++) V[i] = meta.v_min + Vq[i] * vr;
    this.V = V; this.variant = meta; this.lambdaS = meta.lambda_s; this.lambdaM = meta.lambda_m; this.rewardKind = meta.reward || 'task'; this.poseW = meta.pose_w ?? 1;
  }

  plr(g) { const o = g * 4, a = this.A.pelvLocalRot; return [a[o], a[o + 1], a[o + 2], a[o + 3]]; }
  // MM's desired-trajectory features τ̂ in the root frame: raw (positions m, directions) or normalised.
  // (ax, ay) = spring acceleration state in the root frame; build_mf.py learned V with it = 0.
  springRaw(vx, vy, om, theta, s, ax = 0, ay = 0) {
    const out = new Float64Array(12), dvx = s * Math.cos(theta), dvy = s * Math.sin(theta), YV = this.YV, YR = this.YR;
    this.HOR.forEach((t, k) => {
      const e = Math.exp(-YV * t);
      [[vx, dvx, ax], [vy, dvy, ay]].forEach(([v, dv, a], i) => {
        const j0 = v - dv, j1 = a + j0 * YV;
        out[2 * k + i] = e * ((-j1) / (YV * YV) + (-j0 - j1 * t) / YV) + j1 / (YV * YV) + j0 / YV + dv * t;
      });
      const er = Math.exp(-YR * t), j0r = -theta, j1r = om + j0r * YR, yaw = theta + er * (j0r + j1r * t);
      out[6 + 2 * k] = Math.cos(yaw); out[7 + 2 * k] = Math.sin(yaw);
    });
    return out;
  }
  springTau(vx, vy, om, theta, s, ax = 0, ay = 0) {
    const out = this.springRaw(vx, vy, om, theta, s, ax, ay);
    for (let i = 0; i < 12; i++) out[i] = (out[i] - this.Xo[15 + i]) / this.Xs[15 + i];
    return out;
  }
  // shallow clone for look-ahead rollouts (shares DB/features/V, owns state + its own k-NN stamp buffer)
  cloneForRollout() {
    const c = Object.create(this);
    c.stamp = new Int32Array(this.n); c.stampId = 1;
    c.dof = this.dof.slice(); c.plp = this.plp.slice(); c.plrq = this.plrq.slice(); c.rootPos = this.rootPos.slice();
    c.v = Float32Array.from(this.v); c.velWorld = this.velWorld.slice(); c.diag = this.diag; c.sAcc = this.sAcc.slice();
    return c;
  }
  clipOf(g) { return this.A.clip_id[g]; }

  _feat(dof, plr, plpz, v, out, o) {
    const sb = this.sb;
    for (let j = 0; j < 29; j++) { out[o + j] = sb[j] * dof[j]; out[o + 29 + j] = sb[j] * (dof[j] + v[j]); }
    const S = Math.SQRT1_2, ex = qrot(plr, [1, 0, 0]), ez = qrot(plr, [0, 0, 1]);
    out[o + 58] = S * ex[0]; out[o + 59] = S * ex[1]; out[o + 60] = S * ex[2];
    out[o + 61] = S * ez[0]; out[o + 62] = S * ez[1]; out[o + 63] = S * ez[2];
    out[o + 64] = S * plpz;
    out[o + 65] = this.cv * v[35] * FPS; out[o + 66] = this.cv * v[36] * FPS; out[o + 67] = this.cv * v[37] * FPS;
  }

  reset(startG) {
    const A = this.A;
    const g = startG ?? Math.min(A.stops[0] - 3, A.starts[0] + 30);
    this.dof = Array.from(A.dof.subarray(g * 29, g * 29 + 29));
    this.plp = [A.pelvLocalPos[g * 3], A.pelvLocalPos[g * 3 + 1], A.pelvLocalPos[g * 3 + 2]];
    this.plrq = this.plr(g);
    this.rootPos = [A.simPos[g * 3], A.simPos[g * 3 + 1], 0];
    this.rootYaw = A.simTheta[g];
    this.v = Float32Array.from(this.vel.subarray(g * VD, g * VD + VD));
    this.desiredYaw = this.rootYaw;
    this.diag = null;
    this.speed = 0; this.velWorld = [0, 0]; this.sAcc = [0, 0]; this.Tpos = null; this.Tdir = null;
  }

  // k-NN of a feature vector over all DB states (exact) -> {idx (valid ids), d2}
  _knnExact(f, K) {
    const n = this.n, D = this.DIM, F = this.F;
    const bi = new Int32Array(K).fill(-1), bd = new Float64Array(K).fill(Infinity);
    for (let i = 0; i < n; i++) {
      let s = 0; const o = i * D; const lim = bd[K - 1];
      for (let j = 0; j < D; j++) { const d = f[j] - F[o + j]; s += d * d; if (s >= lim) break; }
      if (s < lim) {
        let p = K - 1; while (p > 0 && bd[p - 1] > s) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
        bd[p] = s; bi[p] = i;
      }
    }
    return { idx: bi, d2: bd };
  }
  // k-NN restricted to graph neighbours of the successors of `seeds` (valid ids)
  _knnLocal(f, seeds, K) {
    const D = this.DIM, F = this.F, G = this.G, KG = this.KG;
    const id = ++this.stampId;
    const bi = new Int32Array(K).fill(-1), bd = new Float64Array(K).fill(Infinity);
    for (const sv of seeds) {
      let nx = this.g2v[this.vidx[sv] + 1]; if (nx < 0) nx = sv;
      for (let q = 0; q < KG; q++) {
        const i = G[nx * KG + q];
        if (this.stamp[i] === id) continue; this.stamp[i] = id;
        let s = 0; const o = i * D; const lim = bd[K - 1];
        for (let j = 0; j < D; j++) { const d = f[j] - F[o + j]; s += d * d; if (s >= lim) break; }
        if (s < lim) {
          let p = K - 1; while (p > 0 && bd[p - 1] > s) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
          bd[p] = s; bi[p] = i;
        }
      }
    }
    return { idx: bi, d2: bd };
  }
  _weights(d2) {
    const w = new Float64Array(d2.length); let t = 0;
    for (let i = 0; i < d2.length; i++) { w[i] = 1 / (Math.max(d2[i], 0) + this.eps); t += w[i]; }
    for (let i = 0; i < d2.length; i++) w[i] /= t;
    return w;
  }
  _valueAt(nbIdx, w, theta, sBin) {      // similarity-weighted + linear-in-theta interpolation
    const NTH = this.NTH, NS = this.NS, binw = 2 * Math.PI / NTH;
    let u = (wrap(theta) + Math.PI) / binw - 0.5; const lo = Math.floor(u), f = u - lo;
    const b0 = ((lo % NTH) + NTH) % NTH, b1 = (b0 + 1) % NTH;
    let v = 0;
    for (let l = 0; l < nbIdx.length; l++) {
      const o = nbIdx[l] * NTH * NS;
      v += w[l] * ((1 - f) * this.V[o + b0 * NS + sBin] + f * this.V[o + b1 * NS + sBin]);
    }
    return v;
  }

  // integrate one action: returns {vp (applied velocity), yp (next state velocity), dof, plr, plp, feat}
  _integrate(a, nbG, pullG) {
    const K = nbG.length, vel = this.vel, d = this.delta;
    const vb = new Float64Array(VD), yb = new Float64Array(VD);
    for (let l = 0; l < K; l++) {
      if (a[l] === 0) continue;
      const o = nbG[l] * VD, o2 = (nbG[l] + 1) * VD;
      for (let j = 0; j < VD; j++) { vb[j] += a[l] * vel[o + j]; yb[j] += a[l] * vel[o2 + j]; }
    }
    // pull: (x_bar (+) v_bar) (-) x  for the body; root parts are velocities (root is factored out)
    const A = this.A, gp1 = pullG + 1;
    const pull = new Float64Array(VD);
    for (let j = 0; j < 29; j++) pull[j] = A.dof[gp1 * 29 + j] - this.dof[j];
    for (let j = 0; j < 3; j++) pull[29 + j] = A.pelvLocalPos[gp1 * 3 + j] - this.plp[j];
    const r = qlog(qmul(this.plr(gp1), qinv(this.plrq))); pull[32] = r[0]; pull[33] = r[1]; pull[34] = r[2];
    for (let j = 35; j < 38; j++) pull[j] = vel[pullG * VD + j];
    const vp = new Float64Array(VD), yp = new Float32Array(VD);
    for (let j = 0; j < VD; j++) {
      vp[j] = (1 - d) * vb[j] + d * pull[j];
      yp[j] = (1 - d) * yb[j] + d * vel[gp1 * VD + j];
    }
    const dof = this.dof.map((x, j) => x + vp[j]);
    const plp = [this.plp[0] + vp[29], this.plp[1] + vp[30], this.plp[2] + vp[31]];
    const plr = qnorm(qmul(qexp([vp[32], vp[33], vp[34]]), this.plrq));
    const feat = new Float32Array(this.DIM);
    this._feat(dof, plr, plp[2], yp, feat, 0);
    return { vp, yp, dof, plp, plr, feat };
  }

  // gait: 0 idle / 1 walk / 2 run ; desiredDir: unit [x,y] or null (keep previous)
  step(desiredDir, gait) {
    if (desiredDir) this.desiredYaw = Math.atan2(desiredDir[1], desiredDir[0]);
    const sBin = gait, sDes = this.speeds[sBin];
    this.sDesCur = sDes;
    const theta = wrap(this.desiredYaw - this.rootYaw);
    const K = this.K;
    // 1) neighbourhood of the current state
    const f = new Float32Array(this.DIM);
    this._feat(this.dof, this.plrq, this.plp[2], this.v, f, 0);
    const nn = this._knnExact(f, K);
    const w = this._weights(nn.d2);
    const nbV = nn.idx, nbG = Array.from(nbV, (i) => this.vidx[i]);
    // MM-cost reward: neighbour-weighted pose features of the current state, desired trajectory, per-neighbour pose distances
    let tauHat = null, poseD = null;
    if (this.rewardKind === 'mmcost') {
      const X = this.X, phi = new Float64Array(15);
      nbG.forEach((g, l) => { for (let i = 0; i < 15; i++) phi[i] += w[l] * X[g * 27 + i]; });
      poseD = nbG.map((g) => { let d = 0; for (let i = 0; i < 15; i++) { const e = phi[i] - X[g * 27 + i]; d += e * e; } return d; });
      // spring acceleration: MM's bookkeeping (springMode 'mm') or 0 as during value iteration ('zero')
      const cy = Math.cos(this.rootYaw), sy = Math.sin(this.rootYaw);
      const al = this.springMode === 'zero' ? [0, 0] : [cy * this.sAcc[0] + sy * this.sAcc[1], -sy * this.sAcc[0] + cy * this.sAcc[1]];
      const raw = this.springRaw(this.v[35] * FPS, this.v[36] * FPS, this.v[37] * FPS, theta, sDes, al[0], al[1]);
      tauHat = raw.map((x, i) => (x - this.Xo[15 + i]) / this.Xs[15 + i]);
      // world-space 3-point target for drawing (same as MM's red gizmo)
      this.Tpos = [0, 1, 2].map((k) => [this.rootPos[0] + cy * raw[2 * k] - sy * raw[2 * k + 1], this.rootPos[1] + sy * raw[2 * k] + cy * raw[2 * k + 1], 0]);
      this.Tdir = [0, 1, 2].map((k) => [cy * raw[6 + 2 * k] - sy * raw[7 + 2 * k], sy * raw[6 + 2 * k] + cy * raw[7 + 2 * k], 0]);
    } else { this.Tpos = null; this.Tdir = null; }
    // 2) actions
    let acts = [];
    if (this.policy === 'passive') acts.push({ a: Array.from(w), j: -1 });
    else for (let j = 0; j < K; j++) {
      let a;
      if (this.oneHot) { a = new Array(K).fill(0); a[j] = 1; }
      else { a = Array.from(w); a[j] = 1; const t = 2 - w[j]; a = a.map((x) => x / t); }
      acts.push({ a, j });
    }
    // 3) evaluate
    let best = -1, bestQ = -Infinity;
    for (const act of acts) {
      const pullG = (this.pullChosen && act.j >= 0) ? nbG[act.j] : nbG[0];
      const it = this._integrate(act.a, nbG, pullG);
      const dyaw = it.vp[37];
      const spd = Math.hypot(it.vp[35], it.vp[36]) * FPS;
      const th2 = wrap(theta - dyaw);
      let R;
      if (tauHat) {                                   // -( Σ a_l ||φ̄-φ_l||² + ||τ̂ - Σ a_l τ_l||² )
        const X = this.X; let pose = 0, traj = 0;
        const tb = new Float64Array(12);
        act.a.forEach((al, l) => { if (!al) return; pose += al * poseD[l]; const o = nbG[l] * 27 + 15; for (let i = 0; i < 12; i++) tb[i] += al * X[o + i]; });
        for (let i = 0; i < 12; i++) { const e = tauHat[i] - tb[i]; traj += e * e; }
        R = -(this.poseW * pose + traj);
      } else {
        const emov = sDes > 0 ? Math.abs(wrap(theta - Math.atan2(it.vp[36], it.vp[35]))) : 0;   // movement-direction error
        R = -(Math.abs(th2) + this.lambdaS * Math.abs(spd - sDes) + this.lambdaM * emov);
      }
      let Vn = 0;
      if (this.policy === 'value') {
        const nn2 = this._knnLocal(it.feat, nbV, K);
        Vn = this._valueAt(nn2.idx, this._weights(nn2.d2), th2, sBin);
      }
      act.it = it; act.R = R; act.gV = this.gamma * Vn; act.Q = R + (this.policy === 'value' ? this.gamma * Vn : 0);
      act.spd = spd; act.dyaw = dyaw;
      if (act.Q > bestQ) { bestQ = act.Q; best = acts.indexOf(act); }
    }
    const ch = acts[best], it = ch.it;
    // 4) apply
    const vp = it.vp;
    const c = Math.cos(this.rootYaw), s = Math.sin(this.rootYaw);
    // advance the spring's acceleration state exactly like MMController.step (it also uses ROT_HL here)
    const dvW = [Math.cos(this.desiredYaw) * sDes, Math.sin(this.desiredYaw) * sDes, 0];
    this.sAcc = trajPos([this.rootPos[0], this.rootPos[1], 0], [this.velWorld[0], this.velWorld[1], 0], [this.sAcc[0], this.sAcc[1], 0], dvW, this.ROT_HLs, 1 / FPS)[2].slice(0, 2);
    this.velWorld = [(c * vp[35] - s * vp[36]) * FPS, (s * vp[35] + c * vp[36]) * FPS];
    this.rootPos = [this.rootPos[0] + c * vp[35] - s * vp[36], this.rootPos[1] + s * vp[35] + c * vp[36], 0];
    this.rootYaw = wrap(this.rootYaw + vp[37]);
    this.dof = it.dof; this.plp = it.plp; this.plrq = it.plr; this.v = it.yp; this.speed = ch.spd;
    // 5) diagnostics
    const mix = new Float64Array(this.clipNames.length);
    ch.a.forEach((x, l) => { mix[this.clipOf(nbG[l])] += x; });
    let pullMag = 0; for (let j = 0; j < 29; j++) { const dd = this.A.dof[(nbG[0] + 1) * 29 + j] - this.dof[j]; pullMag += dd * dd; }
    this.diag = {
      nbG, w: Array.from(w), d: Array.from(nn.d2, (x) => Math.sqrt(Math.max(x, 0))),
      nearestG: nbG[0], nearestD: Math.sqrt(Math.max(nn.d2[0], 0)), chosen: ch.j, chosenA: ch.a,
      acts: acts.map((x) => ({ j: x.j, R: x.R, gV: x.gV, Q: x.Q, spd: x.spd, dyaw: x.dyaw })),
      theta, mix: Array.from(mix), dominantG: nbG[ch.a.indexOf(Math.max(...ch.a))], pullMag: Math.sqrt(pullMag),
    };
    return this.qpos();
  }

  qpos() {
    const out = new Float64Array(36);
    const c = Math.cos(this.rootYaw / 2), s = Math.sin(this.rootYaw / 2), qy = [c, 0, 0, s];
    const pp = qrot(qy, this.plp), pr = qmul(qy, this.plrq);
    out[0] = this.rootPos[0] + pp[0]; out[1] = this.rootPos[1] + pp[1]; out[2] = pp[2];
    out[3] = pr[0]; out[4] = pr[1]; out[5] = pr[2]; out[6] = pr[3];
    for (let j = 0; j < 29; j++) out[7 + j] = this.dof[j];
    return out;
  }
  // DB frame g posed at the character's root (ghost of the drift target)
  ghostQpos(g) {
    const A = this.A, out = new Float64Array(36);
    const c = Math.cos(this.rootYaw / 2), s = Math.sin(this.rootYaw / 2), qy = [c, 0, 0, s];
    const plp = [A.pelvLocalPos[g * 3], A.pelvLocalPos[g * 3 + 1], A.pelvLocalPos[g * 3 + 2]];
    const pp = qrot(qy, plp), pr = qmul(qy, this.plr(g));
    out[0] = this.rootPos[0] + pp[0]; out[1] = this.rootPos[1] + pp[1]; out[2] = pp[2];
    out[3] = pr[0]; out[4] = pr[1]; out[5] = pr[2]; out[6] = pr[3];
    for (let j = 0; j < 29; j++) out[7 + j] = A.dof[g * 29 + j];
    return out;
  }
}
