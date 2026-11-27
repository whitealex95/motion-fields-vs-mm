"""Offline precompute for the Motion Fields demo on the motionmatching-g1 database.

Implements Lee et al. 2010 (Motion Fields) on the Unitree G1 data:
  * motion state m = (x, v): x = (29 dof, pelvis-local pos/rot, root pos/yaw), v = frame difference
  * distance d(m, m') (eq.1 analogue): bone-length weighted current pose + next pose,
    pelvis orientation, pelvis height, root velocity (scaled, see C_V below)
  * k-NN neighbourhood (k=15) + inverse-squared-distance similarity weights (eq.2)
  * integration I(m, a) with drift correction delta=0.1 (eq.3-6)
  * k sampled actions per state (eq.8), task = (heading error theta_c, desired speed bin)
  * value function on {DB frames} x {18 theta bins} x {3 speed bins}, fitted value iteration (eq.13)

Outputs (into the demo data dir):
  mf.json  -- parameters, array layout, parity samples for the JS feature code
  mf.bin   -- G: k-NN graph (uint16, n x KG), V: value table (uint16-quantised, n x 18 x 3)

Usage: python3 -I build_mf.py <g1-data-dir> <out-dir>
"""
import json, sys, time, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mf_common import load_db, qrot, q_log, q_exp, qmul, qinv, wrap, segment_betas

D_IN, D_OUT = sys.argv[1], sys.argv[2]
K = 15            # neighbourhood size (paper: k = 15)
KG = 32           # k-NN graph degree used to generate next-state candidates
DELTA = 0.1       # drift correction (paper: delta = 0.1)
GAMMA = 0.99      # discount (paper: gamma = 0.99 at 30 Hz)
NTH = 18          # heading bins (paper: 18)
SPEEDS = [0.0, 1.1, 2.5]   # desired-speed bins: idle / walk / run (m/s, from data medians)
LAMBDA_S = 0.6    # reward weight per m/s of speed error
EPS = 1e-4        # added to d^2 in the similarity weights
FPS = 30
MAX_IT = 900
TOL = 2e-3

t00 = time.time()
meta, A = load_db(D_IN)
model = json.load(open(os.path.join(D_IN, 'model.json')))
beta, jnames = segment_betas(model)
starts, stops = A['starts'], A['stops']; sc = A['search_clips']
NA = int(stops[sc].max())
valid = np.zeros(NA, bool)
for c in sc: valid[starts[c]:stops[c] - 2] = True          # need v_i and y_i = v_{i+1}
vidx = np.nonzero(valid)[0].astype(np.int64); n = len(vidx)
g2v = -np.ones(NA + 2, np.int64); g2v[vidx] = np.arange(n)

dof = A['dof'][:NA].astype(np.float64); plp = A['pelvLocalPos'][:NA].astype(np.float64)
plr = A['pelvLocalRot'][:NA].astype(np.float64)
sp = A['simPos'][:NA].astype(np.float64); th = A['simTheta'][:NA].astype(np.float64)

# ---- per-frame velocity v_g = x_{g+1} (-) x_g  (38 = 29 dof + 3 plp + 3 plr + 2 root xy (local) + 1 yaw)
VD = 38
vel = np.zeros((NA, VD))
vel[:-1, 0:29] = dof[1:] - dof[:-1]
vel[:-1, 29:32] = plp[1:] - plp[:-1]
vel[:-1, 32:35] = q_log(qmul(plr[1:], qinv(plr[:-1])))
dpw = sp[1:] - sp[:-1]
c, s = np.cos(-th[:-1]), np.sin(-th[:-1])
vel[:-1, 35] = c * dpw[:, 0] - s * dpw[:, 1]
vel[:-1, 36] = s * dpw[:, 0] + c * dpw[:, 1]
vel[:-1, 37] = wrap(th[1:] - th[:-1])

# ---- feature map  phi(x, v)  so that d(m,m') = || phi(m) - phi(m') ||
SB = np.sqrt(beta.astype(np.float64)); S05 = np.sqrt(0.5)
EX = np.array([1.0, 0, 0]); EZ = np.array([0, 0, 1.0])

def feats(dof_, plr_, plpz_, v_, cv):
    pose = SB * dof_
    nxt = SB * (dof_ + v_[..., 0:29])
    pelv = S05 * np.concatenate([qrot(plr_, EX), qrot(plr_, EZ)], -1)
    h = S05 * plpz_[..., None]
    rootv = cv * np.concatenate([v_[..., 35:37] * FPS, v_[..., 37:38] * FPS], -1)
    return np.concatenate([pose, nxt, pelv, h, rootv], -1)

# C_V: the paper's beta_root weighs per-frame displacement, which vanishes next to the pose terms
# on this data; we instead scale per-second root velocity so it carries ~1/3 of the variance.
tmp = feats(dof[vidx], plr[vidx], plp[vidx, 2], vel[vidx], 1.0)
var_pose = tmp[:, :65].var(0).sum(); var_root = tmp[:, 65:].var(0).sum()
C_V = float(np.sqrt(0.5 * var_pose / var_root))
F = feats(dof[vidx], plr[vidx], plp[vidx, 2], vel[vidx], C_V).astype(np.float32)
DIM = F.shape[1]
print(f'n={n} DIM={DIM} C_V={C_V:.4f}  ({time.time()-t00:.1f}s)', flush=True)
sq = (F.astype(np.float64) ** 2).sum(1).astype(np.float32)

def topk(d2, k):
    p = np.argpartition(d2, k - 1, axis=-1)[..., :k]
    o = np.take_along_axis(d2, p, -1).argsort(-1)
    return np.take_along_axis(p, o, -1)

# ---- exact k-NN graph over DB states (includes self at rank 0)
G = np.zeros((n, KG), np.int64)
for a in range(0, n, 1024):
    b = min(n, a + 1024)
    d2 = sq[a:b, None] + sq[None, :] - 2 * (F[a:b] @ F.T)
    d2[np.arange(b - a), np.arange(a, b)] = -1.0              # force self first
    G[a:b] = topk(d2, KG)
print(f'kNN graph done ({time.time()-t00:.1f}s)', flush=True)

def weights(d2):
    w = 1.0 / (np.maximum(d2, 0) + EPS)
    return w / w.sum(-1, keepdims=True)

# ---- neighbourhoods of DB states, similarity weights, sampled actions (eq.8)
NB = G[:, :K]                                                     # valid-index ids
d2nb = np.maximum(((F[:, None, :] - F[NB]) ** 2).sum(-1), 0)
W = weights(d2nb)                                                 # (n, K)
ACT = np.repeat(W[:, None, :], K, 1)                              # (n, K actions, K weights)
ACT[:, np.arange(K), np.arange(K)] = 1.0
ACT /= ACT.sum(-1, keepdims=True)                                 # a_j = (w with w_j := 1)/(2 - w_j)

# ---- transitions from each DB state for each action: next motion state, task deltas, next-state kNN
gNB = vidx[NB]                                                    # global frame ids of neighbours
vbl = np.einsum('nak,nkd->nad', ACT, vel[gNB])                    # sum a_i v_i
ybl = np.einsum('nak,nkd->nad', ACT, vel[gNB + 1])                # sum a_i y_i
self_v = vel[vidx][:, None, :]; self_y = vel[vidx + 1][:, None, :]
vprime = (1 - DELTA) * vbl + DELTA * self_v                       # nearest DB state of m_i is m_i itself
yprime = (1 - DELTA) * ybl + DELTA * self_y
dofN = dof[vidx][:, None, :] + vprime[..., 0:29]
plrN = qmul(q_exp(vprime[..., 32:35]), np.repeat(plr[vidx][:, None, :], K, 1))
plpzN = plp[vidx, 2][:, None] + vprime[..., 31]
FN = feats(dofN, plrN, plpzN, yprime, C_V).astype(np.float32)    # (n, K, DIM)
DYAW = vprime[..., 37].astype(np.float32)                         # heading change of this frame
SPD = (np.linalg.norm(vprime[..., 35:37], axis=-1) * FPS).astype(np.float32)

# candidate set for next-state kNN: graph neighbours of the successors of the current neighbours
succ = g2v[gNB + 1]                                               # (n, K) valid ids (or -1)
NBN = np.zeros((n, K, K), np.int64); D2N = np.zeros((n, K, K), np.float32)
for a in range(0, n, 512):
    b = min(n, a + 512)
    s_ = succ[a:b]; s_ = np.where(s_ < 0, NB[a:b], s_)
    cand = G[s_].reshape(b - a, -1)                               # (B, K*KG)
    cand = np.sort(cand, 1); dup = np.zeros_like(cand, bool); dup[:, 1:] = cand[:, 1:] == cand[:, :-1]
    Fc = F[cand]                                                  # (B, C, DIM)
    d2 = (FN[a:b] ** 2).sum(-1)[:, :, None] + sq[cand][:, None, :] - 2 * np.einsum('bad,bcd->bac', FN[a:b], Fc)
    d2 = np.where(dup[:, None, :], np.inf, d2)
    t = topk(d2, K)
    NBN[a:b] = np.take_along_axis(np.repeat(cand[:, None, :], K, 1), t, -1)
    D2N[a:b] = np.take_along_axis(d2, t, -1)
WN = weights(D2N).astype(np.float32)                              # (n, K actions, K nbrs)
print(f'transitions done ({time.time()-t00:.1f}s)  mean next-state d={np.sqrt(np.maximum(D2N[...,0],0)).mean():.3f}', flush=True)

# ---- fitted value iteration on samples {DB states} x {theta bins} x {speed bins}
binw = 2 * np.pi / NTH
TH = -np.pi + (np.arange(NTH) + 0.5) * binw                       # bin centres
SPEEDS_A = np.array(SPEEDS)
# reward of taking action j from (i, theta_b, s): evaluated on the resulting heading error / speed
thp = wrap(TH[None, None, :] - DYAW[..., None])                   # (n, K, NTH)
R = -(np.abs(thp)[..., None] + LAMBDA_S * np.abs(SPD[..., None, None] - SPEEDS_A[None, None, None, :]))
R = R.astype(np.float32)                                          # (n, K, NTH, NS)
# fractional circular shift: theta' = theta_b - dyaw  ->  u = b - dyaw/binw
shift = -DYAW / binw
k0 = np.floor(shift).astype(np.int64); fr = (shift - k0).astype(np.float32)
IDX0 = (np.arange(NTH)[None, None, :] + k0[..., None]) % NTH      # (n, K, NTH)
IDX1 = (IDX0 + 1) % NTH
NS = len(SPEEDS)
V = (R.max(1) / (1 - GAMMA)).astype(np.float32) * 0.0            # start at zero (paper)
NBN32 = NBN.astype(np.int32)
IDX0r = IDX0[..., None].repeat(NS, -1); IDX1r = IDX1[..., None].repeat(NS, -1)
for it in range(MAX_IT):
    Vf = V.reshape(n, NTH * NS)
    Gv = np.empty((n, K, NTH, NS), np.float32)
    for a in range(0, n, 2048):
        b = min(n, a + 2048)
        Gv[a:b] = np.einsum('bak,bakd->bad', WN[a:b], Vf[NBN32[a:b]]).reshape(b - a, K, NTH, NS)
    G0 = np.take_along_axis(Gv, IDX0r, 2)
    G1 = np.take_along_axis(Gv, IDX1r, 2)
    Gs = (1 - fr)[..., None, None] * G0 + fr[..., None, None] * G1
    Q = R + GAMMA * Gs
    Vn = Q.max(1)
    diff = float(np.abs(Vn - V).max()); V = Vn
    if it % 25 == 0 or diff < TOL:
        pol = Q.argmax(1)
        print(f'  it {it:4d}  max|dV|={diff:.4f}  V range [{V.min():.1f}, {V.max():.1f}]  ({time.time()-t00:.0f}s)', flush=True)
    if diff < TOL: break

# ---- export
os.makedirs(D_OUT, exist_ok=True)
vmin, vmax = float(V.min()), float(V.max())
Vq = np.round((V - vmin) / (vmax - vmin) * 65535).astype(np.uint16)
Gq = G.astype(np.uint16)
blob = bytearray(); arrays = {}
def put(name, arr):
    global blob
    while len(blob) % 8: blob += b'\0'
    arrays[name] = {'dtype': str(arr.dtype), 'shape': list(arr.shape), 'offset': len(blob)}
    blob += arr.tobytes()
put('G', Gq); put('V', Vq)
open(os.path.join(D_OUT, 'mf.bin'), 'wb').write(bytes(blob))
probe = [0, 1234, n // 2, n - 1]
info = {
    'n': n, 'na': NA, 'k': K, 'kg': KG, 'delta': DELTA, 'gamma': GAMMA, 'n_theta': NTH, 'speeds': SPEEDS,
    'lambda_s': LAMBDA_S, 'eps': EPS, 'fps': FPS, 'c_v': C_V, 'beta': [float(x) for x in beta],
    'joint_names': jnames, 'dim': DIM, 'v_min': vmin, 'v_max': vmax, 'vi_iterations': it + 1,
    'vi_final_delta': diff, 'arrays': arrays,
    'feature_layout': ['sqrt(beta)*dof (29)', 'sqrt(beta)*(dof+ddof) (29)', 'sqrt(.5)*[R(plr)ex, R(plr)ez] (6)',
                       'sqrt(.5)*pelvis_z (1)', 'c_v*[root vx, vy (m/s, local), yaw rate (rad/s)] (3)'],
    'parity': {'rows': probe, 'valid_global': [int(vidx[p]) for p in probe],
               'F': [[round(float(x), 6) for x in F[p]] for p in probe]},
}
json.dump(info, open(os.path.join(D_OUT, 'mf.json'), 'w'))
print(f'wrote mf.bin ({len(blob)/1e6:.1f} MB) + mf.json  total {time.time()-t00:.0f}s', flush=True)
