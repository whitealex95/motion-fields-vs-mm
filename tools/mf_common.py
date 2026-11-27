import json, numpy as np

def load_db(D):
    meta = json.load(open(D + '/mm.json')); buf = open(D + '/mm.bin', 'rb').read()
    A = {}
    for n, h in meta['arrays'].items():
        dt = np.int32 if h['dtype'] == 'int32' else np.float32
        cnt = int(np.prod(h['shape'])) if h['shape'] else 0
        A[n] = np.frombuffer(buf, dtype=dt, count=cnt, offset=h['offset']).reshape(h['shape']).copy()
    return meta, A

def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0); w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)
def qinv(q): return q * np.array([1, -1, -1, -1], dtype=q.dtype)
def qrot(q, v):
    u = q[..., 1:]; w = q[..., :1]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)
def q_log(q):  # scaled angle axis (2 log q)
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]; l = np.linalg.norm(v, axis=-1, keepdims=True)
    half = np.where(l < 1e-6, 1.0, np.arctan2(l, q[..., :1]) / np.maximum(l, 1e-12))
    return 2 * half * v
def q_exp(r):  # inverse of q_log
    h = r / 2; a = np.linalg.norm(h, axis=-1, keepdims=True)
    s = np.where(a < 1e-6, 1.0, np.sin(a) / np.maximum(a, 1e-12)); c = np.cos(a)
    return np.concatenate([c, s * h], -1)
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi

def joint_betas(model):
    bodies = model['bodies']; n = len(bodies)
    beta = np.zeros(29, np.float32)
    for bi, b in enumerate(bodies):
        if b['axis'] is None: continue
        kids = [c for c in bodies if c['parent'] == bi]
        L = max([float(np.linalg.norm(c['pos'])) for c in kids], default=0.10)
        beta[b['qadr'] - 7] = max(L, 0.05)
    return beta

def fk_zero(model):
    bodies = model['bodies']; n = len(bodies)
    wp = [None] * n; wq = [None] * n
    for i, b in enumerate(bodies):
        if b['parent'] < 0:
            wp[i] = np.array(b['pos'], float); wq[i] = np.array(b['quat'], float); continue
        p = b['parent']
        wp[i] = wp[p] + qrot(wq[p], np.array(b['pos'], float))
        wq[i] = qmul(wq[p], np.array(b['quat'], float))
    return {b['name']: wp[i] for i, b in enumerate(bodies)}

def segment_betas(model):
    """MF eq.1 weights beta_i = length of the bone each joint rotates (G1 hip/waist/shoulder/wrist
    triples share one location, so each triple gets the length of the segment it drives)."""
    P = fk_zero(model)
    L = lambda a, b: float(np.linalg.norm(P[a] - P[b]))
    seg = {}
    for s in ('left', 'right'):
        thigh = L(f'{s}_hip_pitch_link', f'{s}_knee_link'); shin = L(f'{s}_knee_link', f'{s}_ankle_pitch_link')
        upper = L(f'{s}_shoulder_pitch_link', f'{s}_elbow_link'); fore = L(f'{s}_elbow_link', f'{s}_wrist_yaw_link')
        for j in ('hip_pitch', 'hip_roll', 'hip_yaw'): seg[f'{s}_{j}_link'] = thigh
        seg[f'{s}_knee_link'] = shin
        for j in ('ankle_pitch', 'ankle_roll'): seg[f'{s}_{j}_link'] = 0.10
        for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw'): seg[f'{s}_{j}_link'] = upper
        seg[f'{s}_elbow_link'] = fore
        for j in ('wrist_roll', 'wrist_pitch', 'wrist_yaw'): seg[f'{s}_{j}_link'] = 0.08
    torso = L('waist_yaw_link', 'left_shoulder_pitch_link')
    for j in ('waist_yaw', 'waist_roll', 'torso'): seg[f'{j}_link'] = torso
    beta = np.zeros(29, np.float32); names = [''] * 29
    for b in model['bodies']:
        if b['axis'] is None: continue
        beta[b['qadr'] - 7] = seg[b['name']]; names[b['qadr'] - 7] = b['name'].replace('_link', '')
    return beta, names
