// Look-ahead ghosts: where will the character be in 0.33 / 0.66 / 1.0 s?
//  * rollout: step a state clone of the controller 30 times with the current command held fixed
//    (what will actually happen if the command does not change -- both MM and MF are deterministic)
//  * clipContinuation: read the next 30 frames of one DB clip, re-rooted at the character
//    (MM: the clip it is playing = its plan tau(i); MF: its dominant neighbour, which it never commits to)

export const HORIZONS = [10, 20, 30];
const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };

export function rollout(clone, stepFn, n = 30) {
  const poses = [], path = [];
  for (let k = 1; k <= n; k++) {
    const q = stepFn(clone);
    path.push([clone.rootPos[0], clone.rootPos[1]]);
    if (HORIZONS.includes(k)) poses.push(Float64Array.from(q));
  }
  return { poses, path };
}

function qposAt(A, g, x, y, yaw) {
  const out = new Float64Array(36), c = Math.cos(yaw), s = Math.sin(yaw);
  const px = A.pelvLocalPos[g * 3], py = A.pelvLocalPos[g * 3 + 1], pz = A.pelvLocalPos[g * 3 + 2];
  out[0] = x + c * px - s * py; out[1] = y + s * px + c * py; out[2] = pz;
  const hw = Math.cos(yaw / 2), hz = Math.sin(yaw / 2), r = A.pelvLocalRot, o = g * 4;   // yaw quat (hw,0,0,hz) * plr
  out[3] = hw * r[o] - hz * r[o + 3]; out[4] = hw * r[o + 1] - hz * r[o + 2];
  out[5] = hw * r[o + 2] + hz * r[o + 1]; out[6] = hw * r[o + 3] + hz * r[o];
  for (let j = 0; j < 29; j++) out[7 + j] = A.dof[g * 29 + j];
  return out;
}

export function clipContinuation(A, g0, rootPos, rootYaw, n = 30) {
  const end = A.stops[A.clip_id[g0]] - 1, poses = [], path = [];
  let x = rootPos[0], y = rootPos[1], yaw = rootYaw;
  for (let k = 1; k <= n; k++) {
    const a = Math.min(g0 + k - 1, end), b = Math.min(g0 + k, end);
    if (b > a) {                                     // apply the clip's own root motion, re-rooted at the character
      const th = A.simTheta[a], dx = A.simPos[b * 3] - A.simPos[a * 3], dy = A.simPos[b * 3 + 1] - A.simPos[a * 3 + 1];
      const lx = Math.cos(-th) * dx - Math.sin(-th) * dy, ly = Math.sin(-th) * dx + Math.cos(-th) * dy;
      x += Math.cos(yaw) * lx - Math.sin(yaw) * ly; y += Math.sin(yaw) * lx + Math.cos(yaw) * ly;
      yaw += wrap(A.simTheta[b] - th);
    }
    path.push([x, y]);
    if (HORIZONS.includes(k)) poses.push(qposAt(A, b, x, y, yaw));
  }
  return { poses, path, clipEnd: g0 + n > end };
}
