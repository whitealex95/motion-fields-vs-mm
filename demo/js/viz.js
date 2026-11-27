// 2D canvas visualisations for the MM / MF inspectors.

export const MM_COLOR = '#f0905a';
export const MF_COLOR = '#4fc7b8';
export const CLIP_COLORS = ['#5b8fd9', '#a9c8f0', '#e8853d', '#f5c08a', '#5fb35a', '#a6da9c'];
export const CLIP_SHORT = ['walk1', 'walk1M', 'run1', 'run1M', 'push', 'pushM'];
const INK = '#e9e6df', MUTED = '#9c988f', FAINT = '#55534e', GRID = '#2c2b28';

export function fitCanvas(cv) {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const r = cv.getBoundingClientRect();
  const w = Math.max(10, Math.round(r.width)), h = Math.max(10, Math.round(r.height));
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace'; ctx.textBaseline = 'middle';
  return { ctx, w, h };
}

// ---- DB timeline: one row per search clip ----
export function timelineGeom(w, h, starts, stops, clips) {
  const LBL = 92, top = 4, rowH = (h - top - 4) / clips.length;
  const rows = clips.map((c, r) => ({ c, y: top + r * rowH + rowH / 2, s: starts[c], e: stops[c] }));
  const x = (g, c) => { const row = rows.find((q) => q.c === c); return LBL + (g - row.s) / (row.e - row.s) * (w - LBL - 6); };
  const y = (c) => rows.find((q) => q.c === c).y;
  return { rows, x, y, LBL, rowH };
}
export function drawTimelineBase(ctx, w, h, geo) {
  for (const r of geo.rows) {
    ctx.fillStyle = MUTED; ctx.textAlign = 'left'; ctx.fillText(CLIP_SHORT[r.c] || String(r.c), 4, r.y);
    ctx.fillStyle = CLIP_COLORS[r.c] + '33'; ctx.fillRect(geo.LBL, r.y - geo.rowH * 0.32, w - geo.LBL - 6, geo.rowH * 0.64);
  }
}
export function dot(ctx, x, y, r, fill, stroke) {
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
}
export function arc(ctx, x0, y0, x1, y1, color, alpha) {
  ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = 1.6;
  const mx = (x0 + x1) / 2, my = Math.min(y0, y1) - 14 - Math.abs(x1 - x0) * 0.05;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.quadraticCurveTo(mx, my, x1, y1); ctx.stroke();
  ctx.globalAlpha = 1;
}

// ---- zoom strip: +-W frames around a centre frame of one clip ----
export function drawZoomBase(ctx, w, h, clip, center, W, s, e) {
  const L = 92, x = (g) => L + (g - (center - W)) / (2 * W) * (w - L - 6);
  ctx.fillStyle = MUTED; ctx.textAlign = 'left'; ctx.fillText(`${CLIP_SHORT[clip]} ±${W}f`, 4, h / 2);
  ctx.strokeStyle = GRID; ctx.lineWidth = 1;
  for (let g = center - W; g <= center + W; g++) {
    if (g < s || g >= e) continue;
    const xx = x(g); ctx.beginPath(); ctx.moveTo(xx, h * 0.3); ctx.lineTo(xx, h * 0.7); ctx.stroke();
  }
  ctx.fillStyle = CLIP_COLORS[clip] + '30';
  ctx.fillRect(Math.max(L, x(s)), h * 0.3, Math.min(w - 6, x(e)) - Math.max(L, x(s)), h * 0.4);
  return x;
}

// ---- time series ----
export function drawSeries(ctx, x0, y0, w, h, series, opts) {
  const { tMin, tMax, yMin, yMax, title, unit, marks } = opts;
  ctx.strokeStyle = GRID; ctx.lineWidth = 1; ctx.strokeRect(x0, y0, w, h);
  ctx.fillStyle = MUTED; ctx.textAlign = 'left'; ctx.fillText(title, x0 + 4, y0 + 8);
  ctx.textAlign = 'right'; ctx.fillStyle = FAINT;
  ctx.fillText(`${yMax}${unit || ''}`, x0 - 3, y0 + 5); ctx.fillText(`${yMin}`, x0 - 3, y0 + h - 4);
  const X = (t) => x0 + (t - tMin) / (tMax - tMin) * w, Y = (v) => y0 + h - (Math.min(Math.max(v, yMin), yMax) - yMin) / (yMax - yMin) * h;
  if (marks) for (const m of marks) {
    if (m.t < tMin) continue;
    ctx.strokeStyle = '#6b6862'; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(m.t), y0); ctx.lineTo(X(m.t), y0 + h); ctx.stroke(); ctx.setLineDash([]);
    if (m.label) { ctx.fillStyle = FAINT; ctx.textAlign = 'left'; ctx.fillText(m.label, X(m.t) + 3, y0 + h - 7); }
  }
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.6; if (s.dash) ctx.setLineDash(s.dash);
    ctx.beginPath(); let first = true;
    for (let i = 0; i < s.t.length; i++) {
      if (s.t[i] < tMin) continue;
      const v = s.v[i]; if (v == null || !isFinite(v)) { first = true; continue; }
      if (first) { ctx.moveTo(X(s.t[i]), Y(v)); first = false; } else ctx.lineTo(X(s.t[i]), Y(v));
    }
    ctx.stroke(); ctx.setLineDash([]);
  }
  return { X, Y };
}

export function legend(ctx, x, y, items) {
  let cx = x;
  for (const it of items) {
    ctx.fillStyle = it.color; ctx.fillRect(cx, y - 1, 12, 3);
    ctx.fillStyle = INK; ctx.textAlign = 'left'; ctx.fillText(it.label, cx + 16, y);
    cx += 22 + ctx.measureText(it.label).width + 10;
  }
}
export { INK, MUTED, FAINT, GRID };
