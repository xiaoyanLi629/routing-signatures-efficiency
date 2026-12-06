// "Why a pairwise p-value lies": a toy cohort (illustration, not HCP data) analysed live in the browser with the three
// tests of the paper. The paper's own numbers sit beside it. See stats.js for the simulation rule.
import { makeCohort, corrMatrix, observed, permutationNull, nullSummary, permP, tLog10P, repeatedCohorts } from './stats.js';

const $ = (s, r = document) => r.querySelector(s);
const MINUS = '−';
const SUP = { '-': MINUS, 0: '⁰', 1: '¹', 2: '²', 3: '³' };
const sg = (x, d = 3) => (x < 0 ? MINUS : '+') + Math.abs(x).toFixed(d);

// p-value formatting from log10 p
function fmtP(l, atFloor = false) {
  if (l > -3) { const p = Math.pow(10, l); const s = p >= 0.1 ? p.toFixed(2) : p.toPrecision(2); return { html: (atFloor ? '≤ ' : '') + s, text: (atFloor ? 'at most ' : '') + s, m: null }; }
  let e = Math.floor(l), m = Math.pow(10, l - e);
  if (m >= 9.95) { m = 1; e += 1; }
  const ms = m.toFixed(1);
  return { html: `${atFloor ? '≤ ' : ''}${ms}×10<sup>${MINUS}${Math.abs(e)}</sup>`, text: `${atFloor ? 'at most ' : ''}${ms} times 10 to the ${e}`, m: ms, e };
}

export function initPairwise(N, reduced) {
  const P = N.pairwise;
  const DEFAULT = { n: 50, rhoLow: P.mean_pair_r_low, gap: P.mean_pair_r_high - P.mean_pair_r_low, seed: 710 };
  const B = 10000;
  const S = { ...DEFAULT };
  let sim = null, marker = 0, dragged = false, plot = null;

  const canvas = $('#pairCanvas'), ruler = $('#rulerCanvas'), box = $('#plotbox'), mk = $('#marker');
  const inN = $('#inN'), inRho = $('#inRho'), inGap = $('#inGap');
  inN.value = S.n; inRho.value = S.rhoLow; inGap.value = S.gap;

  // ---- paper column ----
  const pp = (p) => { const l = Math.log10(p); return fmtP(l).html; };
  $('#pnPaper').innerHTML = pp(P.naive_p);
  $('#plPaper').innerHTML = pp(P.loo_p);
  $('#ppPaper').innerHTML = pp(P.perm_p);

  function compute() {
    const rhoH = Math.min(0.97, S.rhoLow + S.gap);
    const c = makeCohort(S.n, S.n, rhoH, S.rhoLow, S.seed);
    const C = corrMatrix(c);
    const obs = observed(c, C);
    const nullVals = permutationNull(c, C, B, 12345);
    const ns = nullSummary(nullVals);
    sim = { c, C, obs, ns, rhoH, nullVals };
    marker = obs.naive.delta; dragged = false;
    const range = Math.max(0.06, 4.0 * ns.sd, 1.15 * Math.abs(obs.naive.delta), 1.15 * Math.abs(obs.loo.diff));
    sim.xmax = Math.ceil(range / 0.02) * 0.02;
    sim.rulerMax = Math.max(35, Math.ceil((Math.max(-obs.naive.log10p, 30) + 3) / 5) * 5);
  }

  const css = (v) => getComputedStyle(canvas).getPropertyValue(v).trim();
  function sizeCanvas(cv) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { g, w, h };
  }
  const rgba = (hex, a) => { const h = hex.replace('#', ''); const v = [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); return `rgba(${v[0]},${v[1]},${v[2]},${a})`; };

  function pAt(x) {
    const naiveT = Math.abs(x) / sim.obs.naive.se;
    const lN = tLog10P(naiveT, sim.obs.naive.df);
    const pm = permP(sim.ns.sortedAbs, x);
    return { lN, pm, lP: Math.log10(pm.p) };
  }

  function drawPlot() {
    const { g, w, h } = sizeCanvas(canvas);
    const ink = css('--slide-ink') || '#E9EEF8', mute = css('--slide-mute') || '#93A1BD', line = css('--slide-line') || '#222F4B';
    const cX = css('--dti-x') || '#FF4D5E', cY = css('--dti-y') || '#3DDC84', cZ = css('--dti-z') || '#4D8DFF';
    g.clearRect(0, 0, w, h);
    const padL = 12, padR = 12, top = 6, axisH = 46, rowsH = (h - top - axisH) / 3;
    const xmax = sim.xmax, xs = (x) => padL + ((x + xmax) / (2 * xmax)) * (w - padL - padR);
    plot = { padL, padR, w, xmax };
    const { obs, ns } = sim;
    const at = pAt(marker);
    const rows = [
      { c: cX, label: `Naive pairwise t (${obs.naive.pairsHigh.toLocaleString('en')} + ${obs.naive.pairsLow.toLocaleString('en')} pairs)`, p: fmtP(at.lN) },
      { c: cZ, label: `Subject-level LOO Welch t (${S.n} + ${S.n})`, p: fmtP(obs.loo.log10p) },
      { c: cY, label: `Label permutation (${B.toLocaleString('en')})`, p: fmtP(at.lP, at.pm.atFloor) },
    ];
    g.font = '500 12.5px Bricolage, system-ui, sans-serif'; g.textBaseline = 'alphabetic';
    const peak = rowsH - 34;
    rows.forEach((r, k) => {
      const y0 = top + k * rowsH, base = y0 + rowsH - 8;
      // label and p-value
      g.fillStyle = mute; g.textAlign = 'left'; g.fillText(r.label, padL, y0 + 14);
      g.fillStyle = ink; g.font = '620 13.5px Bricolage, system-ui, sans-serif';
      let x = padL; const pre = 'p = '; g.fillText(pre, x, y0 + 31); x += g.measureText(pre).width;
      if (r.p.m) {
        const a = `${r.p.m}×10`; g.fillText(a, x, y0 + 31); x += g.measureText(a).width;
        g.font = '620 9.5px Bricolage, system-ui, sans-serif'; g.fillText(`${MINUS}${Math.abs(r.p.e)}`, x + 1, y0 + 25);
      } else { g.fillText(r.p.html.replace('≤ ', '≤ '), x, y0 + 31); }
      g.font = '500 12.5px Bricolage, system-ui, sans-serif';
      // curve or histogram
      const obsX = k === 1 ? obs.loo.diff : marker;
      g.lineWidth = 1.5;
      if (k < 2) {
        const sd = k === 0 ? obs.naive.se : obs.loo.se;
        const pts = [];
        for (let i = 0; i <= 400; i++) { const xv = -xmax + (2 * xmax * i) / 400; pts.push([xs(xv), base - peak * Math.exp(-(xv * xv) / (2 * sd * sd)), xv]); }
        g.beginPath(); g.moveTo(pts[0][0], base); pts.forEach((p) => g.lineTo(p[0], p[1])); g.lineTo(pts[pts.length - 1][0], base); g.closePath();
        g.fillStyle = rgba(r.c, 0.28); g.fill();
        // tails beyond the observed value
        g.beginPath(); let open = false;
        pts.forEach((p) => { if (Math.abs(p[2]) >= Math.abs(obsX)) { if (!open) { g.moveTo(p[0], base); open = true; } g.lineTo(p[0], p[1]); } else if (open) { g.lineTo(p[0], base); g.closePath(); open = false; } });
        if (open) { g.lineTo(pts[pts.length - 1][0], base); g.closePath(); }
        g.fillStyle = rgba(r.c, 0.85); g.fill();
        g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.strokeStyle = r.c; g.stroke();
      } else {
        const nb = 60, bins = new Float64Array(nb), bw = (2 * xmax) / nb;
        for (const v of sim.nullVals) { const j = Math.floor((v + xmax) / bw); if (j >= 0 && j < nb) bins[j]++; }
        const mx = Math.max(...bins);
        for (let j = 0; j < nb; j++) {
          const xv = -xmax + (j + 0.5) * bw, hh = (bins[j] / mx) * peak;
          g.fillStyle = Math.abs(xv) >= Math.abs(obsX) ? rgba(r.c, 0.95) : rgba(r.c, 0.42);
          g.fillRect(xs(-xmax + j * bw) + 0.5, base - hh, Math.max(1, xs(-xmax + (j + 1) * bw) - xs(-xmax + j * bw) - 1), hh);
        }
      }
      // baseline
      g.strokeStyle = line; g.lineWidth = 1; g.beginPath(); g.moveTo(padL, base + 0.5); g.lineTo(w - padR, base + 0.5); g.stroke();
      // observed marker
      g.setLineDash(k === 1 ? [] : [4, 3]); g.strokeStyle = ink; g.lineWidth = k === 1 ? 1.6 : 1.4;
      g.beginPath(); g.moveTo(xs(obsX), y0 + 36); g.lineTo(xs(obsX), base); g.stroke(); g.setLineDash([]);
    });
    // faint link of the shared marker through the middle row
    g.setLineDash([1, 4]); g.strokeStyle = mute; g.globalAlpha = 0.5; g.beginPath(); g.moveTo(xs(marker), top + rowsH); g.lineTo(xs(marker), top + 2 * rowsH); g.stroke(); g.globalAlpha = 1; g.setLineDash([]);
    // marker handle and label
    const hx = xs(marker), hy = top + 40;
    g.fillStyle = ink; g.beginPath(); g.arc(hx, hy - 2, 6, 0, 2 * Math.PI); g.fill();
    g.fillStyle = '#070B14'; g.beginPath(); g.arc(hx, hy - 2, 2.4, 0, 2 * Math.PI); g.fill();
    g.font = '560 12px Bricolage, system-ui, sans-serif'; g.fillStyle = ink;
    const lab = `observed Δr = ${sg(marker, 3)}`;
    const tw = g.measureText(lab).width;
    g.textAlign = hx + 14 + tw > w - 6 ? 'right' : 'left';
    g.fillText(lab, hx + (g.textAlign === 'left' ? 12 : -12), hy + 2);
    // LOO observed label
    g.font = '500 11.5px Bricolage, system-ui, sans-serif'; g.fillStyle = mute;
    const lx = xs(obs.loo.diff), ly = top + rowsH + 38;
    g.textAlign = lx + 150 > w ? 'right' : 'left';
    g.fillText(w < 520 ? `observed ${sg(obs.loo.diff, 3)}` : `observed LOO difference ${sg(obs.loo.diff, 3)}`, lx + (g.textAlign === 'left' ? 8 : -8), ly);
    // axis
    const ay = top + 3 * rowsH + 6;
    g.textAlign = 'center'; g.fillStyle = mute; g.font = '500 11.5px Bricolage, system-ui, sans-serif'; g.strokeStyle = mute; g.lineWidth = 1;
    const step = xmax > 0.16 ? 0.1 : 0.05;
    for (let v = -Math.floor(xmax / step) * step; v <= xmax + 1e-9; v += step) { g.beginPath(); g.moveTo(xs(v), ay - 5); g.lineTo(xs(v), ay); g.stroke(); g.fillText(Math.abs(v) < 1e-9 ? '0' : (v < 0 ? MINUS : '') + Math.abs(v).toFixed(2), xs(v), ay + 14); }
    g.fillText('High − low difference in routing consistency (Δr)', (w + padL - padR) / 2, ay + 32);
    g.textAlign = 'right'; g.font = '500 11px Bricolage, system-ui, sans-serif'; if (w >= 520) g.fillText('simulated cohort, an illustration', w - 8, top + 12);
    // marker overlay position
    mk.style.left = `${xs(marker)}px`;
    mk.setAttribute('aria-valuemin', (-xmax).toFixed(3)); mk.setAttribute('aria-valuemax', xmax.toFixed(3)); mk.setAttribute('aria-valuenow', marker.toFixed(4));
    mk.setAttribute('aria-valuetext', `${marker >= 0 ? 'plus' : 'minus'} ${Math.abs(marker).toFixed(3)}`);
  }

  function drawRuler() {
    const { g, w, h } = sizeCanvas(ruler);
    const ink = css('--slide-ink'), mute = css('--slide-mute'), line = css('--slide-line');
    const cX = css('--dti-x'), cY = css('--dti-y'), cZ = css('--dti-z');
    g.clearRect(0, 0, w, h);
    const padL = 12, padR = 22, L = sim.rulerMax, xs = (l) => padL + (-l / L) * (w - padL - padR);
    const at = pAt(marker);
    const lanes = [
      { name: 'Naive pairwise', c: cX, toy: at.lN, paper: Math.log10(P.naive_p) },
      { name: 'Subject-level', c: cZ, toy: sim.obs.loo.log10p, paper: Math.log10(P.loo_p) },
      { name: 'Permutation', c: cY, toy: at.lP, paper: Math.log10(P.perm_p) },
    ];
    const y = [30, 56, 82], axisY = 106;
    g.font = '500 11.5px Bricolage, system-ui, sans-serif'; g.textBaseline = 'alphabetic';
    // axis
    g.strokeStyle = mute; g.fillStyle = mute; g.lineWidth = 1; g.textAlign = 'center';
    g.beginPath(); g.moveTo(padL, axisY); g.lineTo(w - padR, axisY); g.stroke();
    const tickEvery = L > 60 ? 20 : 5;
    for (let l = 0; l <= L; l += tickEvery) {
      g.beginPath(); g.moveTo(xs(-l), axisY); g.lineTo(xs(-l), axisY + 4); g.stroke();
      if (l === 0) g.fillText('1', xs(0), axisY + 16); else { g.fillText(`10`, xs(-l) - 4, axisY + 16); g.font = '500 8.5px Bricolage, system-ui, sans-serif'; g.fillText(`${MINUS}${l}`, xs(-l) + 8, axisY + 11); g.font = '500 11.5px Bricolage, system-ui, sans-serif'; }
    }
    // lanes
    lanes.forEach((ln, k) => {
      g.strokeStyle = line; g.beginPath(); g.moveTo(padL, y[k]); g.lineTo(w - padR, y[k]); g.stroke();
      const xt = Math.min(xs(ln.toy), w - padR), xp = xs(ln.paper);
      // paper marker (hollow)
      g.strokeStyle = ln.c; g.lineWidth = 1.6; g.beginPath(); g.arc(xp, y[k], 5.5, 0, 2 * Math.PI); g.stroke();
      // toy marker (filled)
      g.fillStyle = ln.c; g.beginPath(); g.arc(xt, y[k], 5, 0, 2 * Math.PI); g.fill();
      g.fillStyle = ink; g.textAlign = 'left'; g.font = '560 11.5px Bricolage, system-ui, sans-serif';
      const lx = Math.max(xt, xp);
      const room = w - padR - lx;
      const lab = ln.name;
      if (room > 110) g.fillText(lab, lx + 12, y[k] + 4); else { g.textAlign = 'right'; g.fillText(lab, Math.min(xt, xp) - 12, y[k] + 4); }
      g.font = '500 11.5px Bricolage, system-ui, sans-serif';
    });
    // the gap between the naive and the permutation p-values
    const lN = lanes[0].toy, lP = lanes[2].toy;
    const x1 = xs(lP), x2 = Math.min(xs(lN), w - padR);
    g.strokeStyle = ink; g.lineWidth = 1.2; g.beginPath(); g.moveTo(x1, 8); g.lineTo(x2, 8); g.moveTo(x1, 4); g.lineTo(x1, 12); g.moveTo(x2, 4); g.lineTo(x2, 12); g.stroke();
    g.fillStyle = ink; g.textAlign = 'center'; g.font = '620 12px Bricolage, system-ui, sans-serif';
    const orders = lP - lN;
    const txt = `${at.pm.atFloor ? 'at least ' : ''}${Math.round(orders)} orders of magnitude`;
    const tx = Math.min(Math.max((x1 + x2) / 2, 80), w - 80);
    const pw = g.measureText(txt).width + 12;
    g.fillStyle = '#070B14'; g.fillRect(tx - pw / 2, 0, pw, 17); g.fillStyle = ink; g.fillText(txt, tx, 13);
    g.textAlign = 'left'; g.font = '500 11px Bricolage, system-ui, sans-serif'; g.fillStyle = mute;
    g.fillText(w < 520 ? '● simulated toy cohort   ○ the paper, HCP data' : '● this toy cohort   ○ the paper, HCP data', padL, axisY + 32);
    g.fillText('p-value, one tick per order of magnitude', padL, axisY + 46);
  }

  function readouts() {
    const at = pAt(marker), { obs, ns } = sim;
    $('#pn').innerHTML = fmtP(at.lN).html;
    $('#pl').innerHTML = fmtP(obs.loo.log10p).html;
    $('#pp').innerHTML = fmtP(at.lP, at.pm.atFloor).html;
    const ratio = ns.sd / obs.naive.se;
    $('#outN').textContent = S.n;
    $('#outRho').textContent = `r = ${S.rhoLow.toFixed(3)}`;
    $('#outGap').textContent = sg(S.gap, 3);
    const orders = at.lP - at.lN;
    $('#gapNote').innerHTML = `Here the naive null is <b>${ratio.toFixed(1)}×</b> narrower than the permutation null (paper: 4.9×), and the naive <i>p</i> is ${at.pm.atFloor ? 'at least ' : ''}<b>${Math.round(orders)}</b> orders of magnitude smaller than the permutation <i>p</i> (paper: about 28). ` +
      (dragged ? `The marker was dragged; this cohort’s own difference is ${sg(obs.naive.delta, 3)}. <button class="btn" id="btnReset" type="button">Back to the cohort’s value</button>` : `Marker at the cohort’s own difference, ${sg(obs.naive.delta, 3)}; in the paper it is ${sg(P.pair_delta, 3)}.`);
    const b = $('#btnReset'); if (b) b.addEventListener('click', () => { marker = sim.obs.naive.delta; dragged = false; refresh(false); });
    $('#pairSr').textContent = `Marker at ${sg(marker, 3)}. Naive pairwise p ${fmtP(at.lN).text}. Subject-level p ${fmtP(obs.loo.log10p).text}. Label permutation p ${fmtP(at.lP, at.pm.atFloor).text}.`;
  }

  let pending = false;
  function refresh(recompute = true) {
    if (recompute) compute();
    readouts(); drawPlot(); drawRuler();
  }
  const schedule = () => { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; refresh(true); }); };

  // ---- controls ----
  inN.addEventListener('input', () => { S.n = +inN.value; schedule(); });
  inRho.addEventListener('input', () => { S.rhoLow = +inRho.value; schedule(); });
  inGap.addEventListener('input', () => { S.gap = +inGap.value; schedule(); });
  const syncInputs = () => { inN.value = S.n; inRho.value = S.rhoLow; inGap.value = S.gap; };
  $('#btnNew').addEventListener('click', () => { S.seed = (S.seed * 48271) % 2147483647; refresh(true); });
  $('#btnPaper').addEventListener('click', () => { Object.assign(S, DEFAULT); syncInputs(); refresh(true); });
  $('#btnNull').addEventListener('click', () => { S.gap = 0; syncInputs(); refresh(true); });

  // ---- marker: drag anywhere on the plot, or use the arrow keys ----
  const setMarkerFromX = (clientX) => {
    const r = canvas.getBoundingClientRect();
    const v = ((clientX - r.left - plot.padL) / (r.width - plot.padL - plot.padR)) * 2 * plot.xmax - plot.xmax;
    marker = Math.max(-0.985 * plot.xmax, Math.min(0.985 * plot.xmax, v)); dragged = true;
    readouts(); drawPlot(); drawRuler();
  };
  let dragging = false;
  box.addEventListener('pointerdown', (e) => { dragging = true; box.setPointerCapture(e.pointerId); setMarkerFromX(e.clientX); });
  box.addEventListener('pointermove', (e) => { if (dragging) setMarkerFromX(e.clientX); });
  box.addEventListener('pointerup', () => { dragging = false; });
  box.addEventListener('pointercancel', () => { dragging = false; });
  mk.addEventListener('keydown', (e) => {
    const k = e.shiftKey ? 0.01 : 0.0025;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') { marker = Math.max(-0.985 * plot.xmax, marker - k); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') { marker = Math.min(0.985 * plot.xmax, marker + k); }
    else if (e.key === 'Home') { marker = sim.obs.naive.delta; dragged = false; }
    else return;
    if (e.key !== 'Home') dragged = true;
    e.preventDefault(); readouts(); drawPlot(); drawRuler();
  });

  // ---- how often does each test claim an effect? ----
  const fp = $('#fpbars'), btnRun = $('#btnRun');
  const fpHint = () => { fp.innerHTML = '<span class="hint2">Not run yet. With a true difference of 0, a sound test calls about 5 % of cohorts significant. Press the button to see what each test does.</span>'; };
  fpHint();
  let running = false;
  btnRun.addEventListener('click', async () => {
    if (running) return; running = true; btnRun.disabled = true;
    const K = 150, rhoH = Math.min(0.97, S.rhoLow + S.gap);
    const gen = repeatedCohorts(S.n, S.n, rhoH, S.rhoLow, K, S.seed * 1000 + 17, 300);
    const names = [['Naive pairwise t', 'var(--dti-x)'], ['Subject-level LOO', 'var(--dti-z)'], ['Label permutation', 'var(--dti-y)']];
    const cap = S.gap < 1e-9 ? 'no true difference: share of cohorts called significant (p &lt; 0.05); a sound test stays near 5 %' : `true difference ${sg(S.gap, 3)}: share of cohorts called significant (p &lt; 0.05)`;
    fp.innerHTML = `<span class="hint2" id="fpcap"></span>` + names.map(([n, c]) => `<div class="fp" style="--c:${c}"><span>${n}</span><span class="track"><i class="fill"></i></span><span class="pc"></span></div>`).join('');
    const fills = fp.querySelectorAll('.fill'), pcs = fp.querySelectorAll('.pc');
    let last = null, i = 0;
    for (const r of gen) {
      last = r; i++;
      if (i % 6 === 0 || r.done === K) {
        [r.naive, r.loo, r.perm].forEach((v, k) => { fills[k].style.width = `${(100 * v) / r.done}%`; pcs[k].textContent = `${Math.round((100 * v) / r.done)} % of ${r.done}`; });
        $('#fpcap').innerHTML = (r.done < K ? `Running ${r.done} of ${K}. ` : '') + cap;
        await new Promise((res) => setTimeout(res, 0));
      }
    }
    running = false; btnRun.disabled = false;
  });

  new ResizeObserver(() => { if (sim) { drawPlot(); drawRuler(); } }).observe(box);
  document.fonts && document.fonts.ready.then(() => { if (sim) { drawPlot(); drawRuler(); } });
  refresh(true);
  return { state: S, refresh };
}
