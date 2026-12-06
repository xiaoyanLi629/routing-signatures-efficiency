// "Sparser than what?": Gini coefficient of expert use in three open-weight MoE models, for any set of pooled layers,
// against the cortical Gini of the paper. Counts are model outputs (data/moe_layers.json), cortex values are group-level.
import { gini } from './stats.js';

const $ = (s, r = document) => r.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
const MINUS = '−';

const MODELS = [
  { id: 'Switch-8', note: '8 experts, top-1', k: '8' },
  { id: 'Qwen-MoE', note: '60 routed experts, top-4', k: '60' },
  { id: 'DeepSeek-16B', note: '64 routed experts, top-6', k: '64' },
];

export async function initMoe(N, reduced) {
  const data = await fetch('data/moe_layers.json').then((r) => r.json());
  const cortex = N.cortex_gini.full_360, cortexK = N.cortex_gini.k;
  let model = 'DeepSeek-16B', sel = new Set();

  const segEl = $('#moeSeg'), canvas = $('#moeCanvas'), strip = $('#strip'), bar = $('#ginibar');
  MODELS.forEach((m) => {
    const b = document.createElement('button'); b.type = 'button'; b.dataset.id = m.id; b.textContent = m.id; b.title = m.note;
    b.addEventListener('click', () => { model = m.id; oneLayer(); build(); });
    segEl.appendChild(b);
  });

  const L = () => data[model].layers;
  const oneLayer = () => { const ls = L(); let best = 0; ls.forEach((l, i) => { if (l.gini > ls[best].gini) best = i; }); sel = new Set([best]); };
  const allLayers = () => { sel = new Set(L().map((_, i) => i)); };
  oneLayer();

  // y scale: the largest relative use of any expert in any single layer of this model (fixed while pooling)
  const ymaxOf = () => {
    let mx = 1; const E = data[model].n_experts;
    L().forEach((l) => { const t = l.counts.reduce((a, b) => a + b, 0); l.counts.forEach((c) => { mx = Math.max(mx, (c * E) / t); }); });
    return Math.ceil(mx);
  };

  function pooled() {
    const E = data[model].n_experts, v = new Float64Array(E);
    sel.forEach((i) => L()[i].counts.forEach((c, e) => { v[e] += c; }));
    return v;
  }

  function build() {
    segEl.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.id === model)));
    strip.innerHTML = '';
    const ref = document.createElement('span'); ref.className = 'cortexref'; ref.style.bottom = `${cortex * 100}%`; ref.innerHTML = `<em>cortex ${cortex.toFixed(3)}</em>`; strip.appendChild(ref);
    L().forEach((l, i) => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'cell';
      b.style.setProperty('--g', l.gini.toFixed(3));
      b.setAttribute('aria-pressed', String(sel.has(i)));
      b.setAttribute('aria-label', `Layer ${i + 1} of ${L().length}, Gini ${l.gini.toFixed(2)}`);
      b.title = `Layer ${i + 1} · Gini ${l.gini.toFixed(2)}`;
      b.innerHTML = '<i></i>';
      b.addEventListener('click', () => { if (sel.has(i)) { if (sel.size > 1) sel.delete(i); } else sel.add(i); update(); });
      strip.appendChild(b);
    });
    update();
  }

  function update() {
    strip.querySelectorAll('.cell').forEach((b, i) => b.setAttribute('aria-pressed', String(sel.has(i))));
    const v = pooled(), gsel = gini(v), M = data[model], n = L().length;
    $('#gv').textContent = gsel.toFixed(3);
    $('#gk').textContent = `Gini coefficient of expert use, ${sel.size === 1 ? 'one layer' : `${sel.size} layers pooled`} of ${n} in ${model}`;
    const cmp = gsel > cortex ? 'more concentrated than' : 'less concentrated than';
    $('#gnote').innerHTML = `This pool is <b>${cmp}</b> the cortex (${cortex.toFixed(3)} over 360 parcels). Pooling all ${n} layers gives ${M.aggregate_gini.toFixed(3)}, the figure in the paper’s Table IV; the single layers range from ${Math.min(...L().map((l) => l.gini)).toFixed(2)} to ${Math.max(...L().map((l) => l.gini)).toFixed(2)}.` +
      (model === 'Switch-8' ? ' Only the six encoder layers are shown, as in the paper; the decoder sees one start token per sequence. The paper’s pooled value also counts those decoder routers, which is why six pooled encoder layers read 0.123 rather than 0.122.' : '');
    drawBars(v);
    drawGini(gsel);
  }

  function drawBars(v) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const g = canvas.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    const cs = getComputedStyle(canvas), mute = cs.getPropertyValue('--slide-mute').trim() || '#93A1BD', ink = cs.getPropertyValue('--slide-ink').trim() || '#E9EEF8', llm = cs.getPropertyValue('--h-llm').trim() || '#A184FF', line = cs.getPropertyValue('--slide-line').trim() || '#222F4B';
    const E = v.length, tot = v.reduce((a, b) => a + b, 0), ymax = ymaxOf();
    const padL = 34, padR = 8, top = 10, bot = 34, W = w - padL - padR, Hh = h - top - bot, bw = W / E;
    const y = (u) => top + Hh - (u / ymax) * Hh;
    g.font = '500 11px Bricolage, system-ui, sans-serif'; g.fillStyle = mute; g.strokeStyle = line; g.lineWidth = 1; g.textAlign = 'right';
    const ticks = ymax <= 6 ? [0, 1, 2, 3, 4, 5, 6].filter((t) => t <= ymax) : [0, 1, Math.round(ymax / 2), ymax];
    ticks.forEach((t) => { g.beginPath(); g.moveTo(padL, y(t) + 0.5); g.lineTo(w - padR, y(t) + 0.5); g.stroke(); g.fillText(`${t}×`, padL - 6, y(t) + 4); });
    for (let e = 0; e < E; e++) {
      const u = (v[e] * E) / tot, bh = Math.max(0, Hh - (y(u) - top));
      g.fillStyle = llm; g.globalAlpha = 0.9; g.fillRect(padL + e * bw + (bw > 4 ? 0.5 : 0), y(u), Math.max(1, bw - (bw > 4 ? 1 : 0.4)), bh);
    }
    g.globalAlpha = 1;
    g.setLineDash([4, 3]); g.strokeStyle = ink; g.beginPath(); g.moveTo(padL, y(1) + 0.5); g.lineTo(w - padR, y(1) + 0.5); g.stroke(); g.setLineDash([]);
    g.fillStyle = mute; g.textAlign = 'right'; g.fillText('even split', w - padR - 2, y(1) - 5);
    g.textAlign = 'center'; g.fillText('expert (arbitrary order); height = use relative to an even split', padL + W / 2, h - 10);
  }

  function drawGini(gsel) {
    bar.innerHTML = '';
    const el = (tag, attrs = {}, txt) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (txt !== undefined) e.textContent = txt; bar.appendChild(e); return e; };
    const x0 = 16, x1 = 384, X = (v) => x0 + v * (x1 - x0), ty = 62;
    el('line', { x1: x0, x2: x1, y1: ty, y2: ty, class: 'track' });
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => { el('line', { x1: X(t), x2: X(t), y1: ty - 3, y2: ty + 3, class: 'track' }); el('text', { x: X(t), y: ty + 17, 'text-anchor': 'middle' }, t === 0 ? '0' : t === 1 ? '1' : t.toFixed(2)); });
    // cortex, 360 parcels
    el('line', { x1: X(cortex), x2: X(cortex), y1: 22, y2: ty + 6, class: 'cortexline' });
    const anchorL = cortex > 0.6;
    el('text', { x: X(cortex) + (anchorL ? -6 : 6), y: 16, 'text-anchor': anchorL ? 'end' : 'start' }, `cortex, 360 parcels ${cortex.toFixed(3)}`).style.fill = 'var(--h-brain)';
    // cortex on k random parcels, k = the model's number of experts
    const m = MODELS.find((q) => q.id === model), ck = cortexK[m.k];
    el('line', { x1: X(ck.mean), x2: X(ck.mean), y1: ty + 24, y2: ty + 36, class: 'cortexk' });
    el('line', { x1: X(ck['p2.5']), x2: X(ck['p97.5']), y1: ty + 30, y2: ty + 30, class: 'cortexk' });
    el('text', { x: X(ck.mean), y: ty + 49, 'text-anchor': 'middle' }, `cortex on k = ${m.k} random parcels ${ck.mean.toFixed(3)}`).style.fill = 'var(--h-brain)';
    // all layers pooled (paper's Table IV)
    const ag = data[model].aggregate_gini;
    el('circle', { cx: X(ag), cy: ty, r: 6, class: 'pooled' });
    el('text', { x: X(ag) + (ag > 0.6 ? -10 : 10), y: ty - 11, 'text-anchor': ag > 0.6 ? 'end' : 'start' }, `all layers pooled ${ag.toFixed(3)}`);
    // current selection
    el('circle', { cx: X(gsel), cy: ty, r: 5, class: 'llm' });
    const sx = X(gsel), right = sx > 270;
    el('text', { x: sx + (right ? -10 : 10), y: ty + 4.5, 'text-anchor': right ? 'end' : 'start', class: 'ink' }, `selected ${gsel.toFixed(3)}`).style.fontWeight = '620';
  }

  $('#moeAll').addEventListener('click', () => { allLayers(); update(); });
  $('#moeOne').addEventListener('click', () => { oneLayer(); update(); });
  new ResizeObserver(() => update()).observe(canvas);

  // Mantel results (no inferential test of cortex against MoE exists in the paper; these are the category-structure tests)
  const M = N.mantel;
  const fr = (x) => (x < 0 ? MINUS : '') + Math.abs(x).toFixed(2);
  $('#mantel').innerHTML = `<b>Category structure.</b> The Mantel correlation between the 7 × 7 task-similarity matrix of cortex and each model’s 7 × 7 category-similarity matrix is ${fr(M['Switch-8'].spearman_r)} (Switch-8), ${fr(M['Qwen-MoE'].spearman_r)} (Qwen-MoE) and ${fr(M['DeepSeek-16B'].spearman_r)} (DeepSeek-16B), with exact permutation <i>p</i> = ${M['Switch-8'].p_exact_perm.toFixed(2)}, ${M['Qwen-MoE'].p_exact_perm.toFixed(2)} and ${M['DeepSeek-16B'].p_exact_perm.toFixed(2)}. Cortex and MoE routing share no detectable category structure; no expert specialised for a category.`;
  build();
}
