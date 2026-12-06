// Page controller: the stage (stack of seven task maps + leave-one-task-out gauge), then the other explorers.
// Every number comes from data/numbers.json and data/task_facts.json (see data/README.md).
import { createStack, TASKS, Tw } from './stack.js';
import { renderForest } from './findings.js';
import { initPairwise } from './pairwise.js';
import { initMoe } from './moe.js';

const $ = (s, r = document) => r.querySelector(s);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const MINUS = '−';
const sg = (x, d = 2) => (x < 0 ? MINUS : '+') + Math.abs(x).toFixed(d);
const NET = { VIS: 'visual', SMN: 'somatomotor', DAN: 'dorsal attention', VAN: 'ventral attention', LIM: 'limbic', FPN: 'frontoparietal', DMN: 'default mode' };
const netList = (a) => a.map((n) => `${n}`).join(' or ');

const [numbers, facts] = await Promise.all([
  fetch('data/numbers.json').then((r) => r.json()),
  fetch('data/task_facts.json').then((r) => r.json()),
]);
const H3 = numbers.hypotheses.H3, TD = numbers.task_dependence;

// ---------------- states ----------------
// 'all' | 'drop:<TASK>' | 'wm' (working memory alone)
const pill = (t) => (t.id === 'WM' ? 'WM' : t.short);
const STATES = [{ id: 'all', label: 'All seven' }, ...TASKS.map((t) => ({ id: 'drop:' + t.id, label: 'no ' + pill(t) })), { id: 'wm', label: 'WM only' }];
const seg = $('#seg');
STATES.forEach((s) => {
  const b = document.createElement('button');
  b.type = 'button'; b.dataset.id = s.id; b.textContent = s.label; b.setAttribute('aria-pressed', String(s.id === 'all'));
  b.addEventListener('click', () => setState(s.id));
  seg.appendChild(b);
});

function describe(id) {
  const p = (x) => (x < 0.001 ? x.toFixed(4) : x < 0.1 ? x.toFixed(3) : x.toFixed(2));
  if (id === 'all') {
    return {
      v: H3.d, vtxt: null, sig: true, ci: H3.ci, label: 'Cohen’s d, high minus low efficiency, all seven tasks',
      gauge: { p: `p = ${p(H3.p)}`, note: 'survives FDR' },
      detail: `<b>95 % CI ${sg(H3.ci[0])} to ${sg(H3.ci[1])}</b>, Welch <i>p</i> = ${p(H3.p)}, FDR-adjusted <i>p</i> = ${p(H3.p_fdr)}. Label permutation <i>p</i> = ${p(numbers.pairwise.perm_p)}. Correlation with the continuous efficiency score <i>r</i> = ${H3.r_E.toFixed(2)} (<i>p</i> = ${H3.r_E_p.toFixed(4)}).`,
    };
  }
  if (id === 'drop:WM') {
    const w = TD.without_wm;
    return {
      v: w.d, sig: false, ci: null, label: 'Cohen’s d with working memory left out',
      gauge: { p: `p = ${w.p}`, note: 'not significant' },
      detail: `The six remaining tasks give <b>d = ${sg(w.d)}, <i>p</i> = ${w.p}</b> (permutation <i>p</i> = ${w.perm_p}). The correlation with the continuous score falls to <i>r</i> = ${w.r.toFixed(2)}, 95 % CI ${sg(w.r_ci[0])} to ${sg(w.r_ci[1])}, <i>p</i> = ${w.r_p}. The confidence interval of d is not reported. The effect is carried by the task that also defines efficiency.`,
    };
  }
  if (id === 'wm') {
    const w = TD.wm_only, o = TD.without_wm;
    return {
      v: w.d, sig: true, ci: null, label: 'Cohen’s d, working-memory row alone',
      gauge: { p: `p = ${w.p}`, note: 'one task only' },
      detail: `The working-memory row alone separates the groups: <b>d = ${sg(w.d)}, <i>p</i> = ${w.p}</b>. The other six tasks together give d = ${sg(o.d)} (<i>p</i> = ${o.p}). The interval for the working-memory row is not reported.`,
    };
  }
  const t = TASKS.find((x) => 'drop:' + x.id === id), r = TD.without_other_range;
  return {
    v: null, vtxt: `${sg(r.d_min)} to ${sg(r.d_max)}`, sig: true, ci: null, band: [r.d_min, r.d_max], label: `Cohen’s d with ${t.name.toLowerCase()} left out`,
    gauge: { p: `p ≤ ${r.welch_p_max}`, note: 'range, six tasks' },
    detail: `Leaving out any one task other than working memory keeps the effect: <b>d from ${sg(r.d_min)} to ${sg(r.d_max)}</b>, every Welch <i>p</i> ≤ ${r.welch_p_max} and every permutation <i>p</i> ≤ ${r.perm_p_max}. The paper reports only this range, not the value for ${t.name.toLowerCase()} on its own.`,
  };
}

let stateId = 'all', stack = null, now0 = performance.now(), manualT = null, loopPeriod = 0;
const clock = () => (manualT !== null ? manualT : (performance.now() - now0) / 1000);

// gauge tweens
const g = { v: new Tw(H3.d), bar: new Tw(1), ciLo: new Tw(H3.ci[0]), ciHi: new Tw(H3.ci[1]), ci: new Tw(1), band: new Tw(0), bandLo: new Tw(0.44), bandHi: new Tw(0.66), sig: new Tw(1), disp: new Tw(H3.d) };
let curDesc = describe('all');
const TARGETS = {
  all: TASKS.map(() => 0),
  wm: TASKS.map((t) => (t.id === 'WM' ? 0 : 1)),
};
const targetsFor = (id) => (TARGETS[id] || TASKS.map((t) => (id === 'drop:' + t.id ? 1 : 0)));

function setState(id, at = clock(), instant = false) {
  stateId = id;
  curDesc = describe(id);
  const dur = instant || reduced ? 0.001 : 0.9;
  if (stack) stack.setDrops(targetsFor(id), at, dur);
  seg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.id === id)));
  const d = curDesc;
  if (d.v !== null) g.v.set(d.v, at, dur), g.disp.set(d.v, at, dur);
  g.bar.set(d.v !== null ? 1 : 0, at, dur);
  g.ci.set(d.ci ? 1 : 0, at, dur);
  if (d.ci) { g.ciLo.set(d.ci[0], at, dur); g.ciHi.set(d.ci[1], at, dur); }
  g.band.set(d.band ? 1 : 0, at, dur);
  g.sig.set(d.sig ? 1 : 0, at, dur);
  $('#rd-k').textContent = d.label;
  $('#rd-detail').innerHTML = d.detail;
  $('.readout').dataset.sig = d.sig ? 'yes' : 'no';
  $('#rd-v').classList.toggle('range', d.v === null);
  if (d.v === null) $('#rd-v').textContent = d.vtxt;
}

// ---------------- gauge (svg) ----------------
const gauge = $('#gauge');
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, parent = gauge) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent.appendChild(e); return e; };
const Y0 = 262, YS = 224;                      // y of d = 0 and pixels per unit of d
const yOf = (d) => Y0 - d * YS;
const hexRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const cs = getComputedStyle(document.documentElement);
const cBrain = hexRgb(cs.getPropertyValue('--h-brain').trim() || '#4C8DFF'), cMute = hexRgb(cs.getPropertyValue('--slide-mute').trim() || '#93A1BD');
const mix = (k) => `rgb(${[0, 1, 2].map((i) => Math.round(cMute[i] + (cBrain[i] - cMute[i]) * k)).join(',')})`;
const gt1 = el('text', { x: 0, y: 12, class: 'cap' }); gt1.textContent = 'Group difference in';
const gt2 = el('text', { x: 0, y: 24, class: 'cap' }); gt2.textContent = 'routing consistency, d';
el('line', { x1: 34, x2: 34, y1: yOf(1), y2: Y0, class: 'axis' });
[0, 0.25, 0.5, 0.75, 1].forEach((v) => {
  el('line', { x1: 30, x2: 34, y1: yOf(v), y2: yOf(v), class: 'tick' });
  if (v === 0 || v === 0.5 || v === 1) { const t = el('text', { x: 26, y: yOf(v) + 3.5, 'text-anchor': 'end' }); t.textContent = v === 0 ? '0' : v.toFixed(1); }
});
el('line', { x1: 34, x2: 112, y1: Y0, y2: Y0, class: 'zero' });
const gBand = el('rect', { x: 42, width: 30, rx: 3, class: 'band' });
const gBar = el('rect', { x: 46, width: 20, rx: 2, class: 'bar' });
const gCi = el('line', { x1: 56, x2: 56, class: 'ci' });
const gCiT = el('line', { x1: 51, x2: 61, class: 'ci' }), gCiB = el('line', { x1: 51, x2: 61, class: 'ci' });
const gVal = el('text', { x: 78, class: 'val' });
const gVal2 = el('text', { x: 78, class: 'val' });
const gP = el('text', { x: 0, y: Y0 + 22, class: 'cap' }), gN = el('text', { x: 0, y: Y0 + 35, class: 'cap' });
const ci95 = el('text', { x: 78, class: 'cap' });

function drawGauge(now) {
  const bar = g.bar.get(now), v = g.v.get(now), ci = g.ci.get(now), band = g.band.get(now), sig = g.sig.get(now);
  const top = yOf(Math.max(v, 0));
  gBar.setAttribute('y', top); gBar.setAttribute('height', Math.max(0, Y0 - top)); gBar.setAttribute('opacity', bar);
  gBar.style.fill = mix(sig);
  const lo = yOf(g.ciHi.get(now)), hi = yOf(g.ciLo.get(now));
  gCi.setAttribute('y1', lo); gCi.setAttribute('y2', hi); gCiT.setAttribute('y1', lo); gCiT.setAttribute('y2', lo); gCiB.setAttribute('y1', hi); gCiB.setAttribute('y2', hi);
  [gCi, gCiT, gCiB].forEach((e) => e.setAttribute('opacity', ci));
  const r = TD.without_other_range;
  gBand.setAttribute('y', yOf(r.d_max)); gBand.setAttribute('height', (r.d_max - r.d_min) * YS);
  gBand.setAttribute('fill-opacity', 0.22 * band); gBand.setAttribute('stroke-opacity', 0.9 * band);
  // value labels
  const dsp = g.disp.get(now);
  const showBand = band > 0.5;
  const ty = showBand ? yOf((r.d_min + r.d_max) / 2) : Math.min(yOf(Math.max(dsp, 0)) - 6, Y0 - 4);
  gVal.setAttribute('y', showBand ? ty - 3 : ty); gVal2.setAttribute('y', ty + 12);
  gVal.textContent = showBand ? sg(r.d_min) : sg(dsp);
  gVal2.textContent = showBand ? 'to ' + sg(r.d_max) : '';
  const hasCi = ci > 0.5;
  ci95.setAttribute('y', (showBand ? ty + 26 : ty + 13)); ci95.textContent = hasCi ? `[${sg(H3.ci[0])}, ${sg(H3.ci[1])}]` : '';
  gP.textContent = curDesc.gauge.p; gN.textContent = curDesc.gauge.note;
  $('#gchip').innerHTML = `<b>${showBand ? sg(r.d_min) + ' to ' + sg(r.d_max) : sg(dsp)}</b>Cohen’s d, ${curDesc.gauge.p}, ${curDesc.gauge.note}`;
  // big number in the panel
  if (curDesc.v !== null) $('#rd-v').textContent = sg(dsp);
}

// ---------------- task card ----------------
const card = $('#taskcard');
function showTask(i) {
  if (i < 0) {
    card.innerHTML = `<span class="t">Which network carried each task?</span>2 of 7 tasks were carried by the network expected for them, at 7 networks and at the native 12 (chance expectation 1.4). Point at a layer for its facts.`;
    return;
  }
  const t = TASKS[i], f = facts[t.id];
  const hit = f.yeo7_match;
  const comp = `${f.sparsity_composite_high.toFixed(3)} vs ${f.sparsity_composite_low.toFixed(3)}`;
  card.innerHTML = `<span class="t">${t.name} <span style="font-weight:500;color:var(--slide-mute)">· ${t.contrast}</span></span>` +
    `Most engaged network: <b>${f.yeo7_observed}</b> (${NET[f.yeo7_observed]}). Expected: ${netList(f.yeo7_expected)}. <span class="ok">${hit ? 'A match.' : 'Not a match.'}</span><br>` +
    `Sparsity, high vs low efficiency: ${comp} (d ${sg(f.sparsity_d)}, <i>p</i> = ${f.sparsity_p.toFixed(2)}).`;
}
showTask(-1);

// ---------------- stack ----------------
const viewer = $('#viewer');
const loading = $('#loading');
stack = await createStack({
  canvas: $('#gl'), viewer, rail: $('#rail'), leaders: $('#leaders'), reduced,
  onHover: (i) => showTask(i),
  onPick: (i) => setState(stateId === (i === 0 ? 'drop:WM' : 'drop:' + TASKS[i].id) ? 'all' : 'drop:' + TASKS[i].id),
}).catch(() => null);
loading.hidden = true;
if (!stack) {
  $('#fallback').hidden = false; $('#gl').hidden = true;
  $('#rail').classList.add('static');
  TASKS.forEach((t, i) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'lab'; b.textContent = t.short;
    b.addEventListener('click', () => setState(stateId === 'drop:' + t.id ? 'all' : 'drop:' + t.id));
    b.addEventListener('pointerenter', () => showTask(i)); b.addEventListener('focus', () => showTask(i));
    $('#rail').appendChild(b);
  });
}
setState('all', 0, true);
if (stack) stack.jumpDrops(targetsFor('all'));

// ---------------- demo timeline (used only for the thumbnail capture) ----------------
const DEMO = [[1.2, 'drop:WM'], [4.0, 'all'], [5.6, 'drop:MOTOR'], [7.8, 'all']];
let demoIdx = 0, lastT = -1;
function runDemo(t) {
  if (t < lastT) { demoIdx = 0; setState('all', -10, true); if (stack) stack.jumpDrops(targetsFor('all')); }
  while (demoIdx < DEMO.length && DEMO[demoIdx][0] <= t) { setState(DEMO[demoIdx][1], DEMO[demoIdx][0]); demoIdx++; }
  lastT = t;
}

// ---------------- loop ----------------
let visible = true;
new IntersectionObserver((e) => { visible = e[0].isIntersecting; }, { threshold: 0 }).observe(viewer);
function tick() {
  const now = clock();
  const yaw = loopPeriod ? 0.35 + 0.5 * Math.sin((2 * Math.PI * now) / loopPeriod) : undefined;
  if (stack) stack.frame(now, { yaw });
  drawGauge(now);
}
function loop() { if (visible && manualT === null) tick(); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
window.__setTime = (t, period = 0) => {
  manualT = t; loopPeriod = period;
  if (window.__demo) runDemo(t);
  tick();
};
if (/[?&]demo\b/.test(location.search)) window.__demo = true;

// ---------------- the rest of the page ----------------
renderForest($('#forest'), numbers);
initPairwise(numbers, reduced);
initMoe(numbers, reduced);
