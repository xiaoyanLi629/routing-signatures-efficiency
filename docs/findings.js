// Interval plot of the four hypotheses (paper Table III) plus the working-memory control (paper Sec. III-C).
const MINUS = '−';
const sg = (x, d = 2) => (x < 0 ? MINUS : '+') + Math.abs(x).toFixed(d);
const pf = (x) => (x < 0.001 ? x.toFixed(4) : x < 0.1 ? x.toFixed(3) : x.toFixed(2));

const X0 = 20, XW = 520, DMIN = -1, DMAX = 1.2;
const xd = (d) => X0 + ((d - DMIN) / (DMAX - DMIN)) * XW;

export function renderForest(root, N) {
  const H = N.hypotheses, TD = N.task_dependence;
  const rows = [
    { id: 'H1', name: 'Sparsity', gloss: 'Activation concentrated in fewer parcels. Composite of three concentration indices.', d: H.H1.d, ci: H.H1.ci, p: H.H1.p, pf: H.H1.p_fdr, bf: H.H1.bf10, yes: false, vd: 'Not supported' },
    { id: 'H2', name: 'Canonical task-network engagement', gloss: 'How selectively each task engages one network (entropy, seven networks).', d: H.H2.d, ci: H.H2.ci, p: H.H2.p, pf: H.H2.p_fdr, bf: H.H2.bf10, yes: false, vd: 'Not supported' },
    { id: 'H3', name: 'Inter-subject routing consistency', gloss: 'Each person’s profile against the mean of the others in their group.', d: H.H3.d, ci: H.H3.ci, p: H.H3.p, pf: H.H3.p_fdr, bf: H.H3.bf10, yes: true, vd: 'Survives FDR' },
    { id: 'H3b', name: 'The same, without working memory', gloss: 'Six tasks in the routing profile. From the paper’s text; no interval reported.', d: TD.without_wm.d, ci: null, p: TD.without_wm.p, pf: null, bf: null, yes: false, vd: 'Not significant', hollow: true },
    { id: 'H4', name: 'Modularity', gloss: 'Newman’s Q of each person’s task-profile network.', d: H.H4.d, ci: H.H4.ci, p: H.H4.p, pf: H.H4.p_fdr, bf: H.H4.bf10, yes: false, vd: 'Not supported' },
  ];
  const svgRow = (r) => {
    const y = 22;
    const whisk = r.ci ? `<line class="whisker ${r.yes ? 'yes' : ''}" x1="${xd(r.ci[0])}" x2="${xd(r.ci[1])}" y1="${y}" y2="${y}"/><line class="whisker ${r.yes ? 'yes' : ''}" x1="${xd(r.ci[0])}" x2="${xd(r.ci[0])}" y1="${y - 6}" y2="${y + 6}"/><line class="whisker ${r.yes ? 'yes' : ''}" x1="${xd(r.ci[1])}" x2="${xd(r.ci[1])}" y1="${y - 6}" y2="${y + 6}"/>` : '';
    return `<svg viewBox="0 0 560 44" role="img" aria-label="${r.name}: d = ${sg(r.d)}${r.ci ? `, 95 percent interval ${sg(r.ci[0])} to ${sg(r.ci[1])}` : ', interval not reported'}"><line class="zero" x1="${xd(0)}" x2="${xd(0)}" y1="2" y2="42"/>${whisk}<circle class="pt ${r.yes ? 'yes' : ''}" cx="${xd(r.d)}" cy="${y}" r="5.5" ${r.hollow ? 'stroke-dasharray="3 2"' : ''}/></svg>`;
  };
  const nums = (r) => `<span class="nums"><b>d ${sg(r.d)}</b>${r.ci ? ` [${sg(r.ci[0])}, ${sg(r.ci[1])}]` : ' (interval not reported)'}<br><i>p</i> ${pf(r.p)}${r.pf !== null ? ` · FDR-adjusted ${pf(r.pf)}` : ''}${r.bf !== null ? ` · BF<sub>10</sub> ${r.bf.toFixed(r.bf < 1 ? 2 : 1)}` : ''}</span>`;
  const axTicks = [-1, -0.5, 0, 0.5, 1].map((v) => `<line x1="${xd(v)}" x2="${xd(v)}" y1="2" y2="8"/><text x="${xd(v)}" y="21" text-anchor="middle">${v === 0 ? '0' : sg(v, 1)}</text>`).join('');
  root.innerHTML = rows.map((r) => `<div class="frow"><div class="nm">${r.name}<small>${r.gloss}</small><span class="vd ${r.yes ? 'yes' : 'no'}">${r.vd}</span></div>${svgRow(r)}${nums(r)}</div>`).join('') +
    `<div class="frow axis"><div class="nm"></div><svg viewBox="0 0 560 30" aria-hidden="true">${axTicks}</svg><span class="nums">d, high minus low efficiency</span></div>`;
}
