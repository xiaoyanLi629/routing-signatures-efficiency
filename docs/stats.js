// Statistics for the "why a pairwise p-value lies" explorer. Pure functions, no DOM, so they can be tested in Node.
//
// Toy cohort (an illustration, not HCP data): every participant is a routing profile of D = 25 independent features.
// (The real profiles have 49 numbers, 7 tasks x 7 networks, but they are strongly structured. 25 independent features
// reproduce the paper's permutation-null SD of 0.029 and its 4.9-fold width ratio between permutation and naive null.)
// profile = sqrt(rho) * shared template + sqrt(1 - rho) * personal noise, so two people in a group correlate at about rho.
// The high-efficiency group has rho_high = rho_low + gap. Both groups share one template.

export const D = 25;

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---- Student t tail probabilities (two-sided), in log10 so that 1e-300 and below still resolve ----
function lgamma(x) {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x, tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) ser += c[j] / ++y;
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}
function betacf(x, a, b) {
  const FPMIN = 1e-300, qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1, d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 2000; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d; h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-15) break;
  }
  return h;
}
// log10 of the two-sided p-value of a Student t statistic
export function tLog10P(t, df) {
  t = Math.abs(t);
  if (!isFinite(t) || t === 0) return t === 0 ? 0 : -Infinity;
  const x = df / (df + t * t), a = df / 2, b = 0.5;
  const lbt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log1p(-x);
  let lnp;
  if (x < (a + 1) / (a + b + 2)) lnp = lbt + Math.log(betacf(x, a, b) / a);
  else lnp = Math.log1p(-Math.exp(lbt + Math.log(betacf(1 - x, b, a) / b)));
  return Math.min(0, lnp / Math.LN10);
}
export const tP = (t, df) => Math.pow(10, tLog10P(t, df));

// ---- cohort ----
export function makeCohort(n1, n2, rhoHigh, rhoLow, seed) {
  // one random stream per group, so that changing a group's size keeps the participants already drawn
  const rngT = mulberry32(seed), rngH = mulberry32(seed * 3 + 1), rngL = mulberry32(seed * 5 + 2);
  const N = n1 + n2;
  const t = new Float64Array(D);
  for (let k = 0; k < D; k++) t[k] = gaussian(rngT);
  const Z = new Float64Array(N * D);
  for (let i = 0; i < N; i++) {
    const high = i < n1, rho = high ? rhoHigh : rhoLow, rng = high ? rngH : rngL;
    const a = Math.sqrt(Math.max(rho, 0)), b = Math.sqrt(Math.max(1 - rho, 0));
    let mean = 0;
    for (let k = 0; k < D; k++) { const v = a * t[k] + b * gaussian(rng); Z[i * D + k] = v; mean += v; }
    mean /= D;
    let ss = 0;
    for (let k = 0; k < D; k++) { const v = Z[i * D + k] - mean; Z[i * D + k] = v; ss += v * v; }
    ss = Math.sqrt(ss);
    for (let k = 0; k < D; k++) Z[i * D + k] /= ss;
  }
  return { n1, n2, N, Z };
}

export function corrMatrix(c) {
  const { N, Z } = c;
  const C = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      let s = 0;
      for (let k = 0; k < D; k++) s += Z[i * D + k] * Z[j * D + k];
      C[i * N + j] = s; C[j * N + i] = s;
    }
  }
  return C;
}

const welchP = (m1, v1, n1, m2, v2, n2) => {
  const se2 = v1 / n1 + v2 / n2, t = (m1 - m2) / Math.sqrt(se2);
  const df = (se2 * se2) / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1));
  return { t, df, log10p: tLog10P(t, df), se: Math.sqrt(se2) };
};

// Observed statistics of one cohort: naive pairwise t, subject-level leave-one-out Welch t.
export function observed(c, C) {
  const { n1, n2, N, Z } = c;
  // within-group pair correlations
  const pairStats = (lo, hi) => {
    let s = 0, s2 = 0, m = 0;
    for (let i = lo; i < hi; i++) for (let j = i + 1; j < hi; j++) { const r = C[i * N + j]; s += r; s2 += r * r; m++; }
    return { m, mean: s / m, v: (s2 - (s * s) / m) / (m - 1) };
  };
  const ph = pairStats(0, n1), pl = pairStats(n1, N);
  const dfN = ph.m + pl.m - 2;
  const sp2 = ((ph.m - 1) * ph.v + (pl.m - 1) * pl.v) / dfN;
  const seNaive = Math.sqrt(sp2 * (1 / ph.m + 1 / pl.m));
  const delta = ph.mean - pl.mean;
  const naive = { delta, se: seNaive, t: delta / seNaive, df: dfN, log10p: tLog10P(delta / seNaive, dfN), pairsHigh: ph.m, pairsLow: pl.m, meanHigh: ph.mean, meanLow: pl.mean };

  // leave-one-out: corr(profile_i, mean of the others in the same group)
  const loo = (lo, hi) => {
    const S = new Float64Array(D);
    for (let i = lo; i < hi; i++) for (let k = 0; k < D; k++) S[k] += Z[i * D + k];
    const out = new Float64Array(hi - lo);
    const m = new Float64Array(D);
    for (let i = lo; i < hi; i++) {
      let nn = 0, dot = 0;
      for (let k = 0; k < D; k++) { m[k] = S[k] - Z[i * D + k]; nn += m[k] * m[k]; dot += m[k] * Z[i * D + k]; }
      out[i - lo] = dot / Math.sqrt(nn);
    }
    return out;
  };
  const rh = loo(0, n1), rl = loo(n1, N);
  const mv = (a) => { let s = 0; for (const x of a) s += x; const m = s / a.length; let v = 0; for (const x of a) v += (x - m) ** 2; return { m, v: v / (a.length - 1) }; };
  const a = mv(rh), b = mv(rl);
  const w = welchP(a.m, a.v, n1, b.m, b.v, n2);
  const sd = Math.sqrt(((n1 - 1) * a.v + (n2 - 1) * b.v) / (N - 2));
  const looRes = { diff: a.m - b.m, se: w.se, t: w.t, df: w.df, log10p: w.log10p, meanHigh: a.m, meanLow: b.m, d: (a.m - b.m) / sd };
  return { naive, loo: looRes };
}

// Label-permutation null of the difference in mean within-group pairwise r (B shuffles of the efficiency labels).
export function permutationNull(c, C, B, seed = 12345) {
  const { n1, n2, N } = c;
  const rng = mulberry32(seed);
  const R = new Float64Array(N);
  let T = 0;
  for (let i = 0; i < N; i++) { let s = 0; for (let j = 0; j < N; j++) s += C[i * N + j]; R[i] = s; T += s; }
  T /= 2;
  const m1 = (n1 * (n1 - 1)) / 2, m2 = (n2 * (n2 - 1)) / 2;
  const idx = new Int32Array(N);
  for (let i = 0; i < N; i++) idx[i] = i;
  const out = new Float64Array(B);
  for (let b = 0; b < B; b++) {
    for (let i = N - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); const tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp; }
    let within = 0, rs = 0;
    for (let a = 0; a < n1; a++) {
      const ia = idx[a] * N; rs += R[idx[a]];
      for (let bb = a + 1; bb < n1; bb++) within += C[ia + idx[bb]];
    }
    out[b] = within / m1 - (T + within - rs) / m2;
  }
  return out;
}

// two-sided permutation p for an observed statistic (add-one rule); `sortedAbs` is the sorted |null|
export function permP(sortedAbs, x) {
  const B = sortedAbs.length, ax = Math.abs(x);
  let lo = 0, hi = B;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (sortedAbs[mid] >= ax) hi = mid; else lo = mid + 1; }
  return { p: (B - lo + 1) / (B + 1), atFloor: B - lo === 0 };
}
export function nullSummary(nullArr) {
  const B = nullArr.length;
  let s = 0; for (const x of nullArr) s += x;
  const mean = s / B; let v = 0; for (const x of nullArr) v += (x - mean) ** 2;
  const sortedAbs = Float64Array.from(nullArr, Math.abs).sort();
  return { sd: Math.sqrt(v / (B - 1)), mean, sortedAbs };
}

// Fresh cohorts at fixed settings: how often does each test call the group difference significant (p < alpha)?
export function* repeatedCohorts(n1, n2, rhoHigh, rhoLow, K, seedBase, B = 300, alpha = 0.05) {
  let naive = 0, loo = 0, perm = 0;
  for (let k = 0; k < K; k++) {
    const c = makeCohort(n1, n2, rhoHigh, rhoLow, seedBase + k * 7919);
    const C = corrMatrix(c);
    const o = observed(c, C);
    const ns = nullSummary(permutationNull(c, C, B, seedBase + k));
    if (o.naive.log10p < Math.log10(alpha)) naive++;
    if (o.loo.log10p < Math.log10(alpha)) loo++;
    if (permP(ns.sortedAbs, o.naive.delta).p < alpha) perm++;
    yield { done: k + 1, K, naive, loo, perm };
  }
}

// Gini coefficient of a non-negative vector (as in the paper)
export function gini(u) {
  const n = u.length;
  let s = 0, tot = 0;
  for (let i = 0; i < n; i++) { tot += u[i]; for (let j = 0; j < n; j++) s += Math.abs(u[i] - u[j]); }
  return tot > 0 ? s / (2 * n * tot) : 0;
}
