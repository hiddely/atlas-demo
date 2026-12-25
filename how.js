// The "How it works" tab: HNSW search on a small graph, and the fixed shape Atlas gives it so it can be proved.
// The graph is built here from a seed; the searches below are the ones scripts/proven_search.py implements.

const NS = 'http://www.w3.org/2000/svg';
// Text goes in as a text node, never as a bare string: scripts that browser extensions put around append()
// may expect every argument to be a Node, and throw.
const kid = (k) => (k instanceof Node ? k : document.createTextNode(k));
const svg = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids.map(kid));
  return e;
};
const h = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.map(kid));
  return e;
};
const html = (tag, className, markup) => { const e = h(tag, { className }); e.innerHTML = markup; return e; };

const NONE = -1; // the sentinel node ∅, at distance δ
// Greedy steps on the demo's own index (wiki3_pca128_m16: 39,289 passages, layers 0 to 4), from
// demo/greedy_budgets.py over 5,000 queries (midpoints of random passage pairs): each upper layer's worst
// case, and the worst total over all layers.
const DEMO_GREEDY = { n: 5000, perMax: { 4: 1, 3: 2, 2: 7, 1: 8 }, shared: 13 };
const SMALL = { M: 3, ef: 4, kg: 7, kb: 10, top: 2 };

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// 64 points, each with a random top layer (one in four reaches layer 1, one in sixteen layer 2), linked to
// their nearest neighbours on each layer: 2M on layer 0, M above.
function makeGraph() {
  for (let seed = 11; ; seed++) {
    const r = rng(seed), pts = [];
    for (let tries = 0; pts.length < 64 && tries < 20000; tries++) {
      const p = [0.05 + 0.9 * r(), 0.05 + 0.9 * r()];
      if (pts.every((q) => (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 > 0.074 ** 2)) pts.push(p);
    }
    const level = pts.map(() => Math.min(SMALL.top, Math.floor(-Math.log(1 - r()) / Math.log(4))));
    const on = (L) => pts.map((_, i) => i).filter((i) => level[i] >= L);
    const d2 = (i, j) => (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2;
    // A readable toy: three or four top nodes spread over the plane, a dozen or so on layer 1.
    const tops = on(2), spread = Math.min(...tops.flatMap((i) => tops.filter((j) => j !== i).map((j) => d2(i, j))));
    if (pts.length < 64 || tops.length < 3 || tops.length > 4 || spread < 0.3 ** 2 || on(1).length < 11 || on(1).length > 18) continue;
    const nb = [0, 1, 2].map((L) => {
      const nodes = on(L), cap = L ? SMALL.M : 2 * SMALL.M, out = [];
      for (const i of nodes) out[i] = nodes.filter((j) => j !== i).sort((a, b) => d2(i, a) - d2(i, b)).slice(0, cap);
      return out;
    });
    // The entry point: the top-layer node nearest the upper-left corner, so the walk crosses the plane.
    const entry = on(2).sort((a, b) => pts[a][0] + pts[a][1] - pts[b][0] - pts[b][1])[0];
    return { pts, level, nb, entry, top: SMALL.top, on };
  }
}

// Squared distance to the query, scaled to small integers for the tables; ∅ is δ, above every real one.
const DELTA = Infinity;
const dist = (G, q, i) => (i === NONE ? DELTA : Math.round(1000 * ((G.pts[i][0] - q[0]) ** 2 + (G.pts[i][1] - q[1]) ** 2)));

// Standard HNSW: greedy per layer until no neighbour is closer, then a beam with two heaps and a visited set.
function hnsw(G, q, ef) {
  const d = (i) => dist(G, q, i);
  const ev = [];
  let cur = G.entry, L = G.top;
  const path = [];
  ev.push({ kind: 'start', L, cur, path: [] });
  while (L > 0) {
    let best = cur;
    for (const j of G.nb[L][cur]) if (d(j) < d(best)) best = j;
    if (best !== cur) path.push({ L, from: cur, to: best }), (cur = best), ev.push({ kind: 'hop', L, cur, path: path.slice() });
    else path.push({ L, drop: cur }), L--, ev.push({ kind: 'drop', L, cur, path: path.slice() });
  }
  const visited = new Set([cur]), C = [cur], W = [cur];
  const worst = () => W.reduce((a, b) => (d(b) > d(a) ? b : a));
  const snap = (o) => ev.push({ L: 0, path: path.slice(), C: C.slice().sort((a, b) => d(a) - d(b)), W: W.slice().sort((a, b) => d(b) - d(a)), visited: new Set(visited), ...o });
  snap({ kind: 'beam', cur });
  let iters = 0, evals = 1;
  for (;;) {
    if (!C.length) { snap({ kind: 'stop', why: 'no candidates are left' }); break; }
    C.sort((a, b) => d(a) - d(b));
    const c = C.shift();
    if (d(c) > d(worst())) { snap({ kind: 'stop', c, why: `the closest candidate (${c}, d² ${d(c)}) is farther than the worst result (${worst()}, d² ${d(worst())})` }); break; }
    iters++;
    const added = [], rejected = [], skipped = [], evicted = [];
    for (const e of G.nb[0][c]) {
      if (visited.has(e)) { skipped.push(e); continue; }
      visited.add(e); evals++;
      if (W.length < ef || d(e) < d(worst())) {
        C.push(e); W.push(e); added.push(e);
        if (W.length > ef) { const w = worst(); W.splice(W.indexOf(w), 1); evicted.push(w); }
      } else rejected.push(e);
    }
    snap({ kind: 'expand', c, added, rejected, skipped, evicted });
  }
  return { ev, iters, evals, top: W.slice().sort((a, b) => d(a) - d(b)), end: path };
}

// Atlas greedy: one budget of kg steps over all layers; each step takes the minimum over M neighbour slots
// and a drop-down slot at the current node's own distance. Steps left once on layer 0 stall.
function atlasGreedy(G, q, kg, M) {
  const d = (i) => dist(G, q, i);
  let cur = G.entry, L = G.top;
  const steps = [], path = [];
  for (let t = 0; t < kg; t++) {
    if (L === 0) { steps.push({ kind: 'stall', cur, L, path: path.slice() }); continue; }
    const slots = G.nb[L][cur].slice(0, M);
    while (slots.length < M) slots.push(NONE);
    let best = slots[0];
    for (const j of slots) if (d(j) < d(best)) best = j;
    const hop = d(best) < d(cur);
    const at = cur, layer = L;
    if (hop) path.push({ L, from: cur, to: best }), (cur = best);
    else path.push({ L, drop: cur }), L--;
    steps.push({ kind: hop ? 'hop' : 'drop', at, L: layer, slots, best: hop ? best : 'drop', cur, path: path.slice() });
  }
  return { steps, end: cur, endLayer: L };
}

// Steps HNSW's greedy takes on each upper layer for query q: its hops there, plus the step that finds no
// closer neighbour and moves down.
function greedySteps(G, q) {
  const d = (i) => dist(G, q, i), per = [];
  let cur = G.entry;
  for (let L = G.top; L > 0; L--) {
    let n = 1;
    for (;;) {
      let best = cur;
      for (const j of G.nb[L][cur]) if (d(j) < d(best)) best = j;
      if (best === cur) break;
      cur = best; n++;
    }
    per[L] = n;
  }
  return per;
}

// Budgets a circuit needs for every query of a sample to finish: one per layer, or one shared by all.
function budgets(G, n = 2000) {
  const r = rng(2026), perMax = [], all = [];
  let shared = 0;
  for (let i = 0; i < n; i++) {
    const per = greedySteps(G, [r(), r()]);
    let t = 0;
    for (let L = 1; L <= G.top; L++) { perMax[L] = Math.max(perMax[L] || 0, per[L]); t += per[L]; }
    shared = Math.max(shared, t);
    all.push(t);
  }
  const perLayer = perMax.reduce((a, b) => a + (b || 0), 0);
  return { n, perMax, perLayer, shared, mean: all.reduce((a, b) => a + b, 0) / n };
}

// Atlas beam: one list of ef rows, sorted by distance, each flagged once expanded. A step selects the closest
// unexpanded row, reads its 2M neighbour slots, gives neighbours seen before the distance δ (the prover names
// the step t' at which each was first seen), sorts the ef + 2M rows and keeps the first ef. Exactly kb steps.
function atlasBeam(G, q, entry, ef, kb, M) {
  const d = (i) => dist(G, q, i);
  let W = [entry, ...Array(ef - 1).fill(NONE)];
  const seenAt = new Map([[entry, -1]]), selAt = new Map(), steps = [];
  for (let t = 0; t < kb; t++) {
    const rows = W.map((id) => ({ id, done: id !== NONE && selAt.has(id) }));
    let sel = NONE;
    for (const r of rows) if (!r.done && r.id !== NONE && (sel === NONE || d(r.id) < d(sel))) sel = r.id;
    const nbrs = sel === NONE ? Array(2 * M).fill(NONE) : G.nb[0][sel].slice(0, 2 * M);
    while (nbrs.length < 2 * M) nbrs.push(NONE);
    const merged = [
      ...rows.map((r) => ({ id: r.id, d: d(r.id), from: r.id === NONE ? 'none' : r.done || r.id === sel ? 'done' : 'list' })),
      ...nbrs.map((id) => id !== NONE && seenAt.has(id) ? { id, d: DELTA, from: 'seen', tp: seenAt.get(id) } : { id, d: d(id), from: id === NONE ? 'none' : 'new' }),
    ];
    const sorted = merged.slice().sort((a, b) => a.d - b.d); // stable: list rows win ties, like the circuit
    const fresh = nbrs.filter((id) => id !== NONE && !seenAt.has(id));
    for (const id of nbrs) if (id !== NONE && !seenAt.has(id)) seenAt.set(id, t);
    if (sel !== NONE) selAt.set(sel, t);
    const keep = sorted.slice(0, ef), rest = sorted.slice(ef);
    steps.push({ t, rows, sel, nbrs, sorted, keep, rest, fresh, seen: new Set(seenAt.keys()), noop: sel === NONE });
    W = keep.map((r) => r.id);
  }
  const top = W.filter((id) => id !== NONE);
  return { steps, top };
}

// ---------- drawing ----------

const fmt = (x) => (x === DELTA ? 'δ' : String(x));
const nodeLabel = (i) => (i === NONE ? '∅' : String(i));

function star(cx, cy, r, cls) {
  const p = [];
  for (let k = 0; k < 10; k++) {
    const a = -Math.PI / 2 + (k * Math.PI) / 5, rr = k % 2 ? r * 0.45 : r;
    p.push((cx + rr * Math.cos(a)).toFixed(1) + ',' + (cy + rr * Math.sin(a)).toFixed(1));
  }
  return svg('polygon', { points: p.join(' '), class: cls });
}

function arrow(defs, id) {
  defs.append(svg('marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' },
    svg('path', { d: 'M0,1 L10,5 L0,9 z', class: 'arrowhead' })));
}

// Three layers as stacked planes seen from above at an angle.
function layered(G, onClick) {
  const W = 600, H = 470;
  const base = (L) => 34 + (G.top - L) * 150;
  const P = (x, y, L) => [36 + x * 352 + y * 170, base(L) + 32 + y * 100 - x * 32];
  const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, class: 'viz layered', role: 'img' });
  const defs = svg('defs');
  arrow(defs, 'ah-l');
  root.append(defs);
  const layers = [];
  for (let L = G.top; L >= 0; L--) {
    const g = svg('g', { class: 'layer' });
    const c = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]) => P(x, y, L).join(','));
    g.append(svg('polygon', { points: c.join(' '), class: 'plane' }));
    const [lx, ly] = P(0, 0, L);
    g.append(svg('text', { x: lx - 2, y: ly - 10, class: 'plane-label' }, `layer ${L}`));
    const edges = svg('g', { class: L ? 'edges up' : 'edges' });
    const drawn = new Set();
    for (const i of G.on(L)) for (const j of G.nb[L][i]) {
      const key = Math.min(i, j) + '-' + Math.max(i, j);
      if (drawn.has(key)) continue;
      drawn.add(key);
      const [x1, y1] = P(...G.pts[i], L), [x2, y2] = P(...G.pts[j], L);
      edges.append(svg('line', { x1, y1, x2, y2 }));
    }
    g.append(edges);
    const over = svg('g');
    const nodes = {};
    const ng = svg('g');
    for (const i of G.on(L)) {
      const [x, y] = P(...G.pts[i], L);
      nodes[i] = svg('circle', { cx: x, cy: y, r: L ? 4.2 : 3.2, class: 'n' });
      ng.append(nodes[i]);
    }
    g.append(over, ng);
    const q = svg('g');
    g.append(q);
    layers[L] = { g, over, nodes, q };
    root.append(g);
  }
  const shafts = svg('g', { class: 'shafts' });
  root.insertBefore(shafts, root.children[1]);
  // The edges Atlas adds: every node to its own copy one layer down, which makes the layers one graph.
  const downs = svg('g', { class: 'downs', display: 'none' });
  for (let L = G.top; L >= 1; L--) for (const i of G.on(L)) {
    const [x0, y0] = P(...G.pts[i], L), [x1, y1] = P(...G.pts[i], L - 1);
    downs.append(svg('line', { x1: x0, y1: y0 + 4, x2: x1, y2: y1 - 4 }));
  }
  const top = svg('g');
  root.append(downs, top);
  root.addEventListener('click', (e) => {
    // Invert the projection on the layer-0 plane (or the plane clicked nearest).
    const pt = root.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const { x: X, y: Y } = pt.matrixTransform(root.getScreenCTM().inverse());
    for (let L = 0; L <= G.top; L++) {
      const a = X - 36, b = Y - base(L) - 32;
      // a = 352x + 170y, b = -32x + 100y
      const det = 352 * 100 + 170 * 32;
      const x = (a * 100 - 170 * b) / det, y = (352 * b + 32 * a) / det;
      if (x >= 0 && x <= 1 && y >= 0 && y <= 1) return onClick([x, y]);
    }
  });
  return {
    root, layers, P,
    downs(show) { downs.setAttribute('display', show ? 'inline' : 'none'); },
    query(q) {
      shafts.replaceChildren();
      const [x0, y0] = P(...q, G.top), [x1, y1] = P(...q, 0);
      shafts.append(svg('line', { x1: x0, y1: y0, x2: x1, y2: y1, class: 'qshaft' }));
      for (let L = 0; L <= G.top; L++) {
        const [x, y] = P(...q, L);
        layers[L].q.replaceChildren(star(x, y, L ? 7 : 8, 'query'));
      }
    },
    clear() {
      top.replaceChildren();
      for (const l of layers) {
        l.over.replaceChildren();
        for (const n of Object.values(l.nodes)) n.setAttribute('class', 'n');
      }
    },
    // Hops as arrows on their layer, drops as shafts to the layer below.
    path(path, cls = 'walk') {
      for (const s of path) {
        if (s.drop !== undefined) {
          const [x0, y0] = P(...G.pts[s.drop], s.L), [x1, y1] = P(...G.pts[s.drop], s.L - 1);
          top.append(svg('line', { x1: x0, y1: y0 + 5, x2: x1, y2: y1 - 6, class: cls + ' drop', 'marker-end': 'url(#ah-l)' }));
        } else {
          const [x0, y0] = P(...G.pts[s.from], s.L), [x1, y1] = P(...G.pts[s.to], s.L);
          const len = Math.hypot(x1 - x0, y1 - y0), k = (len - 6) / len;
          layers[s.L].over.append(svg('line', { x1: x0, y1: y0, x2: x0 + (x1 - x0) * k, y2: y0 + (y1 - y0) * k, class: cls, 'marker-end': 'url(#ah-l)' }));
        }
      }
    },
    mark(L, i, cls) { const n = layers[L].nodes[i]; if (n) n.setAttribute('class', n.getAttribute('class') + ' ' + cls); },
    spokes(L, from, to, cls) {
      const [x0, y0] = P(...G.pts[from], L);
      for (const j of to) {
        if (j === NONE) continue;
        const [x1, y1] = P(...G.pts[j], L);
        layers[L].over.append(svg('line', { x1: x0, y1: y0, x2: x1, y2: y1, class: cls }));
      }
    },
  };
}

// Layer 0 seen from straight above.
function flat(G, onClick) {
  const S = 470, P = (x, y) => [18 + x * (S - 36), 18 + y * (S - 36)];
  const root = svg('svg', { viewBox: `0 0 ${S} ${S}`, class: 'viz flat', role: 'img' });
  root.append(svg('rect', { x: 1, y: 1, width: S - 2, height: S - 2, class: 'plane' }));
  const edges = svg('g', { class: 'edges' });
  const drawn = new Set();
  for (const i of G.on(0)) for (const j of G.nb[0][i]) {
    const key = Math.min(i, j) + '-' + Math.max(i, j);
    if (drawn.has(key)) continue;
    drawn.add(key);
    const [x1, y1] = P(...G.pts[i]), [x2, y2] = P(...G.pts[j]);
    edges.append(svg('line', { x1, y1, x2, y2 }));
  }
  const over = svg('g'), ng = svg('g'), labels = svg('g', { class: 'labels' }), q = svg('g');
  const nodes = G.pts.map((p, i) => { const [x, y] = P(...p); const c = svg('circle', { cx: x, cy: y, r: 5, class: 'n' }); ng.append(c); return c; });
  root.append(edges, over, ng, labels, q);
  root.addEventListener('click', (e) => {
    const pt = root.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const { x, y } = pt.matrixTransform(root.getScreenCTM().inverse());
    onClick([Math.min(1, Math.max(0, (x - 18) / (S - 36))), Math.min(1, Math.max(0, (y - 18) / (S - 36)))]);
  });
  return {
    root, P,
    query(qq) { const [x, y] = P(...qq); q.replaceChildren(star(x, y, 10, 'query')); },
    clear() { over.replaceChildren(); labels.replaceChildren(); nodes.forEach((n) => n.setAttribute('class', 'n')); },
    mark(i, cls) { if (i !== NONE) nodes[i].setAttribute('class', nodes[i].getAttribute('class') + ' ' + cls); },
    spokes(from, to, cls) {
      const [x0, y0] = P(...G.pts[from]);
      for (const j of to) {
        if (j === NONE) continue;
        const [x1, y1] = P(...G.pts[j]);
        over.append(svg('line', { x1: x0, y1: y0, x2: x1, y2: y1, class: cls }));
      }
    },
    label(i, text, cls = '') {
      const [x, y] = P(...G.pts[i]);
      labels.append(svg('text', { x: x + 8, y: y - 7, class: 'tag ' + cls }, text));
    },
  };
}

// Play, step, reset and a scrubber; draw(k) shows frame k of n.
function player(draw) {
  let k = 0, n = 1, timer = 0;
  const play = h('button', { type: 'button', className: 'btn primary', innerHTML: '<i class="i-play"></i><span>Play</span>' });
  const step = h('button', { type: 'button', className: 'btn', innerHTML: '<i class="i-step"></i><span>Step</span>' });
  const reset = h('button', { type: 'button', className: 'btn icon', title: 'Reset', innerHTML: '<i class="i-reset"></i>' });
  const scrub = h('input', { type: 'range', min: 0, max: 0, value: 0, className: 'scrub' });
  scrub.setAttribute('aria-label', 'Frame');
  const count = h('span', { className: 'count' });
  const stop = () => { clearInterval(timer); timer = 0; play.querySelector('span').textContent = k >= n - 1 ? 'Replay' : 'Play'; play.querySelector('i').className = 'i-play'; };
  const go = (to) => { k = Math.max(0, Math.min(n - 1, to)); scrub.value = k; count.textContent = `${k + 1} / ${n}`; draw(k); if (k >= n - 1) stop(); };
  play.onclick = () => {
    if (timer) return stop();
    if (k >= n - 1) go(0);
    play.querySelector('span').textContent = 'Pause'; play.querySelector('i').className = 'i-pause';
    timer = setInterval(() => go(k + 1), 900);
  };
  step.onclick = () => { stop(); go(k + 1); };
  reset.onclick = () => { stop(); go(0); };
  scrub.oninput = () => { stop(); go(+scrub.value); };
  return {
    bar: h('div', { className: 'controls' }, play, step, reset),
    scrubber: h('div', { className: 'scrubline' }, scrub, count),
    set(total, keep = false) { n = Math.max(1, total); scrub.max = n - 1; stop(); go(keep ? k : 0); },
  };
}

const chip = (G, q, i, cls = '') => h('span', { className: 'chip2 ' + cls, innerHTML: `<b>${nodeLabel(i)}</b>${i === NONE ? '' : `<small>${dist(G, q, i)}</small>`}` });

// ---------- the tab ----------

export function init(root, info) {
  const G = makeGraph();
  let q = [0.64, 0.6];
  const { M, ef, kb } = SMALL;
  const B = budgets(G), kg = B.shared; // the toy's kg: enough for every sampled query
  const big = { m: 16, ef: 32, kb: 32, kg: 32, top_k: 10, ...(info && info.budget) };
  const D = (info && info.dim) || 128, N = (info && info.nodes) || 39289;
  let std, ag, ab;
  const moved = [];
  const move = (p) => { q = p; compute(); moved.forEach((f) => f()); };
  const compute = () => {
    std = hnsw(G, q, ef);
    ag = atlasGreedy(G, q, kg, M);
    ab = atlasBeam(G, q, ag.end, ef, kb, M);
  };
  compute();

  const plate = (num, title, cap, viz, side, extra = []) => h('section', { className: 'plate', id: 'plate-' + num },
    h('div', { className: 'plate-head' }, html('span', 'plate-no', { I: '01', II: '02', III: '03', IV: '04' }[num]), html('span', 'plate-cap', cap)),
    h('div', { className: 'plate-grid' },
      h('div', { className: 'plate-viz' }, ...viz),
      h('div', { className: 'plate-text' }, html('h2', '', title), ...side)),
    ...extra);

  root.replaceChildren();
  root.append(
    html('p', 'kicker', 'How it works'),
    html('h1', '', 'How Atlas proves an HNSW search'),
    h('div', { className: 'lede' },
      html('p', '', `Your browser sends a query vector to the server. The server searches a graph of Wikipedia passages using <b>HNSW</b>, an approximate nearest-neighbour algorithm. It returns the passages along with a proof that it ran the search on the index it committed to.`),
      html('p', '', `Which nodes HNSW visits and how long it runs depend on the query. The circuit that checks the search has a fixed layout. Atlas gives each phase a fixed number of steps. As long as both phases have enough steps to finish, Atlas returns the same results as HNSW.`),
      html('p', '', `The Wikipedia index has ${N.toLocaleString()} passages in ${D} dimensions. To make the search visible, we’ll use 64 points in two dimensions and smaller step budgets. Press <b>Play</b> to follow the search, or click a graph to move the query <span class="qmark">★</span>.`)),
    h('nav', { className: 'toc' }, ...[['I', '01', 'Layers'], ['II', '02', 'Greedy descent'], ['III', '03', 'Beam search'], ['IV', '04', 'The proof']].map(([n, no, t]) => h('a', { href: '#plate-' + n, innerHTML: `<span>${no}</span>${t}`, onclick: (e) => { e.preventDefault(); document.getElementById('plate-' + n).scrollIntoView({ behavior: 'smooth' }); } }))),
  );

  // ----- Plate I: HNSW as it is -----
  {
    const v = layered(G, move);
    const state = h('div', { className: 'state' });
    const p = player((k) => {
      const e = std.ev[k];
      v.clear(); v.query(q);
      v.path(e.path);
      for (let L = 0; L <= G.top; L++) v.mark(L, G.entry, 'entry');
      if (e.visited) {
        for (const i of e.visited) v.mark(0, i, 'seen');
        for (const i of e.C) v.mark(0, i, 'cand');
        for (const i of e.W) v.mark(0, i, 'kept');
        if (e.c !== undefined && e.kind === 'expand') { v.spokes(0, e.c, G.nb[0][e.c], 'spoke'); v.mark(0, e.c, 'sel'); }
      } else v.mark(e.L, e.cur, 'sel');
      const d = (i) => dist(G, q, i);
      let text;
      if (e.kind === 'start') text = `Start at the entry point, node ${G.entry}, on layer ${G.top} (d² ${d(G.entry)}).`;
      else if (e.kind === 'hop') text = `Move to node ${e.cur} on layer ${e.L}. It’s closer to ★ (d² = ${d(e.cur)}).`;
      else if (e.kind === 'drop') text = `No neighbour is closer. Stay at node ${e.cur} and drop to layer ${e.L}.`;
      else if (e.kind === 'beam') text = `Start beam search on layer 0. Keep up to ${ef} matches.`;
      else if (e.kind === 'expand') text = `Check the neighbours of node ${e.c}. ${e.added.length ? `Add ${e.added.join(', ')}.` : 'No new matches.'}${e.evicted.length ? ` Remove ${e.evicted.join(', ')}.` : ''}${e.skipped.length ? ` Skip repeats (${e.skipped.join(', ')}).` : ''}`;
      else text = `Stop: ${e.why}. The answer is ${std.top.join(', ')}.`;
      state.replaceChildren(html('p', 'say', text));
      if (e.visited) state.append(heaps(e));
    });
    const heaps = (e) => h('div', { className: 'heaps' },
      h('div', {}, html('div', 'hl', 'Candidates <span>min-heap, closest first</span>'), h('div', { className: 'chips' }, ...e.C.map((i) => chip(G, q, i, 'c')))),
      h('div', {}, html('div', 'hl', 'Results <span>max-heap, worst first</span>'), h('div', { className: 'chips' }, ...e.W.map((i) => chip(G, q, i, 'w')))),
      html('div', 'hl', `Visited set <span>${e.visited.size} nodes</span>`));
    const legend = html('div', 'legend', '<span><i class="k-walk"></i>greedy walk</span><span><i class="k-cand"></i>candidate</span><span><i class="k-kept"></i>result</span><span><i class="k-seen"></i>visited</span>');
    root.append(plate('I', 'A graph in layers', 'HNSW search on a three-layer graph', [p.bar, v.root, p.scrubber, legend], [
      html('p', '', `HNSW represents each passage by a vector and links it to nearby vectors. An HNSW index consists of multiple layers of graphs. Layer 0 contains every vector. Each higher layer contains a smaller subset, allowing the search to traverse faster in earlier steps.`),
      html('p', '', `The search starts at a fixed <b>entry point</b> on the top layer. At each step it moves to the neighbour closest to the query, provided that neighbour is strictly closer than the current node. Otherwise it drops one layer at the same node.`),
      html('p', '', `This <b>greedy descent</b> ends on layer 0. From there, a <b>beam search</b> keeps the <i>ef</i> closest nodes found so far. Here <i>ef</i> = ${ef}. In the animation, d² is the squared distance to the query.`),
      state,
    ]));
    moved.push(() => p.set(std.ev.length));
    p.set(std.ev.length);
  }

  // ----- Plate II: one graph, one budget -----
  {
    const v = layered(G, move);
    let mode = 'atlas';
    const tabs = h('div', { className: 'modes' });
    const bars = h('div', { className: 'budgets' });
    const slots = h('div', { className: 'slots' });
    const say = h('p', { className: 'say' });
    const hnswFrames = () => std.ev.slice(0, std.ev.findIndex((e) => e.kind === 'beam'));
    const frames = () => (mode === 'atlas' ? ag.steps.length : hnswFrames().length);
    // One cell per budgeted step: hop, down, stay (Atlas, on layer 0) or unused (an HNSW layer's spare budget).
    const cells = (kinds, k, fade) => h('div', { className: 'ribbon' }, ...kinds.map((kind, i) =>
      h('span', { className: `cell ${kind === 'unused' ? 'stall' : kind}${i === k ? ' now' : ''}${fade && i > k ? ' later' : ''}`,
        textContent: { hop: 'hop', drop: 'down', stall: 'stay', unused: 'unused' }[kind] })));
    const p = player((k) => {
      const d = (i) => dist(G, q, i);
      v.clear(); v.query(q); v.downs(mode === 'atlas');
      for (let L = 0; L <= G.top; L++) v.mark(L, G.entry, 'entry');
      if (mode === 'hnsw') {
        const e = hnswFrames()[k];
        v.path(e.path);
        v.mark(e.L, e.cur, 'sel');
        bars.replaceChildren(...Array.from({ length: G.top }, (_, j) => G.top - j).flatMap((L) => {
          const kinds = e.path.filter((s) => s.L === L).map((s) => (s.drop !== undefined ? 'drop' : 'hop'));
          const now = e.kind === 'start' ? -1 : (e.kind === 'drop' ? e.L + 1 : e.L) === L ? kinds.length - 1 : -1;
          while (kinds.length < B.perMax[L]) kinds.push('unused');
          return [html('div', 'blabel', `Layer ${L} loop <span>budget ${B.perMax[L]}, the worst case on this layer</span>`), cells(kinds, now, false)];
        }));
        say.textContent = e.kind === 'start' ? `Start at the entry point, node ${G.entry}, on layer ${G.top}.`
          : e.kind === 'hop' ? `Move to node ${e.cur} on layer ${e.L}. It’s closer to ★.`
          : `No neighbour is closer. Drop to layer ${e.L}${e.L === 0 ? ' for beam search' : ''}.`;
        slots.replaceChildren();
        return;
      }
      const s = ag.steps[k];
      v.path(s.path);
      if (s.kind !== 'stall') { v.spokes(s.L, s.at, s.slots, 'spoke'); v.mark(s.L, s.at, 'sel'); }
      else v.mark(0, s.cur, 'sel');
      bars.replaceChildren(
        html('div', 'blabel', `One walk <span>budget kg = ${kg}, shared by all layers</span>`),
        cells(ag.steps.map((x) => x.kind), k, true));
      if (s.kind === 'stall') {
        say.textContent = `The descent is over. This spare step leaves the search at node ${s.cur} on layer 0.`;
        slots.replaceChildren();
        return;
      }
      say.innerHTML = s.kind === 'hop'
        ? `On layer ${s.L}, <b>${s.best}</b> is the closest neighbour. Move there from node ${s.at}.`
        : `No neighbour is closer. Follow the <b>down</b> link to node ${s.at} on layer ${s.L - 1}.`;
      const rows = s.slots.map((id) => ({ id, d: d(id) }));
      slots.replaceChildren(html('div', 'srow head', '<span>edge</span><span>to</span><span>d²</span>'),
        ...rows.map((r) => html('div', `srow${r.id === s.best ? ' win' : ''}${r.id === NONE ? ' muted' : ''}`, `<span>neighbour</span><span>${nodeLabel(r.id)}</span><span>${fmt(r.d)}</span>`)),
        html('div', `srow down${s.best === 'drop' ? ' win' : ''}`, `<span>down ↓</span><span>${s.at}, layer ${s.L - 1}</span><span>${fmt(d(s.at))}</span>`));
    });
    const legend = h('div', { className: 'legend' });
    const setMode = (m) => {
      mode = m;
      tabs.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.value === m));
      legend.innerHTML = m === 'atlas' ? '<span><i class="k-walk"></i>the walk</span><span><i class="k-down"></i>down edges Atlas adds</span>' : '<span><i class="k-walk"></i>the walk</span>';
      p.set(frames());
    };
    tabs.append(...[['hnsw', 'HNSW · a loop per layer'], ['atlas', 'Atlas · one connected graph']].map(([m, t]) =>
      Object.assign(h('button', { type: 'button', textContent: t, onclick: () => setMode(m) }), { value: m })));
    const R = DEMO_GREEDY, layersR = Object.keys(R.perMax).map(Number).sort((a, b) => b - a);
    const sumR = layersR.reduce((a, L) => a + R.perMax[L], 0), w = (x) => `${(100 * x) / sumR}%`;
    const saving = h('div', { className: 'saving' },
      html('div', 'sv-head', `Greedy steps on the Wikipedia index (${layersR.length + 1} layers, ${N.toLocaleString()} passages)`),
      html('div', 'sv-row', `<span>A budget per layer</span><span class="sv-bar">${layersR.map((L) => `<i style="width:${w(R.perMax[L])}" title="layer ${L}: ${R.perMax[L]} steps">${R.perMax[L]}</i>`).join('')}</span><b>${sumR}</b>`),
      html('div', 'sv-row sv-sub', `<span></span><span>layers ${layersR.join(', ')}</span><span></span>`),
      html('div', 'sv-row', `<span>One shared budget</span><span class="sv-bar"><i class="one" style="width:${w(R.shared)}">all layers: ${R.shared}</i></span><b>${R.shared}</b>`),
      html('p', 'sv-note', `The longest walks on individual layers came from different queries. Adding those maxima gives ${sumR} steps, but the longest descent across all ${R.n.toLocaleString()} test queries took ${R.shared}. A shared budget saves ${Math.round(100 * (1 - R.shared / sumR))}% of the greedy steps, or ${(sumR - R.shared) * (big.m + 3)} circuit rows.`));
    root.append(plate('II', 'Why share steps across layers?', `kg = ${kg} steps for all layers, each reading M = ${M} neighbours and one down edge`, [tabs, p.bar, v.root, p.scrubber, legend], [
      html('p', '', `HNSW runs a separate loop on each upper layer. To put those loops directly into a circuit, we’d have to reserve enough steps for the longest walk on each layer. A query that finishes one layer early couldn’t use the spare steps on the next.`),
      html('p', 'idea', `Atlas adds a <b>down edge</b> from each upper-layer node to its copy one layer below. Both copies represent the same vector, so they’re equally far from the query. The search follows the down edge whenever no neighbour is strictly closer.`),
      html('p', '', `That gives us exactly the HNSW descent in a single loop. Each step compares <i>M</i> neighbour slots with the down edge. All layers share a budget of <i>kg</i> steps. Once the walk reaches layer 0, any remaining steps leave it there.`),
      saving, bars, say, slots,
    ]));
    moved.push(() => p.set(frames()));
    setMode('atlas');
  }

  // ----- Plate III: beam without priority queues -----
  {
    const v = flat(G, move);
    let mode = 'atlas';
    const tabs = h('div', { className: 'modes' });
    const side = h('div', { className: 'beamside' });
    const verdict = h('p', { className: 'verdict2' });
    const frames = () => (mode === 'atlas' ? ab.steps.length : std.ev.filter((e) => e.L === 0 && e.visited).length);
    const p = player((k) => {
      v.clear(); v.query(q);
      v.mark(ag.end, 'entry');
      const d = (i) => dist(G, q, i);
      if (mode === 'hnsw') {
        const e = std.ev.filter((x) => x.visited)[k];
        for (const i of e.visited) v.mark(i, 'seen');
        for (const i of e.C) v.mark(i, 'cand');
        for (const i of e.W) v.mark(i, 'kept');
        if (e.kind === 'expand') { v.spokes(e.c, G.nb[0][e.c], 'spoke'); v.mark(e.c, 'sel'); e.skipped.forEach((i) => v.label(i, 'skip', 'mut')); }
        side.replaceChildren(
          html('p', 'say', e.kind === 'beam' ? `Start from node ${e.cur}, where the greedy walk ended.` : e.kind === 'expand'
            ? `Check the neighbours of node ${e.c}, the closest candidate.${e.skipped.length ? ` Skip repeats (${e.skipped.join(', ')}).` : ''}`
            : `Stop: ${e.why}.`),
          h('div', { className: 'heaps' },
            h('div', {}, html('div', 'hl', 'Candidates <span>min-heap</span>'), h('div', { className: 'chips' }, ...e.C.map((i) => chip(G, q, i, 'c')))),
            h('div', {}, html('div', 'hl', 'Results <span>max-heap</span>'), h('div', { className: 'chips' }, ...e.W.map((i) => chip(G, q, i, 'w')))),
            html('div', 'hl', `Visited set <span>${e.visited.size} nodes</span>`)),
          html('p', 'note2', `For this query, HNSW expands ${std.iters} nodes before it stops.`));
        return;
      }
      const s = ab.steps[k];
      for (const i of s.seen) v.mark(i, 'seen');
      for (const r of s.keep) if (r.id !== NONE) v.mark(r.id, 'kept');
      for (const r of s.rows) if (r.done) v.mark(r.id, 'done');
      for (const r of s.rest) if (r.from === 'new') { v.mark(r.id, 'cut'); v.label(r.id, 'cut', 'mut'); }
      if (!s.noop) {
        v.spokes(s.sel, s.nbrs, 'spoke');
        v.mark(s.sel, 'sel');
        s.nbrs.forEach((i) => { const r = s.sorted.find((x) => x.id === i && x.from === 'seen'); if (r) v.label(i, `δ · t′=${r.tp + 1}`, 'mut'); });
      }
      const tag = { list: 'in list', done: 'expanded', new: 'new', seen: 'seen → δ', none: '∅' };
      side.replaceChildren(
        h('div', { className: 'ribbon' }, ...ab.steps.map((x, i) => h('span', { className: `cell ${x.noop ? 'stall' : 'hop'}${i === k ? ' now' : ''}${i > k ? ' later' : ''}`, textContent: x.noop ? 'idle' : String(x.sel) }))),
        html('p', 'say', s.noop
          ? `Step ${k + 1} of ${kb}. All nodes in the list have been expanded. The list stays the same.`
          : `Step ${k + 1} of ${kb}. Expand node ${s.sel} and add its neighbours to the list. Keep the closest ${ef}.`),
        h('div', { className: 'merge' },
          html('div', 'mrow head', '<span>#</span><span>node</span><span>d²</span><span></span>'),
          ...s.sorted.flatMap((r, i) => {
            const row = html('div', `mrow ${r.from}${i >= ef ? ' gone' : ''}`, `<span>${i + 1}</span><span>${nodeLabel(r.id)}</span><span>${fmt(r.d)}</span><span>${tag[r.from]}</span>`);
            return i === ef - 1 ? [row, html('div', 'cut', `<span>keep ${ef} ↑</span><span>discard ↓</span>`)] : [row];
          })));
    });
    const setMode = (m) => {
      mode = m;
      tabs.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.value === m));
      legend.innerHTML = m === 'atlas'
        ? '<span><i class="k-sel"></i>expanded now</span><span><i class="k-kept"></i>in the list</span><span><i class="k-done"></i>expanded</span><span><i class="k-seen"></i>seen</span><span><i class="k-cut"></i>cut</span>'
        : '<span><i class="k-sel"></i>popped</span><span><i class="k-cand"></i>candidate</span><span><i class="k-kept"></i>result</span><span><i class="k-seen"></i>visited</span>';
      p.set(frames());
    };
    tabs.append(...[['hnsw', 'HNSW · two heaps'], ['atlas', 'Atlas · one sorted list']].map(([m, t]) => Object.assign(h('button', { type: 'button', textContent: t, onclick: () => setMode(m) }), { value: m })));
    const legend = h('div', { className: 'legend' });
    const summary = () => {
      const same = ab.top.length === std.top.length && ab.top.every((x, i) => x === std.top[i]);
      const idle = ab.steps.filter((s) => s.noop).length;
      verdict.innerHTML = `HNSW expanded ${std.iters} nodes. Atlas used ${kb - idle} of its ${kb} steps. ` +
        (same ? `Both return <b>${ab.top.join(', ')}</b> <span class="ok">✓ same answer</span>.`
          : `HNSW returns <b>${std.top.join(', ')}</b>, Atlas <b>${ab.top.join(', ')}</b> <span class="no">✗ the budget of ${kb} steps is too small for this query</span>.`);
    };
    root.append(plate('III', 'Beam search without priority queues', `ef = ${ef} rows, 2M = ${2 * M} neighbour slots, kb = ${kb} steps`, [tabs, p.bar, v.root, p.scrubber, legend], [
      html('p', '', `HNSW uses two priority queues on layer 0. A min-heap gives it the closest <b>candidate</b> to expand next. A max-heap holds the <i>ef</i> best <b>results</b>, with the farthest at the top so it’s easy to replace.`),
      html('p', '', 'A <b>visited set</b> lets HNSW skip neighbours it’s seen before. The search stops when the closest candidate is farther away than the worst result, or when the candidate heap is empty.'),
      html('p', '', `Maintaining both heaps and the visited set is expensive in a circuit. Atlas keeps <b>one sorted list</b> of ${ef} rows. A flag on each row records whether the search has expanded that node. Here’s what the circuit checks at each step.`),
      html('ol', 'steps2', [
        `<b>Select the closest unexpanded node.</b> The circuit compares its distance with every other unexpanded node’s distance.`,
        `<b>Read its neighbours.</b> Atlas looks up the 2<i>M</i> neighbour slots in the committed graph, fetches the corresponding vectors from the embedding table and computes their squared distances to the query.`,
        `<b>Skip repeats.</b> For each repeat, the prover points to an earlier step <i>t′</i> where the node appeared (0 for the starting node). The circuit checks that reference and assigns the duplicate a distance of δ, larger than any real distance.`,
        `<b>Keep the closest ${ef}.</b> Atlas sorts the old list and the new neighbours together. The circuit checks that the sorted rows are a permutation of the input and that no discarded row is closer than a retained one.`,
      ].map((x) => `<li>${x}</li>`).join('')),
      html('p', '', `Atlas runs exactly <i>kb</i> steps (${kb} here). Once every node in the list has been expanded, the circuit selects ∅ and leaves the list unchanged. Those steps appear as <b>idle</b> in the animation.`),
      verdict, side,
    ]));
    moved.push(() => { summary(); p.set(frames()); });
    summary();
    setMode('atlas');
  }

  // ----- Plate IV: the shape of the proof -----
  {
    const gRows = big.kg * (big.m + 3) + 1, bRows = big.kb * (Math.max(big.ef, 2 * big.m) + 2) + big.ef;
    const total = gRows + bRows, k = Math.ceil(Math.log2(total + 1));
    const W = 600, x0 = 10, w = W - 20, sc = w / 2 ** k;
    const fig = svg('svg', { viewBox: `0 0 ${W} 210`, class: 'viz shape', role: 'img' });
    let x = x0;
    for (let i = 0; i < big.kg; i++) { fig.append(svg('rect', { x, y: 40, width: Math.max(0.6, (big.m + 3) * sc - 0.6), height: 54, class: 'blk g' })); x += (big.m + 3) * sc; }
    x += sc;
    const bx = x;
    for (let i = 0; i < big.kb; i++) { fig.append(svg('rect', { x, y: 40, width: Math.max(0.6, (Math.max(big.ef, 2 * big.m) + 2) * sc - 0.6), height: 54, class: 'blk b' })); x += (Math.max(big.ef, 2 * big.m) + 2) * sc; }
    fig.append(svg('rect', { x, y: 40, width: big.ef * sc, height: 54, class: 'blk f' }));
    x += big.ef * sc;
    fig.append(svg('rect', { x, y: 40, width: x0 + w - x, height: 54, class: 'blk pad' }));
    const lab = (x, y, t, cls = 'flab') => fig.append(svg('text', { x, y, class: cls }, t));
    lab(x0, 30, `${big.kg} greedy × ${big.m + 3} rows`);
    lab(bx, 30, `${big.kb} beam steps × ${Math.max(big.ef, 2 * big.m) + 2} rows`);
    lab(x0 + w, 30, `${(2 ** k).toLocaleString()} rows`, 'flab end');
    const looks = [
      ['Embedding table', `${N.toLocaleString()} × ${D} bytes`, 'vectors read'],
      ['Layer-0 links', `${N.toLocaleString()} × ${2 * big.m}`, 'beam steps'],
      ['Upper-layer links', `per layer × ${big.m}`, 'greedy steps'],
      ['Range table', '0 … 2²⁴', 'every ≤ check'],
    ];
    looks.forEach(([a, b, c], i) => {
      const cx = x0 + (i + 0.5) * (w / 4);
      fig.append(svg('line', { x1: cx, y1: 98, x2: cx, y2: 124, class: 'lk' }));
      fig.append(svg('rect', { x: cx - w / 8 + 6, y: 124, width: w / 4 - 12, height: 70, class: 'tbl' }));
      lab(cx, 144, a, 'tname');
      lab(cx, 162, b, 'tsize');
      lab(cx, 180, c, 'tuse');
    });
    root.append(plate('IV', 'What the proof covers', `the live demo: M = ${big.m}, ef = ${big.ef}, kg = kb = ${big.kg}, D = ${D}`, [fig], [
      html('p', '', `A valid proof tells you that the server returned the top <i>k</i> passage IDs from this bounded search. HNSW is approximate, so the graph may still contain a closer passage that the search never visited.`),
      html('p', '', `The diagram shows the circuit for the Wikipedia index. Each of the ${big.kg} greedy steps takes <i>M</i> + 3 rows. Each of the ${big.kb} beam steps takes max(<i>ef</i>, 2<i>M</i>) + 2. Including the final results, every query uses ${total.toLocaleString()} of the circuit’s 2<sup>${k}</sup> rows.`),
      html('p', '', `When the server builds the index, it commits to the tables of node IDs, links and vectors. The circuit checks each read against those commitments using <b>cq lookups</b>. After a one-time preprocessing pass, the cost of proving a lookup is independent of the table size. For a fixed graph degree and beam width, the work per query depends on the step budgets and vector dimension.`),
      html('p', '', `The verification key contains the table commitments. Its SHA-256 hash is the <b>index commitment</b>, shown under “What was proved?” on the search page. The public inputs are the query vector, the entry point and the top <i>k</i> IDs. The proof reveals neither the search path nor the distances along it.`),
    ]));
  }
}
