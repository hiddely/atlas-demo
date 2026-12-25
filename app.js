// The search widget: the question box, the results and the proof panel. index.html mounts it as the standalone
// page; embed.js mounts it inside other pages. Everything it fetches besides the service's API (the verifier, its
// key, the embedding parameters, config.json) is resolved against this module's own address, so a page on another
// origin gets them from where the demo is hosted.
import { parseAnswer, findQuote } from './quotes.js?v=6';

const TICK = '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7"/><path class="yes" d="M4.9 8.2l2.1 2.1 4.1-4.4" pathLength="1"/><path class="no" d="M5.7 5.7l4.6 4.6M10.3 5.7l-4.6 4.6"/></svg>';
const TEMPLATE = `
<div class="ex">
  <button id="ex-toggle" class="ex-toggle" type="button" aria-expanded="true" aria-controls="ex-body">Example questions</button>
  <div class="ex-wrap" id="ex-body"><div><div class="examples" id="examples"></div></div></div>
</div>
<form id="form">
  <input id="q" type="search" placeholder="Ask something…" autocomplete="off">
  <button id="go" disabled>Search</button>
</form>
<div class="ask" id="ask" hidden>
  <p><strong id="ask-lead">On a phone or mobile data?</strong> Searching runs a <span id="ask-mb">small</span> embedding model in your browser. It downloads once, and your browser keeps it.</p>
  <button id="ask-go" type="button">Download the model</button>
</div>
<div class="under"><div id="status"></div></div>
<div class="bar" id="bar" hidden><i></i></div>

<section id="answer" hidden>
  <div class="named-label" id="answer-label">Written answer</div>
  <p id="answer-text"></p>
  <p id="answer-note"></p>
</section>

<section id="proof" hidden>
  <div class="verdict">
    <div class="working" id="working">
      <svg class="spark" id="spark" viewBox="-13 -13 26 26" aria-hidden="true"></svg>
      <span class="phase" id="phase">Proving</span><span class="elapsed" id="elapsed"></span>
    </div>
    <span class="hint" id="hint"></span>
    <span class="badge" id="badge" hidden></span>
    <span class="facts" id="facts"></span>
    <button id="toggle" type="button" aria-expanded="false" aria-controls="details" hidden>What was proved?</button>
  </div>
  <div class="named" id="named" hidden>
    <div class="named-label">The proof names these passages, in this order</div>
    <ol class="slots" id="slots"></ol>
    <p class="named-hint" id="named-hint"></p>
  </div>
  <div id="details" hidden></div>
</section>

<section id="results" hidden></section>
<p id="answer-by" hidden></p>

<div class="clip" id="clip" hidden></div>
<footer id="footer"></footer>
`;

// Text goes in as a text node, never as a bare string: append() takes strings, but scripts that browser
// extensions put around it may expect every argument to be a Node, and throw.
const kid = (k) => (k instanceof Node ? k : document.createTextNode(k));
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids) e.append(kid(k));
  return e;
};
const EXAMPLES = [
  'How do plants turn sunlight into chemical energy?',
  'What caused the fall of the Western Roman Empire?',
  'How do vaccines protect against disease?',
  'What happens inside a black hole?',
  'Who invented the printing press with movable type?',
  'Why did the dinosaurs go extinct?',
  'What is natural selection?',
];
// The embedding model's weights per dtype (Xenova/bge-small-en-v1.5): download size in MB and file name.
const MODEL_MB = { fp16: 67, q8: 34, fp32: 133 };
const MODEL_FILE = { fp16: 'model_fp16.onnx', q8: 'model_quantized.onnx', fp32: 'model.onnx' };

// A phone or tablet, or a connection that says it is cellular, slow or saving data: worth asking before 67 MB.
async function metered() {
  const c = navigator.connection;
  if (c && (c.saveData || c.type === 'cellular' || /(^|-)[23]g$/.test(c.effectiveType || ''))) return true;
  if (navigator.userAgentData) return navigator.userAgentData.mobile;
  return /Android|iPhone|iPad|iPod|Mobi/i.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
}

// Has the browser kept the model from an earlier visit? transformers.js stores it in this Cache Storage bucket.
async function cached(dtype) {
  try {
    const keys = await (await caches.open('transformers-cache')).keys();
    return keys.some((r) => r.url.endsWith('/' + (MODEL_FILE[dtype] || '')));
  } catch { return false; }
}

const ms = (x) => x >= 1000 ? (x / 1000).toFixed(2) + ' s' : x >= 10 ? Math.round(x) + ' ms' : x.toFixed(1) + ' ms';
const kb = (b) => (b / 1000).toFixed(1) + ' kB';
const hex = (bytes) => Array.from(bytes, (x) => x.toString(16).padStart(2, '0')).join('');

const wikiUrl = (c) => {
  const title = encodeURIComponent(c.title.replace(/ /g, '_'));
  const anchor = c.section ? encodeURIComponent(c.section.replace(/ /g, '_')) : '';
  // Up to three runs of six words, each from inside one sentence. Footnote markers on the rendered page mostly
  // sit after punctuation; where one falls inside a run, that run does not match and another one does.
  const quotes = [];
  for (const line of c.text.split('\n')) {
    if (/^==.*==\s*$/.test(line.trim())) continue;
    for (const sentence of line.split(/[.!?;:,()"]/)) {
      const words = sentence.trim().split(/\s+/).slice(1, 7);
      if (words.length === 6 && quotes.length < 3) quotes.push(words.join(' '));
    }
  }
  const text = quotes.map((q) => 'text=' + encodeURIComponent(q).replace(/-/g, '%2D')).join('&');
  return `https://en.wikipedia.org/w/index.php?title=${title}&oldid=${c.revid}#${anchor}` + (text ? `:~:${text}` : '');
};

// The sentences of a passage that can stand on their own, as [start, end) offsets into its text. Passages are cut
// at token boundaries: a sentence cut off there is left out, as are headings and scraps, unless nothing else is left.
const ABBREVIATED = /(?:^|[\s(["“])(?:\p{Lu}|\p{L}(?:\.\p{L})+|Dr|Mrs?|Ms|St|Prof|Gen|Col|Lt|Capt|Rev|Jr|Sr|vs|cf|ca|c|r|b|d|fl|No|vol|pp?|al)\.$/u;
export function sentences(c) {
  const whole = [], rest = [];
  let at = 0;
  for (const line of c.text.split('\n')) {
    const from = at; at += line.length + 1;
    if (!line.trim() || /^==.*==\s*$/.test(line.trim())) continue;
    const cuts = [0];
    for (const m of line.matchAll(/[.!?]["'”’)\]]*\s+(?=["'“‘(\[]?[\p{Lu}\p{N}])/gu)) {
      if (!ABBREVIATED.test(line.slice(Math.max(0, m.index - 12), m.index + 1))) cuts.push(m.index + m[0].length);
    }
    cuts.push(line.length);
    for (let i = 0; i + 1 < cuts.length; i++) {
      const raw = line.slice(cuts[i], cuts[i + 1]), text = raw.trim();
      if (!text) continue;
      const start = from + cuts[i] + raw.indexOf(text), end = start + text.length;
      const cutOff = (from === 0 && i === 0 && c.index > 0 && !/^["'“‘(\[]?\p{Lu}/u.test(text)) || !/[.!?:]["'”’)\]]*$/.test(text);
      (cutOff || text.split(/\s+/).length < 5 ? rest : whole).push([start, end]);
    }
  }
  return whole.length ? whole : rest;
}

// Consecutive passages of one article as paragraphs and headings. Passages are cut at token boundaries, so
// they are joined before splitting into lines; text outside the retrieved passage is marked as context.
// `hit`, offsets into the retrieved passage, marks its best sentence [start, end) and the point `view` where the
// folded card starts: what comes before that is in .before, which only an open card shows. `hit.quote`: it is a quote
// of the written answer instead.
function render(parts, main, hit = null) {
  const frag = document.createDocumentFragment();
  const full = parts.map((c) => c.text).join('');
  const from = parts.slice(0, parts.indexOf(main)).reduce((n, c) => n + c.text.length, 0), to = from + main.text.length;
  const [s, e, view] = hit ? [from + hit.start, from + hit.end, hit.view ? from + hit.view : 0] : [-1, -1, 0];
  const last = parts[parts.length - 1];
  let at = 0, first = true;
  for (const line of full.split('\n')) {
    const start = at; at += line.length + 1;
    if (!line.trim()) continue;
    const h = line.trim().match(/^==+\s*(.*?)\s*==+$/);
    const node = el(h ? 'h4' : 'p');
    if (start + line.length <= view) node.className = 'before';
    if (h) node.textContent = h[1];
    else {
      if (first && parts[0].index > 0) node.append(el('span', { className: view ? 'before' : '', textContent: '… ' }));
      const cuts = [0, ...[from, to, s, e, view].map((x) => x - start).filter((x) => x > 0 && x < line.length), line.length].sort((a, b) => a - b);
      for (let i = 0; i + 1 < cuts.length; i++) {
        const a = start + cuts[i];
        if (cuts[i + 1] === cuts[i]) continue;
        if (view && a === view) node.append(el('span', { className: 'cut', textContent: '… ' }));
        const marked = a >= s && a < e;
        const cls = [a < from || a >= to ? 'ctx' : '', a < view ? 'before' : '', marked && hit.quote ? 'quoted' : ''].filter(Boolean).join(' ');
        node.append(el(marked ? 'mark' : 'span', { className: cls, textContent: line.slice(cuts[i], cuts[i + 1]) }));
      }
    }
    first = false;
    frag.append(node, kid(' '));
  }
  if (last.index + 1 < last.of && frag.lastElementChild) frag.lastElementChild.append(kid(' …'));
  return frag;
}

// What a clipping shows of a passage: [start, end) marked, with the text around it, on whole words.
function excerpt(c, [start, end]) {
  const t = c.text, word = (i, step) => { while (i > 0 && i < t.length && !/\s/.test(t[i])) i += step; return i; };
  const before = sentences(c).map(([s]) => s).filter((s) => s < start && start - s <= 260);
  const from = start <= 260 ? 0 : before.length ? before[Math.max(0, before.length - 2)] : word(start - 160, 1);
  const to = t.length - end <= 260 ? t.length : word(end + 220, -1);
  const flat = (a, b) => t.slice(a, b).replace(/^==.*==\s*$/gm, '').replace(/\s+/g, ' ');
  const kids = [(from || c.index ? '… ' : '') + flat(from, start).trimStart()];
  if (end > start) kids.push(el('mark', { textContent: flat(start, end) }));
  kids.push(flat(end, to).trimEnd() + (to < t.length || c.index + 1 < c.of ? ' …' : ''));
  return el('p', { className: 'clip-text' }, ...kids);
}

// Fills `host` with the widget and starts it. `lazy` waits for the reader's first move before downloading the
// verifier and the embedding model, for pages where the widget is not the main thing; `home` adds a link to the
// standalone page; `dtype` picks the embedding model's weights (q8, fp16 or fp32).
export function mount(host, { base = new URL('.', import.meta.url), lazy = false, home = '', dtype = 'fp16' } = {}) {
  host.innerHTML = TEMPLATE;
  host.classList.add('atlas');
  const $ = (id) => host.querySelector('#' + id);
  const at = (path) => new URL(path, base).href;
  const status = (s, bad = false) => { $('status').textContent = s; $('status').className = bad ? 'bad' : ''; };

  let encode = null, embed = null, info = null, busy = false, verifier = null, manifest = null, API = '';
  let started = false, queued = false;
  // On a phone or a metered connection the model waits for the reader's go-ahead (`ask`), not just a first move.
  let ask = false, modelStarted = false;

  for (const q of EXAMPLES) {
    $('examples').append(el('button', { className: 'chip', type: 'button', textContent: q, onclick: () => { $('q').value = q; run(); } }));
  }
  const main = host;
  // The examples fold away once a search starts, so the box moves up and leaves room for the answer; the toggle opens them again.
  const examples = (open) => {
    main.classList.toggle('collapsed', !open);
    $('ex-toggle').setAttribute('aria-expanded', String(open));
    $('ex-body').inert = !open;
  };
  $('ex-toggle').addEventListener('click', () => examples(main.classList.contains('collapsed')));

  // While the server proves: a small grid, like the rows and columns of the circuit, lit by a passing wave; a verb
  // that changes; and a clock.
  const proving = (() => {
    const NS = 'http://www.w3.org/2000/svg', N = 4, S = 4.6, G = 1.8, cells = [];
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const x = document.createElementNS(NS, 'rect');
      const o = -(N * S + (N - 1) * G) / 2;
      Object.entries({ x: o + c * (S + G), y: o + r * (S + G), width: S, height: S, rx: 1.2 }).forEach(([k, v]) => x.setAttribute(k, v.toFixed(2)));
      $('spark').append(x); cells.push([r, c, x]);
    }
    const VERBS = ['Proving', 'Committing', 'Interpolating', 'Looking up', 'Permuting', 'Constraining', 'Folding', 'Opening'];
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let raf = 0, t0 = 0, cycle = 0, v = 0;
    const draw = (t) => {
      for (const [r, c, x] of cells) {
        const w = Math.sin(t / 240 - (r + c) * 0.75);
        x.setAttribute('opacity', still ? 0.6 : (0.16 + 0.84 * Math.max(0, w) ** 2).toFixed(2));
      }
      $('elapsed').textContent = ((t - t0) / 1000).toFixed(1) + 's';
      if (!still) raf = requestAnimationFrame(draw);
    };
    const phase = (text) => {
      $('phase').classList.add('swap');
      setTimeout(() => { $('phase').textContent = text; $('phase').classList.remove('swap'); }, 180);
    };
    return {
      start() {
        this.stop();
        t0 = performance.now(); v = 0;
        $('phase').textContent = VERBS[0] + '…';
        $('working').hidden = false;
        cycle = setInterval(() => { v = (v + 1 + Math.floor(Math.random() * 2)) % VERBS.length; phase(VERBS[v] + '…'); }, 1300);
        raf = requestAnimationFrame(draw);
      },
      finish(text) { clearInterval(cycle); phase(text); },
      stop() { cancelAnimationFrame(raf); clearInterval(cycle); $('working').hidden = true; },
    };
  })();
  $('form').addEventListener('submit', (e) => { e.preventDefault(); run(); });
  $('toggle').addEventListener('click', () => {
    $('details').hidden = !$('details').hidden;
    $('toggle').setAttribute('aria-expanded', String(!$('details').hidden));
  });

  // The heavy downloads: the verifier with its key, and the embedding model.
  function start() {
    if (!started) {
      started = true;
      loadVerifier().catch((e) => status('Could not load the verifier: ' + e.message, true));
    }
    if (!ask && !modelStarted) {
      modelStarted = true;
      loadModel().catch((e) => status('Could not load the embedding model: ' + e.message, true));
    }
    ready();
  }

  // Asking first: a search before the go-ahead points at the question instead.
  const nudge = () => {
    $('ask-lead').textContent = 'Download the model first to search.';
    $('ask').classList.remove('nudge'); void $('ask').offsetWidth; $('ask').classList.add('nudge');
    $('ask-go').focus({ preventScroll: true });
    $('form').scrollIntoView({ block: 'nearest', behavior: 'smooth' }); // the box and the question under it
  };
  $('ask-go').addEventListener('click', () => {
    ask = false; $('ask').hidden = true;
    if ($('q').value.trim()) queued = true; // the question they tried, once the model is in
    start();
  });

  function ready() {
    const ok = embed && verifier && info && info.ready && !busy;
    $('go').disabled = started && !ok && !ask;
    if (embed && info && !info.ready) status('The prover is loading its setup…');
    else if (ok && $('status').dataset.idle !== '0') status('');
    if (ok && queued) { queued = false; run(); } // a question asked while things were still loading
    return ok;
  }

  async function loadInfo() {
    for (;;) {
      try {
        info = await (await fetch(API + '/api/info')).json();
        footer();
        ready();
        if (info.ready) return;
      } catch { status('Cannot reach the server.', true); }
      await new Promise((r) => setTimeout(r, 1000));
    }
  }

  async function loadModel() {
    const params = await (await fetch(at('params.json'))).json();
    const buf = new Float32Array(await (await fetch(at(params.pca.file))).arrayBuffer());
    const { in_dim: D, out_dim: d } = params.pca, { lo, hi } = params.quant;
    const mean = buf.subarray(0, D), W = buf.subarray(D);
    status(`Loading the embedding model (${params.model.browser_id}, ${dtype})…`);
    $('bar').hidden = false;
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3');
    const extractor = await pipeline('feature-extraction', params.model.browser_id, {
      dtype,
      progress_callback: (p) => {
        if (p.status === 'progress' && p.file && p.file.endsWith('.onnx') && p.total) {
          $('bar').firstElementChild.style.width = (100 * p.loaded / p.total).toFixed(1) + '%';
          status(`Downloading the embedding model: ${(p.loaded / 1e6).toFixed(0)} of ${(p.total / 1e6).toFixed(0)} MB (kept by your browser afterwards)`);
        }
      },
    });
    $('bar').hidden = true;
    // One text at a time: the model's session cannot be entered twice, and sentences may still be in line when the
    // next question comes.
    let line = Promise.resolve();
    encode = (text) => {
      const out = line.then(() => extractor(text, { pooling: params.model.pooling, normalize: params.model.normalize })).then((o) => Float32Array.from(o.data));
      line = out.catch(() => {});
      return out;
    };
    // The question's vector as the model gives it (`e`), to compare sentences with, and as the index holds it (`q`).
    // Centre, project, normalise, then the corpus's affine map onto bytes: the pipeline's quantisation.
    embed = async (text) => {
      const e = await encode(params.model.query_prefix + text), p = new Float64Array(d);
      for (let i = 0; i < D; i++) { const x = e[i] - mean[i]; if (x !== 0) for (let j = 0; j < d; j++) p[j] += x * W[i * d + j]; }
      let s = 0; for (const x of p) s += x * x; s = Math.sqrt(s) || 1;
      return { e, q: Array.from(p, (x) => Math.min(255, Math.max(0, Math.round((x / s - lo) * 255 / (hi - lo))))) };
    };
    ready();
  }

  // The verifier (verifier.wasm) and the key it checks proofs against (vk.bin) ship with the demo's page, not with the answer.
  async function loadVerifier() {
    let ex;
    const env = {
      atlas_random: (p, n) => { for (let o = 0; o < n; o += 65536) crypto.getRandomValues(new Uint8Array(ex.memory.buffer, p + o, Math.min(65536, n - o))); },
      atlas_log: (p, n) => console.warn('[verifier]', new TextDecoder().decode(new Uint8Array(ex.memory.buffer, p, n))),
    };
    const [wasm, vk] = await Promise.all([
      fetch(at('verifier.wasm')).then((r) => r.arrayBuffer()).then((b) => WebAssembly.instantiate(b, { env })),
      fetch(at('vk.bin')).then((r) => { if (!r.ok) throw new Error('no verifier key'); return r.arrayBuffer(); }).then((b) => new Uint8Array(b)),
    ]);
    ex = wasm.instance.exports;
    const put = (bytes) => { const p = ex.atlas_alloc(bytes.length); new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes); return [p, bytes.length]; };
    const [kp, kn] = put(vk);
    if (ex.atlas_load_key(kp, kn) !== 1) throw new Error('the verifier key does not decode');
    ex.atlas_free(kp, kn);
    const commitment = hex(new Uint8Array(await crypto.subtle.digest('SHA-256', vk)));
    verifier = {
      commitment, keyBytes: vk.length,
      entry: [Number(ex.atlas_key_field(0)), Number(ex.atlas_key_field(1))],
      // Does `proof` show that searching for `query` returns exactly `topK`, from the key's entry point?
      verify(query, topK, proof) {
        const bufs = [put(Uint8Array.from(query)), put(new Uint8Array(Uint32Array.from(topK).buffer)), put(proof)];
        let ok = false;
        try { ok = ex.atlas_verify(bufs[0][0], query.length, bufs[1][0], topK.length, bufs[2][0], proof.length) === 1; }
        catch (e) { console.warn('[verifier]', e); }
        bufs.forEach(([p, n]) => ex.atlas_free(p, n));
        return ok;
      },
    };
    ready();
  }

  function resultCard(c, rank) {
    const parts = [c]; // the passages shown, in article order
    let hit = null; // the sentence to point at, once found
    const text = el('div', { className: 'text' }, render(parts, c));
    const card = el('article', { className: 'result' });
    // With a written answer above, the results are a list of one-line rows that open in place.
    const compact = !!info.answers;
    const title = compact ? el('button', { type: 'button', className: 'title', textContent: c.title })
      : el('a', { className: 'title', href: wikiUrl(c), target: '_blank', rel: 'noopener', textContent: c.title });
    const where = el('span', { className: 'where' });
    const more = el('button', { type: 'button', textContent: 'Show full passage' });
    const earlier = el('button', { type: 'button', className: 'more-ctx', textContent: '↑ Earlier text' });
    const later = el('button', { type: 'button', className: 'more-ctx', textContent: '↓ Later text' });
    const refresh = () => {
      const lo = parts[0], hi = parts[parts.length - 1];
      earlier.disabled = lo.index === 0; later.disabled = hi.index + 1 === hi.of;
      where.textContent = parts.length === 1 ? `passage ${c.index + 1} of ${c.of}` : `passages ${lo.index + 1}–${hi.index + 1} of ${c.of}`;
    };
    card.open = (on) => {
      card.classList.toggle('open', on);
      more.textContent = on ? 'Collapse' : 'Show full passage';
      if (compact) title.setAttribute('aria-expanded', String(on));
    };
    more.onclick = () => card.open(!card.classList.contains('open'));
    if (compact) {
      card.open(false);
      clip.attach(title, () => [c, rank, card.marked()], more.onclick, { tap: false });
      text.addEventListener('click', () => { if (!card.classList.contains('open')) card.open(true); });
    }
    card.passage = c;
    card.marked = () => (hit ? [hit.start, hit.end] : [0, 0]);
    const extend = async (dir) => {
      const edge = dir < 0 ? parts[0] : parts[parts.length - 1];
      const ctx = await (await fetch(API + '/api/context/' + edge.chunk_id)).json();
      const add = dir < 0 ? ctx.prev : ctx.next;
      if (!add) return;
      if (dir < 0) parts.unshift(add); else parts.push(add);
      text.replaceChildren(render(parts, c, hit));
      refresh();
    };
    earlier.onclick = () => extend(-1);
    later.onclick = () => extend(1);
    refresh();
    // Marks the best of the passage's sentences, `all[best]`, or `quote`, [start, end) in that sentence, which then
    // stays. The folded card starts at the passage's start, at the sentence before, at the sentence itself or at the
    // quote: the first of these that leaves what is marked in full view.
    card.mark = (all, best, quote = null) => {
      if (hit && hit.quote && !quote) return;
      const open = card.classList.contains('open'), [start, end] = quote || all[best];
      card.classList.remove('open'); // measured folded, before the next paint
      const height = text.offsetHeight;
      const show = (view) => {
        hit = { start, end, view, quote: !!quote };
        text.replaceChildren(render(parts, c, hit));
        const m = [...text.querySelectorAll('mark')].pop().getBoundingClientRect();
        return m.height > 0 && m.bottom <= text.getBoundingClientRect().bottom + 1;
      };
      let view = [0, best ? all[best - 1][0] : all[best][0], all[best][0]].find(show);
      if (view === undefined) show(view = start);
      // Near the passage's end too little text may follow to fill the card: start further back.
      for (let i = best - 1; i >= 0 && text.offsetHeight < height; i--) {
        if (!show(all[i][0])) { show(view); break; }
        view = all[i][0];
      }
      card.classList.toggle('open', open);
    };
    // Shows a quote of the written answer, [start, end) in the passage, and brings it into view.
    card.quote = (start, end) => {
      let all = sentences(c), best = all.findLastIndex(([s]) => s <= start);
      if (best < 0) [all, best] = [[[start, end]], 0];
      card.mark(all, best, [start, end]);
      if (compact) card.open(true);
      text.querySelector('mark').scrollIntoView({ block: 'center', behavior: calm ? 'auto' : 'smooth' });
    };
    card.style.setProperty('--i', rank - 1);
    card.classList.add('in');
    card.style.animationDelay = (rank - 1) * 35 + 'ms';
    card.dataset.id = c.chunk_id;
    const grip = el('button', { className: 'grip', type: 'button' }, Object.assign(el('span', { className: 'tick' }), { innerHTML: TICK }),
      el('span', { className: 'tip', textContent: 'Drag to another rank, and your browser checks the proof again.' }));
    grip.addEventListener('pointerdown', (e) => drag(e, card));
    grip.addEventListener('keydown', (e) => shiftKey(e, card));
    card.addEventListener('pointerenter', () => point(c.chunk_id, true));
    card.addEventListener('pointerleave', () => point(c.chunk_id, false));
    card.append(
      el('div', { className: 'rank' }, grip),
      el('div', { className: 'body' },
        el('div', { className: 'head' },
          el('span', { className: 'num', textContent: rank }),
          title,
          el('span', { className: 'section', textContent: c.section }),
          el('span', { className: 'cited', textContent: 'Quoted' }),
          el('span', { className: 'dist' },
            el('span', { className: 'pid', title: 'The passage\'s id in the index', textContent: '#' + c.chunk_id }), ' · ',
            el('span', { title: 'Squared distance between the 8-bit query and passage vectors', textContent: 'd² = ' + c.dist.toLocaleString() }))),
        text,
        el('div', { className: 'actions' }, more, earlier, later,
          el('a', { href: wikiUrl(c), target: '_blank', rel: 'noopener', textContent: 'Open in Wikipedia ↗' }), where)));
    return card;
  }

  // Points each result at its best sentence for the question: the one whose vector is closest to the question's, by
  // the model the page already has. One sentence at a time, best result first, letting the page draw in between.
  async function highlight(e, results, stale) {
    const cards = new Map(cardsNow().map((card) => [+card.dataset.id, card]));
    for (const c of results) {
      const all = sentences(c);
      let best = -1, top = -Infinity;
      for (let i = 0; i < all.length; i++) {
        await new Promise((r) => setTimeout(r));
        if (stale()) return;
        const v = await encode(c.text.slice(...all[i]));
        const score = v.reduce((sum, x, j) => sum + x * e[j], 0);
        if (score > top) { top = score; best = i; }
      }
      while (main.classList.contains('dragging-any')) await new Promise((r) => setTimeout(r, 200)); // a card keeps its height while one is held
      if (stale()) return;
      if (best >= 0) cards.get(c.chunk_id).mark(all, best);
    }
  }

  // The clipping: a passage as a scrap of its article, shown beside whatever names it (a quote of the written answer, a
  // slot of the proof) while the pointer or the focus is on either. On a touch screen a tap shows it.
  const clip = (() => {
    const box = $('clip'), NARROW = 8;
    let anchor = null, timer = 0, touch = false;
    // What is proven about it: that the search returned it, at this rank. Not its text.
    const status = () => {
      const foot = box.querySelector('.clip-status');
      if (!foot || !anchor) return;
      const state = ['verified', 'forged', 'rejected'].find((x) => $('results').classList.contains(x)) || 'pending';
      const n = foot.dataset.rank;
      foot.className = 'clip-status ' + state;
      foot.lastElementChild.replaceChildren(...{
        verified: [el('b', { textContent: 'Proof verified.' }), ` This is result ${n} of the search`],
        forged: [el('b', { textContent: 'List reordered.' }), ` The proof names this as result ${n}`],
        rejected: [el('b', { textContent: 'Not vouched for.' }), ' No valid proof for these results'],
        pending: [el('b', { textContent: 'Proof on its way.' }), ` Shown as result ${n} of the search`],
      }[state].map(kid));
    };
    const hide = () => {
      clearTimeout(timer);
      anchor?.removeAttribute('aria-describedby');
      anchor = null; box.hidden = true;
    };
    const place = () => {
      const host = main.getBoundingClientRect(), lines = anchor.getClientRects(), first = lines[0], last = lines[lines.length - 1];
      const h = box.offsetHeight, w = box.offsetWidth;
      const above = last.bottom + NARROW + h > innerHeight && first.top - NARROW - h > 0;
      box.style.left = Math.max(0, Math.min(host.width - w, last.left - host.left - 24)) + 'px';
      box.style.top = (above ? first.top - NARROW - h : last.bottom + NARROW) - host.top + 'px';
    };
    // `range` of the passage is marked; `go` shows the passage in the list.
    const show = (at, c, rank, range, go) => {
      clearTimeout(timer);
      if (anchor === at) return;
      hide(); anchor = at;
      const where = `Passage ${c.index + 1} of ${c.of}`;
      // The passage may run past headings before what is marked: the last of them names the section.
      const section = [...c.text.slice(0, range[0]).matchAll(/^==+\s*(.*?)\s*==+\s*$/gm)].pop()?.[1] || c.section;
      const strip = el('div', { className: 'clip-strip' }, el('div', { className: 'clip-pages' }, el('i')), el('span', { textContent: where }));
      strip.querySelector('i').style.top = (c.of > 1 ? 100 * c.index / (c.of - 1) : 0) + '%';
      const foot = el('div', { className: 'clip-status' }, Object.assign(el('span', { className: 'tick' }), { innerHTML: TICK }), el('span'));
      foot.dataset.rank = rank;
      box.replaceChildren(el('div', { className: 'clip-paper' },
        el('div', { className: 'clip-main' },
          el('div', {}, el('div', { className: 'clip-title', textContent: c.title }),
            el('div', { className: 'clip-from' }, section ? `From Wikipedia, section “${section}”` : 'From Wikipedia, introduction', el('span', { className: 'clip-where', textContent: ' · ' + where })),
            excerpt(c, range)),
          strip),
        el('div', { className: 'clip-foot' }, foot,
          el('button', { type: 'button', className: 'linkish', textContent: 'Show in list', onclick: () => { hide(); go(); } }),
          el('a', { href: wikiUrl(c), target: '_blank', rel: 'noopener', textContent: 'See original' }))));
      status();
      box.hidden = false; at.setAttribute('aria-describedby', 'clip');
      place();
    };
    const later = () => { clearTimeout(timer); timer = setTimeout(hide, 220); }; // time to move into the clipping
    box.addEventListener('pointerenter', () => clearTimeout(timer));
    box.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') later(); });
    box.addEventListener('focusin', () => clearTimeout(timer));
    box.addEventListener('focusout', (e) => { if (!box.contains(e.relatedTarget)) later(); });
    addEventListener('keydown', (e) => { if (e.key === 'Escape' && anchor) hide(); });
    addEventListener('pointerdown', (e) => {
      touch = e.pointerType === 'touch';
      if (anchor && !e.composedPath().some((x) => x === box || x === anchor)) hide();
    });
    return {
      hide, status,
      check() { if (anchor && !anchor.isConnected) hide(); },
      // Gives `at` the clipping `what()` returns: [passage, rank, range]. A click goes to the passage in the list; so
      // does a tap, if not `tap`, and otherwise it shows the clipping.
      attach(at, what, go, { tap = true } = {}) {
        const open = () => show(at, ...what(), go);
        at.addEventListener('pointerenter', (e) => {
          if (e.pointerType === 'touch' || main.classList.contains('dragging-any')) return;
          clearTimeout(timer); timer = setTimeout(open, anchor ? 60 : 120);
        });
        at.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') later(); });
        at.addEventListener('focus', () => { if (at.matches(':focus-visible')) open(); });
        at.addEventListener('blur', later);
        at.addEventListener('click', () => { if (touch && tap) open(); else { hide(); go(); } });
        at.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); hide(); go(); } });
      },
    };
  })();

  // The written answer: a language model's, from the first results, streamed while the server proves. Its quotes are
  // looked up in the passages shown here: those found word for word are linked to them, anything else is plain text.
  let writing = null; // aborts the answer being written
  const modelName = (id) => id.replace(/^.*\./, '').split('-').map((w) => (/^\d+b$/.test(w) ? w.toUpperCase() : w[0].toUpperCase() + w.slice(1))).join(' ');
  function quoteLink(p, results, next) {
    const f = findQuote(p.text, p.n, results.map((c) => c.text));
    if (!f) return el('span', { textContent: p.text });
    const c = results[f.i];
    // The passage's own words, but for a capital that the sentence around the quote sets.
    let words = c.text.slice(f.start, f.end).replace(/\s+/g, ' ');
    if (words[0] !== p.text[0] && words[0].toLowerCase() === p.text[0].toLowerCase()) words = p.text[0] + words.slice(1);
    const q = el('span', { className: 'quote', role: 'button', tabIndex: 0, textContent: words });
    q.dataset.id = c.chunk_id;
    q.append(el('sup', { textContent: cardsNow().indexOf(cardOf(c.chunk_id)) + 1 }));
    clip.attach(q, () => [c, f.i + 1, [f.start, f.end]], () => cardOf(c.chunk_id)?.quote(f.start, f.end));
    q.addEventListener('pointerenter', () => point(c.chunk_id, true));
    q.addEventListener('pointerleave', () => point(c.chunk_id, false));
    const stop = /[.,;:]+$/.exec(p.text); // punctuation the model took into the quote
    return el('span', {}, q, stop && !/[.,;:]$/.test(words) && !(next && /^\s*[.,;:]/.test(next.text)) ? stop[0] : '');
  }
  async function writeAnswer(question, r) {
    const { model, passages } = info.answers, results = r.results.slice(0, passages), ours = writing = new AbortController();
    const box = $('answer'), out = $('answer-text'), note = $('answer-note');
    box.className = 'writing'; box.hidden = false; out.hidden = false; out.replaceChildren(); note.textContent = '';
    $('answer-label').textContent = `Answer by ${modelName(model)}`;
    let raw = '', shown = [];
    // Only what changed is drawn anew, so a quote can be used while the rest is still being written.
    const draw = (done) => {
      const parts = parseAnswer(raw, done);
      const keys = parts.map((p, i) => JSON.stringify([p, p.open === false && parts[i + 1] ? /^\s*[.,;:]/.test(parts[i + 1].text) : 0]));
      parts.forEach((p, i) => {
        if (keys[i] === shown[i]) return;
        const node = p.open === false ? quoteLink(p, results, parts[i + 1]) : el('span', { textContent: p.text });
        if (out.children[i]) out.children[i].replaceWith(node); else out.append(node);
      });
      while (out.children.length > parts.length) out.lastElementChild.remove();
      shown = keys;
      clip.check();
      for (const card of cardsNow()) card.classList.toggle('is-cited', !!out.querySelector(`.quote[data-id="${card.dataset.id}"]`));
    };
    const failed = (why) => { if (!raw.trim()) out.hidden = true; note.textContent = why; };
    try {
      const res = await fetch(API + '/api/answer', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: r.proof_id, question }), signal: ours.signal });
      if (!res.ok) return failed((await res.json()).error);
      const reader = res.body.getReader(), text = new TextDecoder();
      let rest = '', end = null;
      while (!end) {
        const { value, done } = await reader.read();
        if (done) break;
        const lines = (rest + text.decode(value, { stream: true })).split('\n');
        rest = lines.pop();
        for (const v of lines.filter(Boolean).map((l) => JSON.parse(l))) if (v.text) raw += v.text; else end = v;
        draw(!!end);
      }
      if (!end || end.error) { draw(true); return failed(end ? end.error : 'The answer broke off.'); }
      $('answer-by').hidden = false;
      $('answer-by').textContent = `Written by ${modelName(model)} from the ${results.length < r.results.length ? `first ${results.length} results` : `${results.length} results above`}. `
        + (out.querySelector('.quote') ? 'Each marked quote was found word for word in its result; hover over one, or tap it, to see it there. ' : '')
        + 'The proof covers the search, not this answer.';
    } catch (e) {
      if (ours.signal.aborted) return;
      console.warn('[answer]', e);
      failed('No written answer this time.');
    } finally {
      if (writing === ours) { writing = null; box.classList.remove('writing'); }
    }
  }

  function showProof(r, pr, embedMs, check) {
    const p = pr.proof, t = pr.timing;
    proving.stop();
    $('hint').hidden = true;
    $('badge').hidden = false; $('toggle').hidden = false;
    $('badge').className = (check.ok ? 'badge' : 'badge bad') + ' pop';
    $('badge').textContent = check.ok ? '✓ Proof verified' : '✗ Proof rejected by your browser';
    $('facts').textContent = check.ok ? `${kb(p.bytes)} proof, checked in ${ms(check.ms)}` : check.why;
    if (check.ok) sealResults(check, pr.public.top_k);
    const steps = el('div', { className: 'steps' }, ...[
      ['Embed', embedMs, 'in your browser'], ['Search', t.search_ms, 'server'],
      ['Prove', p.prove_ms, t.wait_ms > 50 ? `server, after ${ms(t.wait_ms)} in line` : 'server'], ['Verify', check.ms, 'in your browser'],
    ].map(([name, v, where]) => el('div', {}, el('small', { textContent: name }), el('b', { textContent: ms(v) }), el('small', { textContent: where }))));

    const b = info.budget, m = manifest;
    const linkish = (text, onclick) => el('button', { type: 'button', className: 'linkish', textContent: text, onclick });
    const download = linkish(`Download the proof (${kb(p.bytes)})`, () => {
      const a = el('a', { href: URL.createObjectURL(new Blob([check.proof])), download: 'atlas-proof.bin' });
      a.click(); URL.revokeObjectURL(a.href);
    });
    $('details').replaceChildren(
      el('h3', { textContent: 'Timing' }), steps,
      el('h3', { textContent: 'Statement' }),
      el('p', { textContent: `Running the fixed-budget HNSW search (greedy descent of ${b.kg} steps, then ${b.kb} beam steps of width ${b.ef}) for the query vector below, from the index's entry point, on the committed graph of ${info.nodes.toLocaleString()} passages, yields exactly these ${b.top_k} passage ids in this order.` }),
      el('h3', { textContent: 'Public inputs' }),
      el('p', { textContent: `Query vector (128 bytes, computed in your browser with ${m.model.id}, reduced to ${m.pca.out_dim} dimensions and 8 bits per coordinate):` }),
      el('p', { className: 'mono', textContent: check.query.map((x) => x.toString(16).padStart(2, '0')).join(' ') }),
      el('p', { textContent: `Entry point: passage ${verifier.entry[0] - 1} on layer ${verifier.entry[1]} (fixed by the verifier key). Results: passages ${pr.public.top_k.map((x) => x ? x - 1 : '∅').join(', ')}.` }),
      el('h3', { textContent: 'Commitments' }),
      el('p', { textContent: `Index commitment (SHA-256 of the ${kb(verifier.keyBytes)} verifier key your browser checks proofs against, which holds the commitments to the embedding and graph tables):` }),
      el('p', { className: 'mono hash', textContent: verifier.commitment }),
      el('p', { textContent: `Corpus: ${m.corpus.articles.toLocaleString()} articles (${m.corpus.source}), revisions up to ${m.corpus.latest_revision.slice(0, 10)}. Merkle root over the passage texts:` }),
      el('p', { className: 'mono hash', textContent: m.chunk_tree.root }),
      el('p', {}, download),
      el('div', { className: 'note', textContent: 'Development build. Your browser verified which passage ids the search returns. The text shown for each id comes from the server and is not yet checked against the Merkle root. The highlighted sentences are your browser\'s pick, not part of the proof.' + (info.answers ? ' The written answer is a language model\'s and not part of it either.' : '') + (info.srs === 'toy' ? ' The setup uses a development SRS with a known trapdoor, under which proofs can be forged.' : '') }),
    );
  }

  // The seal. The proof names ten passages in order: they are listed in the proof panel, and a rail runs from the
  // panel past each result. Moving a result to another rank makes a list the proof does not name; the verifier,
  // run again on what is shown, says so.
  let seal = null; // { query, proof, bytes, topK: as proved, ids: the proved passage ids }
  // Under the slots: nothing while the order is the proved one. (How to drag shows on hovering over a tick.) In the
  // compact list the slots are hidden, and with them the whole strip until there is something to say.
  function orderNote(ok) {
    const brief = !!info.answers;
    $('named-hint').replaceChildren(...(ok ? [] : [kid('The same proof does not cover this order. '), el('button', { type: 'button', className: 'linkish', textContent: 'Put the results back', onclick: restore })]));
    $('named').classList.toggle('brief', brief);
    $('named').hidden = ok && brief;
  }
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const cardsNow = () => [...$('results').querySelectorAll('.result')];
  const cardOf = (id) => $('results').querySelector(`.result[data-id="${id}"]`);
  const slotOf = (id) => $('slots').querySelector(`[data-id="${id}"]`);
  // A result and its slot in the proof light up together.
  function point(id, on) {
    if (!seal) return;
    slotOf(id)?.classList.toggle('hi', on);
    cardOf(id)?.classList.toggle('hi', on);
  }
  function sealResults(check, topK) {
    seal = { query: check.query, proof: check.proof, bytes: check.proof.length, topK, ids: topK.filter((x) => x).map((x) => x - 1) };
    $('slots').replaceChildren(...seal.ids.map((id, i) => {
      const li = el('li', {}, el('small', { textContent: i + 1 }), '#' + id);
      li.dataset.id = id;
      li.addEventListener('pointerenter', () => point(id, true));
      li.addEventListener('pointerleave', () => point(id, false));
      li.tabIndex = 0;
      clip.attach(li, () => { const card = cardOf(id); return [card.passage, i + 1, card.marked()]; }, () => cardOf(id)?.scrollIntoView({ block: 'center', behavior: calm ? 'auto' : 'smooth' }));
      return li;
    }));
    orderNote(true);
    renumber();
  }
  // Ranks follow the order on screen; a result that is not where the proof puts it is marked, with its slot.
  function renumber() {
    cardsNow().forEach((card, i) => {
      const off = !!seal && seal.ids[i] !== +card.dataset.id;
      card.style.setProperty('--i', i);
      card.querySelector('.num').textContent = i + 1;
      card.classList.toggle('moved', off);
      card.querySelector('.grip').setAttribute('aria-label', seal ? `Result ${i + 1}. Drag, or press the up and down arrow keys, to move it to another rank.` : `Result ${i + 1}`);
      if (seal) $('slots').children[i]?.classList.toggle('off', off);
      for (const q of $('answer').querySelectorAll(`.quote[data-id="${card.dataset.id}"] sup`)) q.textContent = i + 1;
    });
  }
  // Moves `card` before `ref` (to the end without one); the cards that change place slide there, except `held`.
  function place(card, ref, held) {
    const cards = cardsNow(), tops = new Map(cards.map((c) => [c, c.offsetTop]));
    $('results').insertBefore(card, ref);
    if (!calm) for (const c of cards) {
      const d = tops.get(c) - c.offsetTop;
      if (d && c !== held) c.animate([{ transform: `translateY(${d}px)` }, { transform: 'none' }], { duration: 200, easing: 'cubic-bezier(.2,.7,.2,1)' });
    }
    renumber();
  }
  // The verifier again, on the passages in the order now shown.
  async function recheck() {
    const s = seal;
    const claimed = s.topK.slice();
    cardsNow().forEach((c, i) => { claimed[i] = +c.dataset.id + 1; });
    $('badge').className = 'badge busy'; $('badge').textContent = 'Checking the proof again…'; $('facts').textContent = '';
    await paint();
    if (seal !== s) return;
    const t0 = performance.now(), ok = verifier.verify(s.query, claimed, s.proof), took = ms(performance.now() - t0);
    setResults(ok ? 'verified' : 'forged');
    $('badge').className = (ok ? 'badge' : 'badge bad') + ' pop';
    $('badge').textContent = ok ? '✓ Proof verified' : '✗ Proof rejected by your browser';
    $('facts').textContent = ok ? `${kb(s.bytes)} proof, checked in ${took}` : `not the proved order, checked in ${took}`;
    orderNote(ok);
  }
  function restore() {
    if (!seal) return;
    const cards = cardsNow(), tops = new Map(cards.map((c) => [c, c.offsetTop]));
    $('results').append(...seal.ids.map(cardOf));
    if (!calm) for (const c of cards) {
      const d = tops.get(c) - c.offsetTop;
      if (d) c.animate([{ transform: `translateY(${d}px)` }, { transform: 'none' }], { duration: 320, easing: 'cubic-bezier(.2,.7,.2,1)' });
    }
    renumber();
    recheck();
  }
  // Dragging a result by its tick. It follows the pointer and trades places with a neighbour once its middle
  // passes the neighbour's; near the top or bottom of the window the page scrolls along.
  function drag(e, card) {
    if (!seal || e.button) return;
    e.preventDefault();
    // Listening on the window: moving the card in the document drops any pointer capture its tick holds.
    const before = cardsNow().indexOf(card), id = e.pointerId;
    let y = e.clientY, raf = 0;
    const hold = y + scrollY - card.offsetTop; // where on the card the pointer holds it
    const follow = () => {
      const top = y + scrollY - hold, mid = top + card.offsetHeight / 2;
      for (;;) {
        const prev = card.previousElementSibling, next = card.nextElementSibling;
        if (prev && prev.matches('.result') && mid < prev.offsetTop + prev.offsetHeight / 2) place(card, prev, card);
        else if (next && mid > next.offsetTop + next.offsetHeight / 2) place(card, next.nextElementSibling, card);
        else break;
      }
      card.style.transform = `translateY(${top - card.offsetTop}px)`;
    };
    const tick = () => {
      const edge = 70, v = y < edge ? y - edge : y > innerHeight - edge ? y - (innerHeight - edge) : 0;
      if (v) { scrollBy(0, Math.max(-14, Math.min(14, v / 4))); follow(); }
      raf = requestAnimationFrame(tick);
    };
    const move = (ev) => { if (ev.pointerId === id) { y = ev.clientY; follow(); } };
    const drop = (ev) => {
      if (ev.pointerId !== id) return;
      cancelAnimationFrame(raf);
      removeEventListener('pointermove', move); removeEventListener('pointerup', drop); removeEventListener('pointercancel', drop);
      const from = card.style.transform;
      card.style.transform = '';
      const done = () => { card.classList.remove('dragging'); main.classList.remove('dragging-any'); };
      if (calm) done(); else card.animate([{ transform: from }, { transform: 'none' }], { duration: 180, easing: 'cubic-bezier(.2,.7,.2,1)' }).finished.then(done, done);
      if (cardsNow().indexOf(card) !== before) recheck();
    };
    card.classList.add('dragging'); main.classList.add('dragging-any');
    addEventListener('pointermove', move); addEventListener('pointerup', drop); addEventListener('pointercancel', drop);
    raf = requestAnimationFrame(tick);
  }
  // The same move from the keyboard: the arrow keys shift the focused result by one rank.
  let nudged = 0;
  function shiftKey(e, card) {
    if (!seal || (e.key !== 'ArrowUp' && e.key !== 'ArrowDown')) return;
    e.preventDefault();
    const prev = card.previousElementSibling, next = card.nextElementSibling;
    if (e.key === 'ArrowUp' && prev && prev.matches('.result')) place(card, prev);
    else if (e.key === 'ArrowDown' && next) place(card, next.nextElementSibling);
    else return;
    card.querySelector('.grip').focus();
    clearTimeout(nudged); nudged = setTimeout(recheck, 350);
  }

  // The proof panel without a verdict yet, or with only `error` (no proof came).
  function proofPending(n) {
    seal = null; $('named').hidden = true;
    $('proof').hidden = false; $('details').hidden = true; $('toggle').setAttribute('aria-expanded', 'false');
    $('badge').hidden = true; $('toggle').hidden = true; $('facts').textContent = '';
    $('hint').hidden = false; $('hint').textContent = `the server is proving these ${n} results`;
    proving.start();
  }
  function proofFailed(error, label = '✗ No proof') {
    proving.stop();
    $('hint').hidden = true;
    $('badge').hidden = false; $('badge').className = 'badge bad pop'; $('badge').textContent = label;
    $('facts').textContent = error;
  }
  function markResults(ok, why) {
    setResults(ok ? 'verified' : 'rejected');
    $('answer').classList.toggle('unvouched', !ok);
    if (!ok) $('results').prepend(el('div', { className: 'rejected-note', textContent: why + ' These results are not vouched for.' }));
  }
  // The heading of the compact list, with a switch that opens every row.
  function listLabel(n) {
    const all = el('button', { type: 'button', className: 'linkish', textContent: 'Open all' });
    all.onclick = () => {
      const on = cardsNow().some((c) => !c.classList.contains('open'));
      cardsNow().forEach((c) => c.open(on));
      all.textContent = on ? 'Close all' : 'Open all';
    };
    return el('div', { className: 'list-label' }, el('span', { className: 'named-label' }, `All ${n} passages retrieved`), all);
  }
  const setResults = (state) => {
    $('results').classList.remove('pending', 'verified', 'forged', 'rejected');
    $('results').classList.add(state);
    clip.status();
  };
  const skeleton = (n) => Array.from({ length: n }, () => el('div', { className: 'skel' }, el('i'), el('i'), el('i'), el('i')));
  const paint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 120)));

  // One search at a time, until its proof has come: every search takes a place in the server's line for the prover,
  // so a second click must not take another. A different question asked meanwhile waits and runs next.
  let current = 0, asked = '';
  async function run() {
    const text = $('q').value.trim();
    if (!text) return;
    start();
    if (ask) return nudge();
    if (!ready()) {
      if (!busy) queued = true;
      else if (text !== asked) { queued = true; status('Your next search starts when this proof is done.'); }
      return;
    }
    asked = text;
    const me = ++current, stale = () => me !== current;
    examples(false);
    busy = true; $('status').dataset.idle = '0'; ready();
    status('');
    proving.stop(); $('proof').hidden = true; seal = null;
    writing?.abort(); $('answer').hidden = $('answer-by').hidden = true; clip.hide();
    $('results').className = ''; $('results').replaceChildren(...skeleton(3)); $('results').hidden = false;
    let r = null, step = 0; // 0: no results on screen yet, 1: results shown, 2: the proof has arrived
    try {
      // 1. Results: embed here, search there. They are shown at once, marked as not yet proved.
      const t0 = performance.now();
      const { e, q } = await embed(text);
      const embedMs = performance.now() - t0;
      const res = await fetch(API + '/api/search', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ q }) });
      r = await res.json();
      // 503 is the server saying it is busy, in a sentence of its own: shown as it is.
      if (!res.ok) throw Object.assign(new Error(r.error || res.statusText), { plain: res.status === 503 });
      if (stale()) return;
      $('results').className = 'pending';
      $('results').replaceChildren(...(info.answers ? [listLabel(r.results.length)] : []), ...r.results.map((c, i) => resultCard(c, i + 1)));
      $('results').classList.toggle('compact', !!info.answers);
      step = 1;
      proofPending(r.results.length);
      highlight(e, r.results, stale).catch((err) => console.warn('[highlight]', err)); // the results stand without it
      if (info.answers && r.results.length) writeAnswer(text, r);

      // 2. The proof, once the prover gets to it.
      const pres = await fetch(API + '/api/proof/' + r.proof_id);
      const pr = await pres.json();
      if (stale()) return;
      if (!pres.ok) throw new Error(pr.error || pres.statusText);
      step = 2;
      proving.finish('Verifying in your browser…');
      await paint();
      if (stale()) return;
      // Verify with the vector computed here, never one echoed by the server; the passages shown must be
      // the proof's public results, in order.
      const proof = Uint8Array.from(atob(pr.proof.base64), (ch) => ch.charCodeAt(0));
      const t1 = performance.now();
      const check = { query: q, proof, ok: verifier.verify(q, pr.public.top_k, proof), why: 'The proof does not match this query and these results.' };
      check.ms = performance.now() - t1;
      const ids = pr.public.top_k.filter((x) => x).map((x) => x - 1);
      if (check.ok && (ids.length !== r.results.length || r.results.some((c, i) => c.chunk_id !== ids[i]))) {
        check.ok = false; check.why = 'The passages shown are not the ones the proof is about.';
      }
      showProof(r, pr, embedMs, check);
      markResults(check.ok, check.why);
      if (!check.ok) status('The server\'s answer failed verification.', true);
      window.lastSearch = { query: text, response: r, proof: pr, embedMs, check };
    } catch (e) {
      if (stale()) return;
      console.error(e);
      if (step === 0) { $('results').hidden = true; $('proof').hidden = true; status(e.plain ? e.message : (r && r.results ? 'Could not show the results: ' : 'Search failed: ') + e.message, true); }
      else if (step === 1) { proofFailed(e.message); markResults(false, 'No proof came for these results.'); }
      else { proofFailed(e.message, '✗ Proof not checked'); markResults(false, 'Your browser could not check the proof for these results.'); }
    } finally {
      if (!stale()) { busy = false; ready(); }
    }
  }

  function footer() {
    if (!info || !manifest) return;
    const m = manifest;
    $('footer').replaceChildren(
      el('p', { textContent: `Corpus: ${m.corpus.articles.toLocaleString()} articles from ${m.corpus.source} (level 3), split into ${info.nodes.toLocaleString()} passages. Text from Wikipedia, ${m.corpus.license}; each result links to the exact revision used.` }));
    if (info.answers) $('footer').append(el('p', { textContent: `Written answers: the text of your question goes to our server and to Amazon Bedrock, where ${modelName(info.answers.model)} writes the answer. The search itself only sends the vector your browser computes.` }));
    if (home) $('footer').append(el('p', {}, el('a', { href: home, target: '_blank', rel: 'noopener', textContent: 'Open the demo on its own page ↗' })));
  }

  (async () => {
    // config.json, if the page is hosted apart from the service: {"api": "https://…"}.
    try { API = ((await (await fetch(at('config.json'))).json()).api || '').replace(/\/$/, ''); } catch {}
    manifest = await (await fetch(at('manifest.json'))).json();
    loadInfo();
    const mb = MODEL_MB[dtype];
    if (await metered() && !(await cached(dtype))) {
      ask = true;
      if (mb) { $('ask-mb').textContent = mb + ' MB'; $('ask-go').textContent = `Download the model (${mb} MB)`; }
      $('ask').hidden = false;
    }
    if (!lazy) return start();
    if (!ask) status(`The first search downloads the embedding model${mb ? ` (${mb} MB)` : ''}; your browser keeps it afterwards.`);
    $('q').addEventListener('focus', start, { once: true });
  })().catch((e) => status('Could not load the demo: ' + e.message, true));

  return { get info() { return info; } };
}
