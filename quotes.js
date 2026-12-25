// The written answer: splitting it into prose and quotes, and finding each quote in the passages. The model marks a
// quote as <quote N>words</quote>, N being the passage it says the words are from.

// An answer, or as much of it as has come, as [{ text }] and [{ text, n, open }] for quotes. `open` is a quote whose
// end has not come. Unless `done`, the start of a marker at the very end is held back.
export function parseAnswer(raw, done = true) {
  if (!done) raw = raw.replace(/<(\/?(q(u(o(t(e[^<>]*)?)?)?)?)?)?$/, '');
  const parts = [];
  let quote = null;
  const add = (text) => {
    if (!text) return;
    if (quote) quote.text += text;
    else if (parts.length && parts[parts.length - 1].n === undefined) parts[parts.length - 1].text += text;
    else parts.push({ text });
  };
  let at = 0;
  for (const m of raw.matchAll(/<quote\s+(\d+)\s*>|<\/?quote[^<>]*>/g)) {
    add(raw.slice(at, m.index)); at = m.index + m[0].length;
    if (quote) quote.open = false;
    quote = null;
    if (m[1]) parts.push(quote = { text: '', n: +m[1], open: true });
  }
  add(raw.slice(at));
  if (done && quote) quote.open = false;
  return parts.filter((p) => p.text.trim() || p.n === undefined);
}

// Text without what a reader would not call a misquote (case, spacing, the style of quotation marks and dashes), and
// for each character left, where it was.
const PLAIN = { '‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', '−': '-', '‐': '-', '‑': '-' };
function plain(s) {
  let out = '';
  const from = [];
  for (let i = 0; i < s.length;) {
    const ch = String.fromCodePoint(s.codePointAt(i));
    let p = ch.normalize('NFKC').toLowerCase();
    if (/^\s*$/.test(p)) p = out && !out.endsWith(' ') ? ' ' : '';
    for (const x of p) { const y = PLAIN[x] || x; out += y; for (let k = 0; k < y.length; k++) from.push(i); }
    i += ch.length;
  }
  return { out, from };
}

// Where a quote is, word for word: { i, start, end }, offsets into texts[i]. The passage the model names (counted
// from 1) comes first; a wrong number is put right if another passage has the words. null if none has them, or if
// they are too few to say anything.
export function findQuote(text, n, texts) {
  const want = plain(text).out.trim().replace(/^["']+|["']+$/g, '').replace(/[.,;:]+$/, '');
  if (want.length < 8) return null;
  const order = texts.map((_, i) => i).sort((a, b) => (b === n - 1) - (a === n - 1) || a - b);
  const word = /[\p{L}\p{N}]/u;
  for (const i of order) {
    const { out, from } = plain(texts[i]);
    for (let p = out.indexOf(want); p >= 0; p = out.indexOf(want, p + 1)) {
      const q = p + want.length;
      // Whole words only.
      if (word.test(out[p]) && word.test(out[p - 1] || ' ') || word.test(out[q - 1]) && word.test(out[q] || ' ')) continue;
      const last = from[q - 1];
      return { i, start: from[p], end: last + String.fromCodePoint(texts[i].codePointAt(last)).length };
    }
  }
  return null;
}
