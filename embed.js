// Blog embed: puts the search widget into placeholder elements of a page that includes this module, e.g.
//
//   <div data-atlas="search"><a href="https://atlas.example.org/">Open the Atlas demo</a></div>
//   <script type="module" src="https://atlas.example.org/embed.js"></script>
//
// Each placeholder gets a shadow root with app.css, so the page's styles and the widget's never meet; what the
// placeholder held (a link for readers without scripts, say) is no longer shown. The widget, the verifier and its
// key all come from where this file is hosted, and nothing large is downloaded before the reader's first move.
// The ?v= on app.js and app.css: browsers and the CDN keep those files for hours, so change it (here and in
// index.html) when either changes.
import { mount } from './app.js?v=4';

const base = new URL('.', import.meta.url);
for (const host of document.querySelectorAll('[data-atlas="search"]')) {
  if (host.shadowRoot) continue;
  const root = host.attachShadow({ mode: 'open' });
  const css = Object.assign(document.createElement('link'), { rel: 'stylesheet', href: new URL('app.css?v=4', base).href });
  const frame = Object.assign(document.createElement('div'), { className: 'frame', hidden: true });
  css.onload = css.onerror = () => { frame.hidden = false; };
  root.append(css, frame);
  mount(frame, { base, lazy: true, home: base.href });
}
