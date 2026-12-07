const DATA = JSON.parse(document.getElementById('data').textContent);
// run_label: {name: run-config key}, shown with each run in hovers, such as its learning rate.
const RUN_LABEL = Object.entries(DATA.run_label || {});
const CAT = ['#5aa9e6','#f5a623','#7ee787','#e5534b','#bc8cff','#ffd866','#39c5cf','#f778ba','#a5d6ff','#d29922'];
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// Markdown with LaTeX. Math and \$ reach MathJax exactly as written; marked's own lexer handles
// code spans and the other escapes, so a $ inside `code` is just a dollar sign.
marked.use({ extensions: [
  { name: 'dollar', level: 'inline',
    start(s) { const i = s.indexOf('\\$'); return i < 0 ? undefined : i; },
    tokenizer(s) { if (s.startsWith('\\$')) return { type: 'dollar', raw: '\\$' }; },
    renderer() { return '\\$'; } },
  { name: 'math', level: 'inline',
    start(s) { const i = s.indexOf('$'); return i < 0 ? undefined : i; },
    tokenizer(s) { const m = /^\$\$[\s\S]+?\$\$/.exec(s) || /^\$(?:\\[\s\S]|[^\\$\n]|\n(?![ \t]*\n))+?\$/.exec(s);
                   if (m) return { type: 'math', raw: m[0] }; },
    renderer(t) { return esc(t.raw); } },
]});
const md = text => marked.parse(String(text || ''));

let typesetting = Promise.resolve();   // MathJax calls one at a time
function typeset(node) {
  if (!window.MathJax || !MathJax.startup) return;
  typesetting = typesetting.then(() => MathJax.startup.promise).then(() => MathJax.typesetPromise([node]))
                           .catch(e => console.error(e));
}
function untypeset(node) { try { if (window.MathJax && MathJax.typesetClear) MathJax.typesetClear([node]); } catch (e) {} }

// Comments: Markdown + LaTeX notes on any panel, group, video or section. They are kept in this
// browser (localStorage, when the page may use it) and leave it through "Export notes".
const NOTES_KEY = DATA.notes_key || 'wandb-ablation-dashboard-notes';
const NOTES = (() => { try { return JSON.parse(localStorage.getItem(NOTES_KEY) || '{}'); } catch (e) { return {}; } })();
let noteCount = null;
function saveNotes() { try { localStorage.setItem(NOTES_KEY, JSON.stringify(NOTES)); } catch (e) {} updateCount(); }
function updateCount() { if (noteCount) { const n = Object.keys(NOTES).length; noteCount.textContent = `${n} comment${n === 1 ? '' : 's'}`; } }
function noteBox(id, label) {
  const box = el('div', 'note'), add = el('button', 'add', '+ ' + esc(label));
  const area = el('textarea'), preview = el('div', 'preview md');
  area.placeholder = 'Markdown with $LaTeX$; click outside to render, click the text to edit';
  area.value = NOTES[id] || '';
  const show = editing => { add.style.display = editing || NOTES[id] ? 'none' : '';
    area.style.display = editing ? '' : 'none'; preview.style.display = !editing && NOTES[id] ? '' : 'none'; };
  const refresh = () => { untypeset(preview); preview.innerHTML = md(NOTES[id] || ''); typeset(preview); };
  add.onclick = () => { show(true); area.focus(); };
  preview.onclick = () => { show(true); area.focus(); };
  area.oninput = () => { if (area.value.trim()) NOTES[id] = area.value; else delete NOTES[id]; saveNotes(); };
  area.onblur = () => { refresh(); show(false); };
  box.append(add, area, preview); refresh(); show(false);
  return box;
}

// A PNG of one panel as it looks now: title, legend and the uPlot canvas on the panel background.
function panelImage(u, title, legend) {
  const src = u.ctx.canvas, r = window.devicePixelRatio || 1, W = src.width + 20 * r;
  const meas = document.createElement('canvas').getContext('2d'); meas.font = `${11 * r}px sans-serif`;
  let x = 10 * r, rows = legend.length ? 1 : 0;
  const items = legend.map(l => { const w = 22 * r + meas.measureText(l.label).width + 12 * r;
    if (x + w > W - 10 * r && x > 10 * r) { rows++; x = 10 * r; } const it = { ...l, x, row: rows - 1 }; x += w; return it; });
  const top = 28 * r, legH = rows * 16 * r, H = top + legH + src.height + 10 * r;
  const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d');
  g.fillStyle = '#171a21'; g.fillRect(0, 0, W, H); g.textBaseline = 'middle';
  g.fillStyle = '#e6e6e6'; g.font = `600 ${13 * r}px sans-serif`; g.fillText(title, 10 * r, 14 * r);
  g.font = `${11 * r}px sans-serif`;
  items.forEach(it => { const y = top + it.row * 16 * r + 8 * r;
    g.fillStyle = it.color; g.fillRect(it.x, y - 1.5 * r, 14 * r, 3 * r); g.fillStyle = '#9aa4b2'; g.fillText(it.label, it.x + 20 * r, y); });
  g.drawImage(src, 10 * r, top + legH);
  return c.toDataURL('image/png');
}
function videoFrame(v) {
  if (!v.videoWidth) return null;
  const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0); return c.toDataURL('image/png');
}

function exportText() {
  const parts = (window.__dashboard || []).flatMap(S => S.exportMd());
  if (!parts.length) return '';
  return [`# ${DATA.title}`, '', `_Comments exported ${new Date().toLocaleString()}_`, '', ...parts].join('\n');
}
function showExport() {
  const text = exportText(), modal = el('div', 'modal'), box = el('div', 'box'); modal.appendChild(box);
  box.appendChild(el('div', 'row', '<span style="margin-right:auto">Markdown with the plots as inline PNG images</span>'));
  const ta = el('textarea'); ta.readOnly = true; ta.value = text || 'No comments yet: add one under any plot, group, video or section.';
  const row = box.querySelector('.row'), dl = el('button', 'btn', 'Download .md'), cp = el('button', 'btn', 'Copy'), cl = el('button', 'btn', 'Close');
  dl.onclick = () => { try { const a = el('a'); a.href = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }));
    a.download = 'dashboard-comments.md'; document.body.appendChild(a); a.click(); a.remove(); }
    catch (e) { ta.select(); } };
  cp.onclick = () => { const fallback = () => { ta.focus(); ta.select(); try { document.execCommand('copy'); } catch (e) {} };
    (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(() => { cp.textContent = 'Copied'; }, fallback); };
  cl.onclick = () => modal.remove();
  modal.onclick = e => { if (e.target === modal) modal.remove(); };
  row.append(dl, cp, cl); box.appendChild(ta); document.body.appendChild(modal);
}

function bytes(b64) { const s = atob(b64), b = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); return b.buffer; }
function viridis(t) { // a short sequential ramp for many-valued axes such as lr
  const s = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
  const x = Math.min(Math.max(t, 0), 1) * (s.length - 1), i = Math.min(Math.floor(x), s.length - 2), f = x - i;
  return 'rgb(' + s[i].map((c, k) => Math.round(c + f * (s[i + 1][k] - c))).join(',') + ')'; }
const fmt = v => v == null ? '–' : (Math.abs(v) >= 1e3 || (Math.abs(v) < 1e-3 && v !== 0)) ? v.toExponential(2) : v.toPrecision(3);
// Short tick labels (1e6, 7.5e4, 2.5e-4, 0.75), so wide numbers are never clipped.
const tick = v => v == null ? '' : (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0))
  ? v.toExponential(1).replace('e+', 'e').replace('.0e', 'e') : String(+v.toPrecision(4));
// At most about six labelled decades on a log axis, however many it spans.
function logSplits(u, ai, min, max) {
  const a = Math.floor(Math.log10(min)), b = Math.ceil(Math.log10(max)), step = Math.max(1, Math.ceil((b - a) / 5)), out = [];
  for (let k = a; k <= b; k += step) { const v = Math.pow(10, k); if (v >= min && v <= max) out.push(v); }
  return out.length ? out : [min, max];
}

// Shared by tables and grids. A cell's value: integers and strings as they are, other numbers to 4 digits.
const show = v => v == null ? '–' : typeof v !== 'number' || Number.isInteger(v) ? String(v)
  : Math.abs(v) < 1e-3 ? v.toExponential(2) : String(+v.toPrecision(4));
const htmlTable = (head, rows) => '<table class="best"><tr>' + head.map(h => `<th>${h}</th>`).join('') + '</tr>'
  + rows.map(r => '<tr>' + r.map(c => `<td>${c}</td>`).join('') + '</tr>').join('') + '</table>';
const slugify = s => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
// {metric: its panel's title}, for the metrics the sections' run tables hold.
function metricTitles(secs) {
  const titles = {};
  secs.forEach(s => s.blocks.forEach(b => { if (b.type === 'panels') b.panels.forEach(p => { if (s.table[p.metric]) titles[p.metric] = p.title; }); }));
  return titles;
}
// An axis's display name in the first section that sweeps it, else the key; as LaTeX, a single
// letter as it is and anything longer as text.
const axisName = (secs, k) => { for (const s of secs) { const a = s.axes.find(a => a.key === k); if (a) return a.name; } return k; };
const texName = n => /^[A-Za-z]$/.test(n) ? n : `\\text{${n}}`;
// Ranking: the good side of the threshold, and filters as shown values ('all' for none).
function rankingState(cfg) {
  return { metric: cfg.metric, below: cfg.better !== 'above', threshold: cfg.threshold ?? null,
           filters: Object.fromEntries(Object.entries(cfg.filters || {}).map(([k, v]) => [k, show(v)])) };
}
const reaches = (st, v) => v != null && st.threshold != null && (st.below ? v <= st.threshold : v >= st.threshold);
const mark = (st, v) => reaches(st, v) ? `<b class="ok">${show(v)}</b>` : show(v);
// A section's runs that pass the filters, did not diverge and logged the metric, best first.
function ranked(s, metric, st) {
  const y = s.table[metric] || [];
  return y.map((v, i) => i).filter(i => y[i] != null && s.regimes[i] !== 'diverged' &&
      Object.entries(st.filters).every(([k, f]) => f === 'all' || show((s.table[k] || [])[i]) === f))
    .sort((i, j) => st.below ? y[i] - y[j] : y[j] - y[i]);
}
function choice(bar, name, options, value, set, render) {
  const l = el('label', null, esc(name)), s = el('select');
  options.forEach(([v, text]) => s.add(new Option(text, v, false, v === value)));
  s.onchange = () => { set(s.value); render(); }; l.appendChild(s); bar.appendChild(l);
}
// The better side, the threshold and a filter per key (with the values the sections' runs have).
function rankingControls(bar, secs, st, keys, names, render) {
  choice(bar, 'better', [['below', 'below the threshold'], ['above', 'above the threshold']],
         st.below ? 'below' : 'above', v => st.below = v === 'below', render);
  const l = el('label', null, 'threshold'), t = el('input'); t.type = 'number'; t.step = 'any'; t.value = st.threshold ?? '';
  t.oninput = () => { st.threshold = t.value === '' ? null : +t.value; render(); }; l.appendChild(t); bar.appendChild(l);
  keys.forEach(k => {
    const values = [...new Set(secs.flatMap(s => s.table[k] || []))].filter(v => v != null)
      .sort((a, b) => typeof a === 'number' ? a - b : String(a).localeCompare(String(b))).map(show);
    choice(bar, names[k] || k, [['all', 'all'], ...values.map(v => [v, v])], st.filters[k] || 'all', v => st.filters[k] = v, render);
  });
}

// A table block: the best runs by one metric, among those that pass the filters and did not
// diverge. After the sections (`page`), each section's best run and how many of its runs reach
// the threshold; in a section, its best runs, up to `limit`. Metric, side, threshold and filters
// can be changed in the page.
function Table(cfg, secs, parent, page) {
  const titles = metricTitles(secs), st = rankingState(cfg), limit = cfg.limit || 10;
  // The columns to filter on: those that some section sweeps.
  const params = Object.keys(cfg.columns).filter(k => secs.some(s => s.axes.some(a => a.key === k || a.key === k + '_index')));
  const bar = el('div', 'controls'), out = el('div'); parent.append(bar, out);
  choice(bar, 'metric', Object.entries(titles), st.metric, v => st.metric = v, render);
  rankingControls(bar, secs, st, params, cfg.columns, render);
  typeset(bar);
  function render() {
    untypeset(out);
    const cols = Object.entries(cfg.columns);
    if (!(st.metric in cfg.columns)) cols.push([st.metric, titles[st.metric] || st.metric]);
    const cell = (s, i, k) => k === st.metric ? mark(st, s.table[k][i]) : esc(show((s.table[k] || [])[i]));
    const reached = (s, idx) => idx.filter(i => reaches(st, s.table[st.metric][i])).length;
    if (page) {
      out.innerHTML = htmlTable(['sweep', ...cols.map(c => esc(c[1])), 'reach the threshold'], secs.map(s => {
        const idx = ranked(s, st.metric, st);
        return [esc(s.title), ...cols.map(([k]) => idx.length ? cell(s, idx[0], k) : '–'), `${reached(s, idx)} / ${idx.length}`]; }));
    } else {
      const s = secs[0], idx = ranked(s, st.metric, st);
      out.innerHTML = htmlTable(['', ...cols.map(c => esc(c[1]))], idx.slice(0, limit).map((i, r) => [r + 1, ...cols.map(([k]) => cell(s, i, k))]))
        + `<div class="md">${reached(s, idx)} of the ${idx.length} runs that pass the filters and did not diverge reach the threshold.</div>`;
    }
    typeset(out);
  }
  render();
}

// A grid block of the best run per pair of values: at each `rows` and `cols` value (run-config
// keys), the best value of the metric among the runs that pass the filters and did not diverge.
// With `crossing`, per row the smallest cols value that reaches the threshold, interpolated in
// log cols around the crossing, and with `fit: power` the least-squares fit cols* = C rows^beta.
function gridTitle(b, secs) {
  const R = texName(axisName(secs, b.rows)), C = texName(axisName(secs, b.cols)), m = metricTitles(secs)[b.value.best] || b.value.best;
  return b.crossing ? `${m}: $${C}^\\ast(${R})$` : `${m}: the best run by $${R}$ and $${C}$`;
}
function BestGrid(cfg, secs, parent) {
  const metric = cfg.value.best, st = rankingState(cfg);
  const R = texName(axisName(secs, cfg.rows)), C = texName(axisName(secs, cfg.cols)), star = `$${C}^\\ast(${R})$`;
  const keys = [...new Set(secs.flatMap(s => s.axes.map(a => a.key)))].filter(k => k !== cfg.rows && k !== cfg.cols);
  const bar = el('div', 'controls'), out = el('div'); parent.append(bar, out);
  rankingControls(bar, secs, st, keys, Object.fromEntries(keys.map(k => [k, axisName(secs, k)])), render);
  typeset(bar);
  const order = vs => vs.every(v => typeof v === 'number') ? vs.sort((a, b) => a - b) : vs.sort((a, b) => String(a).localeCompare(String(b)));
  function render() {
    untypeset(out);
    const best = new Map();                                // row value -> Map(col value -> the best value)
    secs.forEach(s => ranked(s, metric, st).forEach(i => {
      const r = (s.table[cfg.rows] || [])[i], c = (s.table[cfg.cols] || [])[i], y = s.table[metric][i];
      if (r == null || c == null) return;
      if (!best.has(r)) best.set(r, new Map());
      const row = best.get(r), old = row.get(c);
      if (old == null || (st.below ? y < old : y > old)) row.set(c, y); }));
    const rs = order([...best.keys()]), cs = order([...new Set(rs.flatMap(r => [...best.get(r).keys()]))]);
    const numeric = [...rs, ...cs].every(v => typeof v === 'number'), points = [];   // (log row, log crossing) inside the grid
    const lines = rs.map(r => {
      const row = best.get(r), cells = cs.map(c => row.has(c) ? mark(st, row.get(c)) : '–');
      if (!cfg.crossing) return [esc(show(r)), ...cells];
      const have = cs.filter(c => row.has(c)), k = have.findIndex(c => reaches(st, row.get(c)));
      let x = k < 0 ? `&gt; ${esc(show(have[have.length - 1]))}` : `&le; ${esc(show(have[0]))}`;
      if (k > 0 && numeric) { const a = row.get(have[k - 1]), b = row.get(have[k]), t = (a - st.threshold) / (a - b);
        const v = Math.exp(Math.log(have[k - 1]) + t * Math.log(have[k] / have[k - 1]));
        points.push([Math.log(r), Math.log(v)]); x = Math.round(v); }
      return [esc(show(r)), ...cells, `<b>${x}</b>`]; });
    let text = `Rows are $${R}$ and columns $${C}$. A cell is the best run's value at its last step, green where it reaches the threshold.`;
    if (cfg.crossing) text += ` ${star} is the smallest $${C}$ that reaches it, interpolated in $\\log ${C}$ between the two grid values around the crossing.`;
    if (cfg.fit) {
      let law = `A fit of $${C}^\\ast\\propto ${R}^{\\beta}$ needs the crossing inside the grid at two or more $${R}$.`;
      if (points.length > 1) {
        const mean = k => points.reduce((sum, p) => sum + p[k], 0) / points.length, x = mean(0), y = mean(1);
        const beta = points.reduce((sum, p) => sum + (p[0] - x) * (p[1] - y), 0) / points.reduce((sum, p) => sum + (p[0] - x) ** 2, 0);
        law = `$${C}^\\ast\\approx ${show(Math.exp(y - beta * x))}\\,${R}^{${beta.toFixed(2)}}$, least squares in log-log over ${points.length} values of $${R}$.`;
      }
      text += ' ' + law;
    }
    out.innerHTML = '<div class="md">' + md(text) + '</div>'
      + htmlTable([`$${R}$`, ...cs.map(c => esc(show(c))), ...(cfg.crossing ? [star] : [])], lines);
    typeset(out);
  }
  render();
}

// A grid block of one run per cell: its regime (colored) or a metric at its last step (green
// where it reaches the threshold), one line per combination of the rows' axes and one column per
// value of cols.
function RunGrid(b, secs, parent) {
  const C = DATA.regime_colors, regime = b.value === 'regime', st = { below: b.better !== 'above', threshold: b.threshold ?? null };
  const tag = c => c.split(' ').map(w => w[0].toUpperCase()).join('');   // e.g. EOS, PS
  const cell = c => c == null ? '<td></td>' : regime ? `<td title="${esc(c)}" style="color:${C[c]};background:${C[c]}26">${tag(c)}</td>`
                                                     : `<td>${mark(st, c)}</td>`;
  const what = b.title || `${regime ? 'regime' : (metricTitles(secs)[b.value] || b.value)} of every run: `
    + (b.rows.length ? `one row per ${b.rows.length > 1 ? `(${b.rows.join(', ')})` : b.rows[0]}, ` : '')
    + `one column per ${b.cols}` + (b.fixed.length ? `, at ${b.fixed.join(', ')}` : '');
  const d = el('details', 'md'); d.open = true;
  d.innerHTML = `<summary>${esc(what)}</summary>`
    + '<table class="best"><tr>' + [...b.rows, ...b.labels].map(h => `<th>${esc(h)}</th>`).join('') + '</tr>'
    + b.lines.map(r => '<tr>' + r.labels.map(l => `<td>${esc(l)}</td>`).join('') + r.cells.map(cell).join('') + '</tr>').join('')
    + '</table>' + (regime ? '<div class="legend">' + Object.entries(C).map(([k, c]) => `<span style="color:${c}">${tag(k)} ${esc(k)}</span>`).join('') + '</div>' : '');
  parent.appendChild(d);
}

// A divergence block: eta_max, with every lr scan's when they differ.
function Divergence(b, parent) {
  parent.appendChild(el('div', 'md', md(b.summary)));
  if (b.table) { const d = el('details', 'md');
    d.innerHTML = '<summary>the lr scans with a diverged run</summary>' + md(b.table); parent.appendChild(d); }
}

// A block other than panels and videos (which a section builds itself), in one section (`secs`
// is that section) or after the sections (`page`, over all of them, under its own heading).
function Block(b, secs, parent, page, title, id) {
  if (b.type === 'text') { parent.appendChild(el('div', 'md', md(b.text))); return; }
  if (b.type === 'divergence') { Divergence(b, parent); return; }
  if (b.type === 'grid' && b.lines) { RunGrid(b, secs, parent); return; }
  title = title || b.title || (b.type === 'table' ? 'Best runs' : gridTitle(b, secs));
  if (page) { const wrap = el('section'); wrap.id = id || slugify(title); parent.appendChild(wrap);
    wrap.appendChild(el('h2', null, esc(title))); parent = wrap; }
  else parent.appendChild(el('h3', null, esc(title)));
  (b.type === 'table' ? Table : BestGrid)(b, secs, parent, page);
}

function Section(sec, root) {
  const L = sec.steps, runs = sec.runs, ax = sec.axes;
  const Steps = sec.step_bytes === 2 ? Uint16Array : Uint32Array;
  const metrics = Object.fromEntries(Object.entries(sec.metrics).map(([k, m]) =>
    [k, { s: new Steps(bytes(m.s)), v: new Float32Array(bytes(m.v)), o: new Uint32Array(bytes(m.o)) }]));
  const groups = sec.blocks.filter(b => b.type === 'panels'), videos = sec.blocks.filter(b => b.type === 'video');
  // horizon: the last step drawn, null for every step (the spec's `horizon`, then the control bar's).
  const state = { colorBy: sec.defaults.color_by, filters: { ...sec.defaults.filters }, log: {},
                  horizon: sec.defaults.horizon ?? null };
  const lastStep = () => state.horizon ?? L - 1;
  groups.forEach(g => g.panels.forEach(p => state.log[p.metric] = !!p.log_y));
  const axisIdx = Object.fromEntries(ax.map((a, i) => [a.key, i]));
  const wrap = el('section'); wrap.id = sec.id; root.appendChild(wrap);
  wrap.appendChild(el('h2', null, esc(sec.title)));
  if (sec.text) wrap.appendChild(el('div', 'md', md(sec.text)));
  wrap.appendChild(noteBox(`${sec.id}::section`, 'comment on this section'));
  // Comments on videos were keyed by the video's place among the section's videos; key them by name.
  videos.forEach((v, i) => { const old = `${sec.id}::video::${i}`, key = `${sec.id}::video::${v.name}`;
    if (NOTES[old] && !NOTES[key]) { NOTES[key] = NOTES[old]; delete NOTES[old]; saveNotes(); } });
  // The blocks in order. A panel group's frame (heading, text, grid, comment) is built once: a
  // control change redraws only the panel grids, so videos being watched and comments being typed
  // stay put. The control bar, the run set of every panel group, goes before the first one.
  let bar = null;
  const frames = [], vids = {};
  sec.blocks.forEach(b => {
    if (b.type === 'panels') {
      if (!bar) { bar = el('div', 'controls'); wrap.appendChild(bar); }
      wrap.appendChild(el('h3', null, esc(b.title)));
      if (b.text) wrap.appendChild(el('div', 'md', md(b.text)));
      const grid = el('div', 'grid'); wrap.appendChild(grid);
      const key = `${sec.id}::group::${b.id}`, old = `${sec.id}::group::${b.title}`;   // keyed by id; move a title-keyed comment
      if (key !== old && NOTES[old] && !NOTES[key]) { NOTES[key] = NOTES[old]; delete NOTES[old]; saveNotes(); }
      wrap.appendChild(noteBox(key, `comment on ${b.title}`));
      frames.push({ g: b, grid });
    } else if (b.type === 'video') {
      if (!b.src) return;                                   // built with --no-videos
      const box = el('div', 'videos'), vid = el('video');
      Object.assign(vid, { controls: true, loop: true, muted: true, playsInline: true }); vid.src = b.src; vids[b.name] = vid;
      box.append(vid, el('div', 'd', esc(b.caption)), noteBox(`${sec.id}::video::${b.name}`, 'comment on this video'));
      wrap.appendChild(box);
    } else Block(b, [sec], wrap, false);
  });
  let charts = [], legendItems = [];

  function runSet() {
    return [`color by ${ax[axisIdx[state.colorBy]].name}`, ...ax.filter(a => a.key !== state.colorBy).map(a =>
      `${a.name} = ${state.filters[a.key] === 'all' ? 'all' : a.labels[state.filters[a.key]]}`),
      ...(state.horizon == null ? [] : [`steps 0–${state.horizon}`])].join(' · ');
  }
  function videoMd(b) {
    const n = NOTES[`${sec.id}::video::${b.name}`]; if (!n || !b.src) return [];
    const img = videoFrame(vids[b.name]);
    return ['#### Video', '', `_${b.caption}_`, '', ...(img ? [`![video frame](${img})`, ''] : []), n, ''];
  }
  // This section's comments as Markdown, in block order, with images of the commented panels as
  // they look now. A video's comment goes under the panel group before it.
  function exportMd() {
    const out = [], note = id => NOTES[`${sec.id}::${id}`];
    let head = 'Videos', lines = [];
    const flush = () => { if (lines.length) out.push(`### ${head}`, '', ...lines); lines = []; };
    sec.blocks.forEach(b => {
      if (b.type === 'panels') {
        flush(); head = b.title;
        if (note(`group::${b.id}`)) lines.push(note(`group::${b.id}`), '');
        b.panels.forEach(p => { const n = note(`panel::${p.metric}`); if (!n) return;
          const c = charts.find(c => c.metric === p.metric);
          lines.push(`#### ${p.title}`, '');
          if (p.text) lines.push(p.text, '');
          if (c) lines.push(`![${p.title}](${panelImage(c.u, p.title, legendItems)})`, '');
          lines.push(n, ''); });
      } else if (b.type === 'video') lines.push(...videoMd(b));
    });
    flush();
    if (!note('section') && !out.length) return [];
    return [`## ${sec.title}`, '', ...(groups.length ? [`_Run set: ${runSet()}_`, ''] : []),
            ...(note('section') ? [note('section'), ''] : []), ...out];
  }
  (window.__dashboard = window.__dashboard || []).push({ id: sec.id, state, charts: () => charts.map(c => c.u), exportMd });

  function controls() {
    bar.innerHTML = '';
    const cb = el('label', null, 'color by');
    const s = el('select'); ax.forEach(a => s.add(new Option(a.name, a.key, false, a.key === state.colorBy)));
    s.onchange = () => { const old = state.colorBy; state.colorBy = s.value;
      delete state.filters[s.value]; state.filters[old] = 'all'; controls(); render(); };
    cb.appendChild(s); bar.appendChild(cb);
    ax.filter(a => a.key !== state.colorBy).forEach(a => {
      const l = el('label', null, esc(a.name));
      const f = el('select'); f.add(new Option('all', 'all'));
      a.labels.forEach((lab, i) => f.add(new Option(lab, i, false, state.filters[a.key] === i)));
      f.onchange = () => { state.filters[a.key] = f.value === 'all' ? 'all' : +f.value; render(); };
      l.appendChild(f); bar.appendChild(l);
    });
    const hl = el('label', null, 'horizon'), h = el('input');
    Object.assign(h, { type: 'number', min: 1, max: L - 1, step: 1, placeholder: `all ${L - 1}`, value: state.horizon ?? '' });
    h.title = 'the last step plotted; empty for every step';
    h.onchange = () => { const v = Math.floor(+h.value);
      state.horizon = h.value !== '' && v >= 1 && v < L - 1 ? v : null; h.value = state.horizon ?? ''; render(); };
    hl.appendChild(h); bar.appendChild(hl);
    bar.appendChild(el('span', 'count'));
    bar.appendChild(el('div', 'legend'));
  }

  function selected() {
    const c = axisIdx[state.colorBy];
    return runs.map((r, i) => i).filter(i => ax.every((a, k) =>
      a.key === state.colorBy || state.filters[a.key] === 'all' || runs[i][k] === state.filters[a.key]))
      .sort((i, j) => runs[i][c] - runs[j][c]);
  }

  function colorOf(v) { const a = ax[axisIdx[state.colorBy]];
    return a.values.length <= CAT.length ? CAT[v % CAT.length] : viridis(v / (a.values.length - 1)); }

  // A run's legend label: the color axis and the unfiltered axes, then its run_label values.
  function label(i) { const r = runs[i];
    return [...ax.filter(a => a.key === state.colorBy || state.filters[a.key] === 'all')
             .map(a => (a.key !== state.colorBy ? a.name + '=' : '') + a.labels[r[axisIdx[a.key]]]),
            ...RUN_LABEL.flatMap(([name, key]) => { const v = (sec.table[key] || [])[i]; return v == null ? [] : [`${name}=${fmt(v)}`]; })].join(' · '); }

  // One run's points at their own steps: undefined between them (drawn through), null where the
  // run is NaN/inf or, on a log axis, not positive (drawn as a gap).
  function curve(m, r, log, H) { const a = new Array(H + 1);
    for (let k = m.o[r]; k < m.o[r + 1] && m.s[k] <= H; k++) { const v = m.v[k]; a[m.s[k]] = Number.isFinite(v) && (!log || v > 0) ? v : null; }
    return a; }

  // The y range of the runs that did not diverge (all of them if every one did) and the panel's
  // reference line, kept under 1e15: uPlot draws no ticks once a scale needs more than 17
  // integer digits.
  function yRange(m, sel, log, hline, H) {
    const keep = sel.filter(i => sec.regimes[i] !== 'diverged'), pool = keep.length ? keep : sel;
    let lo = Infinity, hi = -Infinity;
    for (const r of pool) for (let k = m.o[r]; k < m.o[r + 1] && m.s[k] <= H; k++) { const v = m.v[k];
      if (Number.isFinite(v) && (!log || v > 0)) { if (v < lo) lo = v; if (v > hi) hi = v; } }
    if (hline != null && (!log || hline > 0)) { lo = Math.min(lo, hline); hi = Math.max(hi, hline); }
    if (!(lo <= hi)) return log ? [1e-3, 1] : [0, 1];
    hi = Math.min(hi, 1e15); lo = Math.min(Math.max(lo, log ? 1e-300 : -1e15), hi);
    if (log) return [lo / 1.3, hi * 1.3];
    const pad = (hi - lo) * 0.05 || Math.abs(hi) * 0.05 || 1;
    return [lo - pad, hi + pad];
  }

  function render() {
    const y = window.scrollY; wrap.style.minHeight = wrap.offsetHeight + 'px';   // keep the page from shrinking
    charts.forEach(c => c.u.destroy()); charts = [];
    frames.forEach(({ grid }) => { untypeset(grid); grid.innerHTML = ''; });
    const sel = selected(), c = axisIdx[state.colorBy], a = ax[c], H = lastStep(), X = Array.from({ length: H + 1 }, (_, i) => i);
    bar.querySelector('.count').textContent = `${sel.length} run${sel.length === 1 ? '' : 's'}`;
    const shown = [...new Set(sel.map(i => runs[i][c]))];
    legendItems = shown.map(v => ({ label: a.labels[v], color: colorOf(v) }));
    bar.querySelector('.legend').innerHTML = shown.map(v =>
      `<span><i style="background:${colorOf(v)}"></i>${esc(a.labels[v])}</span>`).join('');
    frames.forEach(({ g, grid }) => {
      g.panels.forEach(p => {
        const box = el('div', 'panel'); grid.appendChild(box);
        const head = el('div', 'head'); box.appendChild(head);
        head.appendChild(el('span', 't', esc(p.title)));
        const btn = el('button', state.log[p.metric] ? 'on' : '', 'log y'); head.appendChild(btn);
        btn.onclick = () => { state.log[p.metric] = !state.log[p.metric]; render(); };
        box.appendChild(el('div', 'd md', p.text ? md(p.text) : ''));
        const readout = el('div', 'readout'); box.appendChild(readout);
        const plot = el('div'); plot.style.minHeight = '210px'; box.appendChild(plot);   // uPlot sizes itself a tick later
        box.appendChild(noteBox(`${sec.id}::panel::${p.metric}`, 'comment'));
        const m = metrics[p.metric];
        if (!m || !sel.length) { plot.appendChild(el('div', 'empty', m ? 'no runs match' : 'not logged by this sweep')); return; }
        const log = state.log[p.metric], range = yRange(m, sel, log, p.hline, H);
        const data = [X, ...sel.map(i => curve(m, i, log, H))];
        const series = [{}, ...sel.map(i => ({ label: label(i), stroke: colorOf(runs[i][c]), width: 1.4,
                                              points: { show: false } }))];
        const axis = { stroke: '#9aa4b2', grid: { stroke: '#262a33', width: 1 }, ticks: { stroke: '#262a33', width: 1 },
                       font: '11px -apple-system, sans-serif' };
        const opts = { width: Math.max(plot.clientWidth || box.clientWidth - 20, 200), height: 210, series,
          legend: { show: false }, cursor: { sync: { key: sec.id }, points: { show: false } },
          scales: { x: { time: false }, y: log ? { distr: 3, log: 10, range: () => range } : { range: () => range } },
          axes: [{ ...axis, label: 'step', labelSize: 16, labelFont: '11px sans-serif' },
                 { ...axis, size: 56, values: (u, splits) => splits.map(tick),
                   ...(log ? { splits: logSplits, filter: (u, splits) => splits } : {}) }],   // label every chosen decade
          hooks: { setCursor: [u => { const k = u.cursor.idx, idxs = u.cursor.idxs || [];
            if (k == null) { readout.textContent = ''; return; }
            const vals = sel.map((r, s) => { const j = idxs[s + 1];
              return `${series[s + 1].label}: ${fmt(j == null ? null : u.data[s + 1][j])}${j != null && j !== k ? ' @' + j : ''}`; });
            readout.textContent = `step ${k}` + (vals.length <= 6 ? '  ·  ' + vals.join('  ·  ') : `  ·  ${vals.length} runs`); }],
            draw: [u => { if (p.hline == null || (log && p.hline <= 0)) return;     // the panel's dashed reference line
              const c = u.ctx, b = u.bbox, y = Math.round(u.valToPos(p.hline, 'y', true)), r = window.devicePixelRatio || 1;
              c.save(); c.strokeStyle = 'rgba(230,230,230,.7)'; c.lineWidth = r; c.setLineDash([6 * r, 4 * r]);
              c.beginPath(); c.moveTo(b.left, y); c.lineTo(b.left + b.width, y); c.stroke(); c.restore(); }] } };
        charts.push({ u: new uPlot(opts, data, plot), el: plot, metric: p.metric });
      });
    });
    frames.forEach(({ grid }) => typeset(grid));
    requestAnimationFrame(() => { wrap.style.minHeight = ''; window.scrollTo(0, y); });   // after uPlot has sized
  }
  if (!groups.length) return;                          // no panels: no control bar
  controls(); render();
  let t; window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(() =>
    charts.forEach(({ u, el }) => u.setSize({ width: Math.max(el.clientWidth, 200), height: 210 })), 150); });
}


const app = document.getElementById('app');
{ const bar = el('div', 'toolbar'); noteCount = el('span'); const ex = el('button', 'btn', 'Export comments');
  ex.onclick = showExport; bar.append(noteCount, ex); app.appendChild(bar); updateCount(); }
// The spec's own blocks, after the sections: tables and grids over all of them, each with a heading.
const used = new Set();
const pageBlocks = (DATA.blocks || []).map(b => {
  if (b.type === 'text') return { b };
  const title = b.title || (b.type === 'table' ? 'Best runs' : gridTitle(b, DATA.sections));
  let id = slugify(title) || 'block'; while (used.has(id)) id += '-'; used.add(id);
  return { b, title, id };
});
if (DATA.sections.length > 1 || DATA.text) {
  app.appendChild(el('h1', null, esc(DATA.title)));
  if (DATA.text) app.appendChild(el('div', 'md', md(DATA.text)));
  const nav = el('nav'); app.appendChild(nav);
  DATA.sections.forEach(s => { const a = el('a', null, esc(s.title)); a.href = '#' + s.id; nav.appendChild(a); });
  pageBlocks.forEach(({ title, id }) => { if (!title) return; const a = el('a', null, esc(title)); a.href = '#' + id; nav.appendChild(a); });
}
DATA.sections.forEach(s => Section(s, app));
pageBlocks.forEach(({ b, title, id }) => Block(b, DATA.sections, app, true, title, id));
typeset(app);
