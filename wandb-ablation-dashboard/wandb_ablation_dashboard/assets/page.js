const DATA = JSON.parse(document.getElementById('data').textContent);
// The run-config keys of the spec's `keys:` that the page reads: lr (each run's absolute learning
// rate, shown in hovers), d and n (the axes of best_runs.sample_complexity).
const KEYS = DATA.keys || {};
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

function Section(sec, root) {
  const L = sec.steps, runs = sec.runs, ax = sec.axes;
  const Steps = sec.step_bytes === 2 ? Uint16Array : Uint32Array;
  const metrics = Object.fromEntries(Object.entries(sec.metrics).map(([k, m]) =>
    [k, { s: new Steps(bytes(m.s)), v: new Float32Array(bytes(m.v)), o: new Uint32Array(bytes(m.o)) }]));
  // horizon: the last step drawn, null for every step (the spec's `horizon`, then the control bar's).
  const state = { colorBy: sec.defaults.color_by, filters: { ...sec.defaults.filters }, log: {},
                  horizon: sec.defaults.horizon ?? null };
  const lastStep = () => state.horizon ?? L - 1;
  sec.groups.forEach(g => g.panels.forEach(p => state.log[p.metric] = !!p.log_y));
  const axisIdx = Object.fromEntries(ax.map((a, i) => [a.key, i]));
  const wrap = el('section'); wrap.id = sec.id; root.appendChild(wrap);
  wrap.appendChild(el('h2', null, esc(sec.title)));
  if (sec.text) wrap.appendChild(el('div', 'md', md(sec.text)));
  if (sec.divergence) {                             // eta_max, with every lr scan's when they differ
    wrap.appendChild(el('div', 'md', md(sec.divergence.summary)));
    if (sec.divergence.table) { const d = el('details', 'md');
      d.innerHTML = '<summary>the lr scans with a diverged run</summary>' + md(sec.divergence.table); wrap.appendChild(d); }
  }
  if (sec.regime_map) {                             // every run's regime: rows are lr scans, columns lrs
    const R = sec.regime_map, C = DATA.regime_colors;
    const tag = c => c.split(' ').map(w => w[0].toUpperCase()).join('');   // e.g. EOS, PS
    const cell = c => c ? `<td title="${esc(c)}" style="color:${C[c]};background:${C[c]}26">${tag(c)}</td>` : '<td></td>';
    const d = el('details', 'md'); d.open = true;
    d.innerHTML = `<summary>regime of every run: one row per lr scan, one column per ${esc(R.lr)}</summary>`
      + '<table class="best"><tr>' + [...R.axes, ...R.lrs].map(h => `<th>${esc(h)}</th>`).join('') + '</tr>'
      + R.rows.map(r => '<tr>' + r.labels.map(l => `<td>${esc(l)}</td>`).join('') + r.cells.map(cell).join('') + '</tr>').join('')
      + '</table><div class="legend">' + Object.entries(C).map(([k, c]) => `<span style="color:${c}">${tag(k)} ${esc(k)}</span>`).join('') + '</div>';
    wrap.appendChild(d);
  }
  wrap.appendChild(noteBox(`${sec.id}::section`, 'comment on this section'));
  const bar = el('div', 'controls'); wrap.appendChild(bar);
  const body = el('div'); wrap.appendChild(body);
  // Each group's frame (heading, text, grid, videos, comment) is built once; a control change
  // redraws only the panel grids, so videos being watched and comments being typed stay put.
  const vids = [], videos = sec.videos || [];
  function videoBlock(i, parent) {
    const v = videos[i], vid = el('video'); Object.assign(vid, { controls: true, loop: true, muted: true, playsInline: true });
    vid.src = v.src; vids[i] = vid; parent.append(vid, el('div', 'd', esc(v.caption)), noteBox(`${sec.id}::video::${i}`, 'comment on this video'));
  }
  const frames = sec.groups.map(g => {
    body.appendChild(el('h3', null, esc(g.title)));
    if (g.text) body.appendChild(el('div', 'md', md(g.text)));
    const grid = el('div', 'grid'); body.appendChild(grid);
    const box = el('div', 'videos'); body.appendChild(box);
    videos.forEach((v, i) => { if (v.under === g.id) videoBlock(i, box); });
    const key = `${sec.id}::group::${g.id}`, old = `${sec.id}::group::${g.title}`;   // keyed by id; move a title-keyed comment
    if (key !== old && NOTES[old] && !NOTES[key]) { NOTES[key] = NOTES[old]; delete NOTES[old]; saveNotes(); }
    body.appendChild(noteBox(key, `comment on ${g.title}`));
    return { g, grid };
  });
  if (videos.some(v => !v.under)) {                 // videos without a group close the section
    const box = el('div', 'videos'); wrap.appendChild(box); box.appendChild(el('h3', null, 'Videos'));
    videos.forEach((v, i) => { if (!v.under) videoBlock(i, box); });
  }
  let charts = [], legendItems = [];

  function runSet() {
    return [`color by ${ax[axisIdx[state.colorBy]].name}`, ...ax.filter(a => a.key !== state.colorBy).map(a =>
      `${a.name} = ${state.filters[a.key] === 'all' ? 'all' : a.labels[state.filters[a.key]]}`),
      ...(state.horizon == null ? [] : [`steps 0–${state.horizon}`])].join(' · ');
  }
  function videoMd(i) {
    const n = NOTES[`${sec.id}::video::${i}`]; if (!n) return [];
    const img = videoFrame(vids[i]);
    return ['#### Video', '', `_${videos[i].caption}_`, '', ...(img ? [`![video frame](${img})`, ''] : []), n, ''];
  }
  // This section's comments as Markdown, with images of the commented panels as they look now.
  function exportMd() {
    const out = [], note = id => NOTES[`${sec.id}::${id}`];
    sec.groups.forEach(g => {
      const lines = [];
      if (note(`group::${g.id}`)) lines.push(note(`group::${g.id}`), '');
      g.panels.forEach(p => { const n = note(`panel::${p.metric}`); if (!n) return;
        const c = charts.find(c => c.metric === p.metric);
        lines.push(`#### ${p.title}`, '');
        if (p.text) lines.push(p.text, '');
        if (c) lines.push(`![${p.title}](${panelImage(c.u, p.title, legendItems)})`, '');
        lines.push(n, ''); });
      videos.forEach((v, i) => { if (v.under === g.id) lines.push(...videoMd(i)); });
      if (lines.length) out.push(`### ${g.title}`, '', ...lines);
    });
    const rest = videos.flatMap((v, i) => v.under ? [] : videoMd(i));
    if (rest.length) out.push('### Videos', '', ...rest);
    if (!note('section') && !out.length) return [];
    return [`## ${sec.title}`, '', `_Run set: ${runSet()}_`, '', ...(note('section') ? [note('section'), ''] : []), ...out];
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

  function label(i) { const r = runs[i], eta = (sec.table[KEYS.lr] || [])[i];
    return [...ax.filter(a => a.key === state.colorBy || state.filters[a.key] === 'all')
             .map(a => (a.key !== state.colorBy ? a.name + '=' : '') + a.labels[r[axisIdx[a.key]]]),
            ...(eta == null ? [] : [`η=${fmt(eta)}`])].join(' · '); }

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
    const y = window.scrollY; body.style.minHeight = body.offsetHeight + 'px';   // keep the page from shrinking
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
    requestAnimationFrame(() => { body.style.minHeight = ''; window.scrollTo(0, y); });   // after uPlot has sized
  }
  controls(); render();
  let t; window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(() =>
    charts.forEach(({ u, el }) => u.setSize({ width: Math.max(el.clientWidth, 200), height: 210 })), 150); });
}

// Best runs. For one metric, each section's best run among those that pass the filters, and how
// many of them reach the threshold. With `sample_complexity`, also n*(d) for each of its metrics:
// per d, the smallest n whose best run reaches the threshold.
function BestRuns(cfg, root) {
  const secs = DATA.sections, titles = {};
  secs.forEach(s => s.groups.forEach(g => g.panels.forEach(p => { if (s.table[p.metric]) titles[p.metric] = p.title; })));
  const show = v => v == null ? '–' : typeof v !== 'number' || Number.isInteger(v) ? String(v)
    : Math.abs(v) < 1e-3 ? v.toExponential(2) : String(+v.toPrecision(4));
  const state = { metric: cfg.metric, below: cfg.better !== 'above', threshold: cfg.threshold,
                  filters: Object.fromEntries(Object.entries(cfg.filters).map(([k, v]) => [k, show(v)])) };
  // The parameters to filter on: the columns that some section sweeps.
  const params = Object.keys(cfg.columns).filter(k => secs.some(s => s.axes.some(a => a.key === k || a.key === k + '_index')));
  const reaches = v => v != null && (state.below ? v <= state.threshold : v >= state.threshold);
  const mark = v => reaches(v) ? `<b class="ok">${show(v)}</b>` : show(v);
  // A section's runs that pass the filters, did not diverge and logged the metric, best first.
  function ranked(s, metric) {
    const y = s.table[metric] || [];
    return y.map((v, i) => i).filter(i => y[i] != null && s.regimes[i] !== 'diverged' &&
        Object.entries(state.filters).every(([k, f]) => f === 'all' || show((s.table[k] || [])[i]) === f))
      .sort((i, j) => state.below ? y[i] - y[j] : y[j] - y[i]);
  }
  const table = (head, rows) => '<table class="best"><tr>' + head.map(h => `<th>${h}</th>`).join('') + '</tr>'
    + rows.map(r => '<tr>' + r.map(c => `<td>${c}</td>`).join('') + '</tr>').join('') + '</table>';

  const wrap = el('section'); wrap.id = 'best-runs'; root.appendChild(wrap);
  wrap.appendChild(el('h2', null, 'Best runs'));
  const bar = el('div', 'controls'), out = el('div'); wrap.append(bar, out);
  function choice(name, options, value, set) {
    const l = el('label', null, esc(name)), s = el('select');
    options.forEach(([v, text]) => s.add(new Option(text, v, false, v === value)));
    s.onchange = () => { set(s.value); render(); }; l.appendChild(s); bar.appendChild(l);
  }
  choice('metric', Object.entries(titles), state.metric, v => state.metric = v);
  choice('better', [['below', 'below the threshold'], ['above', 'above the threshold']],
         state.below ? 'below' : 'above', v => state.below = v === 'below');
  { const l = el('label', null, 'threshold'), t = el('input'); t.type = 'number'; t.step = 'any'; t.value = state.threshold;
    t.oninput = () => { state.threshold = +t.value; render(); }; l.appendChild(t); bar.appendChild(l); }
  params.forEach(k => {
    const values = [...new Set(secs.flatMap(s => s.table[k]))].filter(v => v != null)
      .sort((a, b) => typeof a === 'number' ? a - b : String(a).localeCompare(String(b))).map(show);
    choice(cfg.columns[k], [['all', 'all'], ...values.map(v => [v, v])], state.filters[k] || 'all', v => state.filters[k] = v);
  });
  typeset(bar);

  function render() {
    untypeset(out);
    const cols = Object.entries(cfg.columns);
    if (!(state.metric in cfg.columns)) cols.push([state.metric, titles[state.metric] || state.metric]);
    let html = table(['sweep', ...cols.map(c => esc(c[1])), 'reach the threshold'], secs.map(s => {
      const idx = ranked(s, state.metric), y = s.table[state.metric];
      return [esc(s.title), ...cols.map(([k]) => !idx.length ? '–' : k === state.metric ? mark(y[idx[0]]) : esc(show((s.table[k] || [])[idx[0]]))),
              `${idx.filter(i => reaches(y[i])).length} / ${idx.length}`]; }));
    (cfg.sample_complexity || []).forEach(metric => {
      const best = {};                                   // d -> n -> the best run's value
      secs.forEach(s => ranked(s, metric).forEach(i => { const row = best[s.table[KEYS.d][i]] ??= {}, n = s.table[KEYS.n][i];
        if (!(n in row)) row[n] = s.table[metric][i]; }));
      const ds = Object.keys(best).map(Number).sort((a, b) => a - b);
      const ns = [...new Set(ds.flatMap(d => Object.keys(best[d]).map(Number)))].sort((a, b) => a - b);
      const points = [];                                 // (log d, log n*) where the crossing is inside the grid
      const rows = ds.map(d => {
        const have = ns.filter(n => n in best[d]), k = have.findIndex(n => reaches(best[d][n]));
        let star = k < 0 ? `&gt; ${have[have.length - 1]}` : `&le; ${have[0]}`;
        if (k > 0) { const a = best[d][have[k - 1]], b = best[d][have[k]], t = (a - state.threshold) / (a - b);
          const n = Math.exp(Math.log(have[k - 1]) + t * Math.log(have[k] / have[k - 1]));
          points.push([Math.log(d), Math.log(n)]); star = Math.round(n); }
        return [d, ...ns.map(n => mark(best[d][n])), `<b>${star}</b>`]; });
      let law = 'A fit of $n^\\ast\\propto d^{\\beta}$ needs the crossing inside the grid at two or more $d$.';
      if (points.length > 1) {
        const mean = k => points.reduce((sum, p) => sum + p[k], 0) / points.length, x = mean(0), y = mean(1);
        const beta = points.reduce((sum, p) => sum + (p[0] - x) * (p[1] - y), 0) / points.reduce((sum, p) => sum + (p[0] - x) ** 2, 0);
        law = `$n^\\ast\\approx ${show(Math.exp(y - beta * x))}\\,d^{${beta.toFixed(2)}}$, least squares in log-log over ${points.length} values of $d$.`;
      }
      html += `<h3>${esc(titles[metric] || metric)}: $n^\\ast(d)$</h3><div class="md">` + md('Rows are $d$ and columns $n$. A cell is the best '
        + 'run\'s value at its last step, green where it reaches the threshold. $n^\\ast(d)$ is the smallest $n$ that reaches it, '
        + 'interpolated in $\\log n$ between the two grid values around the crossing. ' + law) + '</div>'
        + table(['$d$', ...ns.map(String), '$n^\\ast(d)$'], rows);
    });
    out.innerHTML = html; typeset(out);
  }
  render();
}

const app = document.getElementById('app');
{ const bar = el('div', 'toolbar'); noteCount = el('span'); const ex = el('button', 'btn', 'Export comments');
  ex.onclick = showExport; bar.append(noteCount, ex); app.appendChild(bar); updateCount(); }
if (DATA.sections.length > 1 || DATA.text) {
  app.appendChild(el('h1', null, esc(DATA.title)));
  if (DATA.text) app.appendChild(el('div', 'md', md(DATA.text)));
  const nav = el('nav'); app.appendChild(nav);
  DATA.sections.forEach(s => { const a = el('a', null, esc(s.title)); a.href = '#' + s.id; nav.appendChild(a); });
  if (DATA.best_runs) { const a = el('a', null, 'Best runs'); a.href = '#best-runs'; nav.appendChild(a); }
}
DATA.sections.forEach(s => Section(s, app));
if (DATA.best_runs) BestRuns(DATA.best_runs, app);
typeset(app);
