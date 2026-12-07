#!/usr/bin/env python
"""Build an interactive dashboard and videos from finished W&B sweeps. Read-only.

A YAML spec says what to show. This tool only READS runs that already exist: sweep and run
listings, and each run's config, logged keys and history. It caches them per run and builds
everything locally. It never starts a sweep, an agent or any training. The one thing it can
write to W&B is --upload, which logs the finished pages and videos to a single run named
sweep-dashboard.

    wandb-ablation-dashboard                         # the project's default spec: pull (cached), build pages + videos
    wandb-ablation-dashboard --spec NAME.yaml        # another spec in the project's spec folder, or any path
    wandb-ablation-dashboard --no-videos             # pages only
    wandb-ablation-dashboard --refresh               # re-download every run
    wandb-ablation-dashboard --list [TEXT]           # list the project's sweeps and groups, then exit
    wandb-ablation-dashboard --project ENT/PROJ      # read another project than the spec's
    wandb-ablation-dashboard --upload                # also log the pages and videos to W&B

The project is the nearest directory at or above the working directory whose pyproject.toml has
a [tool.wandb-ablation-dashboard] table (else the working directory). That table can set
`specs` (the folder --spec NAME looks in), `default` (the spec built without --spec),
`outputs` (default output/) and `cache` (default <outputs>/_dashboard_cache), all relative to
the project.

Output, in <outputs>/<spec name>/:
    dashboard.html               every section, with its videos
    dashboard_<section>.html     one section per page, for W&B's HTML panel
    videos/<name>.mp4            rows = metrics, cols = one sweep axis, frames = another

Every page is self-contained: its data, libraries (uPlot, marked, MathJax) and videos are
inlined. A spec is a list of sections, each reading the runs of one sweep (or group) and showing
an ordered list of blocks: panels (plots of a metric against the step), videos, grids (of each
run's regime or a metric, or of the best run per pair of values), tables (of the best runs),
the divergence threshold and text. A section's control bar is the run set of all its panels: one
axis colors the curves, every other axis is filtered to one value or to "all", and a horizon cuts
the steps. The spec's own `blocks:` follow the sections: tables and grids over all of them.
"""
import argparse, base64, functools, hashlib, importlib.util, json, os, re, tomllib, types, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

TOOL = "wandb-ablation-dashboard"                  # the pyproject.toml table: [tool.wandb-ablation-dashboard]
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

# Pinned by content: a truncated or altered download is never inlined. The full MathJax
# bundle, because an inlined MathJax cannot autoload TeX extensions.
VENDOR = {
    "uplot.js":   ("https://cdn.jsdelivr.net/npm/uplot@1.6.30/dist/uPlot.iife.min.js",
                   "7f29cd14e36d84141ab49c5e0a806d88e4d855596a9bc0e10799bc2c114b4c4f"),
    "uplot.css":  ("https://cdn.jsdelivr.net/npm/uplot@1.6.30/dist/uPlot.min.css",
                   "df630c6a8d6f8eeaff264b50f73ce5b114f646ffd9a0bb74f049b0a00135fa04"),
    "marked.js":  ("https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js",
                   "15fabce5b65898b32b03f5ed25e9f891a729ad4c0d6d877110a7744aa847a894"),
    "mathjax.js": ("https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg-full.js",
                   "a4354ff94fd868aea0cc6eaaa79a57fda0588646fc46ee3700a349ee0a11cbe6"),
}
# Pages keep, for each curve, the min and max of each of BUCKETS step ranges, each at the
# step where it occurs (plus the first and last steps and the edges of non-finite stretches).
# A spec's `buckets` overrides it.
BUCKETS = 64
TERMINAL = {"finished", "crashed", "failed", "killed"}
# The regime of a run with none (no `regimes:` color, or no hooks.regime) in videos.
NO_REGIME_COLOR = "#5aa9e6"


# ----------------------------------------------------------------------------- project and spec

def project_settings(start):
    """-> (project root, settings): the nearest directory at or above `start` whose pyproject.toml
    has a [tool.wandb-ablation-dashboard] table, and that table; (start, {}) when none does."""
    d = os.path.abspath(start)
    while True:
        path = os.path.join(d, "pyproject.toml")
        if os.path.exists(path):
            with open(path, "rb") as f:
                table = tomllib.load(f).get("tool", {}).get(TOOL)
            if table is not None:
                return d, table
        if os.path.dirname(d) == d:
            return os.path.abspath(start), {}
        d = os.path.dirname(d)


def find_spec(name, root, settings):
    """A spec path: `name` itself when it exists (relative to the working directory), else
    `name` in the project's spec folder."""
    if os.path.exists(name):
        return os.path.abspath(name)
    folder = os.path.join(root, settings.get("specs", "."))
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        found = sorted(f for f in os.listdir(folder) if f.endswith((".yaml", ".yml"))) if os.path.isdir(folder) else []
        raise SystemExit(f"no spec {name!r} here or in {os.path.relpath(folder)}/; specs there: {found}")
    return path


def deep_merge(base, over):
    """`over` merged into a copy of `base`: mappings key by key, anything else replaced."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_spec(path, seen=()):
    """The spec at `path`, merged over the file its `extends:` names (relative to it, followed
    recursively). Paths inside a file (`hooks`, `metric_docs.path`) are relative to that file."""
    path = os.path.abspath(path)
    if path in seen:
        raise SystemExit(f"{path}: `extends` loops back to itself")
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}
    here = os.path.dirname(path)
    if isinstance(spec.get("hooks"), str):
        spec["hooks"] = os.path.join(here, spec["hooks"])
    if isinstance(spec.get("metric_docs"), dict) and spec["metric_docs"].get("path"):
        spec["metric_docs"] = {**spec["metric_docs"], "path": os.path.join(here, spec["metric_docs"]["path"])}
    parent = spec.pop("extends", None)
    if parent:
        base = load_spec(os.path.join(here, parent), seen + (path,))
        merged = deep_merge(base, spec)
        # A panel group replaces a shared one of the same name whole: merging two groups key by key
        # would mix their panels and text.
        if isinstance(base.get("panels"), dict) and isinstance(spec.get("panels"), dict):
            merged["panels"] = {**base["panels"], **spec["panels"]}
        spec = merged
    return spec


def load_hooks(path):
    """The spec's `hooks:` Python file as a module, or an empty namespace without one. It may define
    METRICS (metric keys to pull for every run), regime(run) (a run's regime label, from its
    "curves" and "config"; "diverged" leaves the run out of y ranges and best runs) and
    format_value(key, value) (a run-config value as the best-runs table shows it)."""
    if not path:
        return types.SimpleNamespace()
    loader = importlib.util.spec_from_file_location("wandb_ablation_dashboard_hooks", path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------- W&B

def project_path(arg, spec):
    """ENTITY, PROJECT from --project (ENTITY/PROJECT or PROJECT), else the spec's wandb: block."""
    w = spec.get("wandb") or {}
    entity, project = w.get("entity"), w.get("project")
    if arg:
        entity, project = arg.split("/", 1) if "/" in arg else (entity, arg)
    if not (entity and project):
        raise SystemExit("no W&B project: set the spec's wandb: {entity, project} or --project ENTITY/PROJECT")
    return entity, project


def project_sweeps(api, entity, project):
    """-> {sweep id: Sweep} for the project, or a clear error when the project does not exist."""
    try:
        return {s.id: s for s in api.project(project, entity=entity).sweeps()}
    except ValueError as e:
        raise SystemExit(f"W&B project {entity}/{project}: {e} (set --project or the spec's wandb: block)")


def sweep_index(api, entity, project, filters=None):
    """-> {sweep id or None: {runs, groups: {group: runs}, latest}} from one lightweight pass
    over the matching runs; None collects the runs that belong to no sweep."""
    out = {}
    for r in api.runs(f"{entity}/{project}", filters=filters or {}, per_page=1000, include_sweeps=False):
        e = out.setdefault(r.sweep_name, {"runs": 0, "groups": {}, "latest": ""})
        e["runs"] += 1
        e["groups"][r.group] = e["groups"].get(r.group, 0) + 1
        e["latest"] = max(e["latest"], r.created_at or "")
    return out


def list_sweeps(api, entity, project, text):
    """Print the project's sweeps, and its runs outside any sweep, with state, runs and groups."""
    sweeps = project_sweeps(api, entity, project)
    index = sweep_index(api, entity, project)
    rows = []
    for i in set(index) | set(sweeps):
        e = index.get(i, {"runs": 0, "groups": {}, "latest": ""})
        s = sweeps.get(i)
        name = s.name if s else ("(no sweep)" if i is None else "(deleted sweep)")
        groups = ", ".join(f"{g or '(no group)'} ({n})"
                           for g, n in sorted(e["groups"].items(), key=lambda gn: -gn[1]))
        row = [name, i or "-", s.state if s else "-", str(e["runs"]),
               e["latest"][:16].replace("T", " "), groups]
        if text.lower() in " ".join(row).lower():
            rows.append(row)
    rows.sort(key=lambda r: r[4], reverse=True)
    header = ["sweep", "id", "state", "runs", "newest run", "groups (runs)"]
    widths = [max(len(r[c]) for r in rows + [header]) for c in range(5)]
    for r in [header] + rows:
        print("  ".join(r[c].ljust(widths[c]) for c in range(5)) + "  " + r[5])
    print(f"{len(rows)} rows in {entity}/{project}" + (f" matching {text!r}" if text else ""))


def resolve_sweeps(api, entity, project, source):
    """The sweeps behind a section or video: its `sweep` (a name or an id), its `group`
    (every sweep with runs in that W&B group), or both. Several matches use the sweep with
    the newest run, unless the spec says `sweeps: all`."""
    want, group = source.get("sweep"), source.get("group")
    label = " and ".join(f"{k} {source[k]!r}" for k in ("sweep", "group") if source.get(k))
    sweeps = project_sweeps(api, entity, project)
    index = sweep_index(api, entity, project, {"group": group}) if group else {}
    ids = [i for i in index if i in sweeps] if group else list(sweeps)
    if want:
        ids = [i for i in ids if i == want] or [i for i in ids if sweeps[i].name == want]
    if not ids:
        raise SystemExit(f"no sweep matches {label} in {entity}/{project}; see --list")
    if len(ids) > 1 and source.get("sweeps", "latest") != "all":
        if not index:
            index = sweep_index(api, entity, project, {"sweep": {"$in": ids}})
        ids.sort(key=lambda i: index.get(i, {}).get("latest", ""))
        print(f"{label}: {len(ids)} sweeps match ({', '.join(ids)}); using {ids[-1]}, the one "
              f"with the newest run. Set `sweeps: all` to combine them.", flush=True)
        ids = ids[-1:]
    if group and index.get(None):
        print(f"group {group!r}: skipping {index[None]['runs']} runs that belong to no sweep", flush=True)
    return [sweeps[i] for i in ids]


def resolve(key, logged, aliases):
    """The W&B key a run logged `key` under: the key itself, else its alias, else for an
    indexed key such as layer/grad_norm2 the alias of its stem plus the index."""
    if key in logged:
        return key
    if aliases.get(key) in logged:
        return aliases[key]
    m = re.fullmatch(r"(.*?)(\d+)", key)
    if m and m.group(1) in aliases and aliases[m.group(1)] + m.group(2) in logged:
        return aliases[m.group(1)] + m.group(2)
    return None


def fetch_run(run, axes, metrics, aliases, cache_dir, refresh):
    """-> {id, name, state, created, axes, curves}, cached as one .npz per run.

    Each metric is read under whichever name `resolve` finds the run logged. The cache is
    reused only while the run's state is unchanged and terminal, it has every axis, and every
    metric still resolves to the same W&B key; so an unfinished run, or an edited alias, is
    fetched again.
    """
    path = os.path.join(cache_dir, f"{run.id}.npz")
    if os.path.exists(path) and not refresh:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        logged, cached = set(meta.get("logged", [])), meta.get("resolved", {})
        if (meta.get("state") == run.state and run.state in TERMINAL
                and all(a in meta["axes"] for a in axes)
                and all(k in cached and cached[k] == resolve(k, logged, aliases) for k in metrics)):
            return {**meta, "curves": {k: z[f"m_{i}"] for i, k in enumerate(meta["metrics"]) if k in metrics}}

    logged = set(run.summary.keys())
    resolved = {k: resolve(k, logged, aliases) for k in metrics}
    keys = sorted({v for v in resolved.values() if v})
    rows = run.history(keys=keys, samples=100_000, pandas=False) if keys else []
    if len(rows) >= 100_000:
        print(f"warning: run {run.name}: history was sampled to {len(rows)} rows", flush=True)
    steps = 1 + max([r.get("_step", 0) for r in rows], default=-1)
    curves = {}
    for k, key in resolved.items():
        if key is None:
            continue
        y = np.full(steps, np.nan, dtype=np.float32)
        for r in rows:
            v = r.get(key)
            if v is not None:
                y[r["_step"]] = float(v)          # W&B hands back "NaN" / "Infinity" as strings
        curves[k] = y
    meta = {"id": run.id, "name": run.name, "state": run.state, "created": run.created_at,
            "axes": {a: run.config.get(a) for a in axes}, "metrics": list(curves),
            "resolved": resolved, "logged": sorted(logged)}
    np.savez(path, meta=json.dumps(meta), **{f"m_{i}": curves[k] for i, k in enumerate(meta["metrics"])})
    return {**meta, "curves": curves}


def pull(api, entity, project, source, metrics, aliases, cache_root, refresh, workers, hooks, derived):
    """-> (axes, runs) for one source: the union of its sweeps' axes, and one run per point
    (when sweeps are combined, the newest run of a point wins). Each run gets its regime from
    hooks.regime and the spec's `derived` curves."""
    sweeps = resolve_sweeps(api, entity, project, source)
    axes = {}
    for s in sweeps:
        for k, v in s.config["parameters"].items():
            if "values" in v:
                axes.setdefault(k, [])
                axes[k] += [x for x in v["values"] if x not in axes[k]]
    runs = []
    for s in sweeps:
        filters = {"sweep": s.id}
        if source.get("group"):
            filters = {"$and": [filters, {"group": source["group"]}]}
        listed = list(api.runs(f"{entity}/{project}", filters=filters, per_page=1000, include_sweeps=False))
        cache_dir = os.path.join(cache_root, s.id)
        os.makedirs(cache_dir, exist_ok=True)
        with ThreadPoolExecutor(workers) as pool:
            runs += pool.map(lambda r: {**fetch_run(r, axes, metrics, aliases, cache_dir, refresh),
                                        "config": dict(r.config)}, listed)
    newest = {}
    for r in runs:
        point = tuple(value_index(axes[k], r["axes"].get(k)) for k in axes)
        if point not in newest or (r.get("created") or "") > (newest[point].get("created") or ""):
            newest[point] = r
    if len(newest) < len(runs):
        print(f"{source_label(source)}: {len(runs) - len(newest)} runs repeat a point; kept the newest", flush=True)
    runs = list(newest.values())
    regime = getattr(hooks, "regime", None)
    for r in runs:
        r["regime"] = regime(r) if regime else None
        for key, d in derived.items():
            if d["metric"] in r["curves"] and r["config"].get(d["times"]) is not None:
                r["curves"][key] = r["curves"][d["metric"]] * np.float32(r["config"][d["times"]])
    print(f"{source_label(source)}: {len(runs)} runs from {', '.join(s.id for s in sweeps)}, "
          f"axes {list(axes)}", flush=True)
    return axes, runs


# ----------------------------------------------------------------------------- spec

# What a spec, a section and each type of block may say. A block is a one-key mapping
# {type: settings}, or the bare type when it needs no settings (`- divergence`).
SPEC_KEYS = {"title", "text", "wandb", "axes", "panels", "defaults", "sections", "blocks", "aliases",
             "derived", "metric_docs", "hooks", "regimes", "run_label", "notes_key", "buckets"}
SECTION_KEYS = {"id", "title", "text", "runs", "controls", "blocks"}
RUNS_KEYS = {"sweep", "group", "sweeps"}
CONTROLS_KEYS = {"color_by", "filters", "horizon"}
BLOCK_KEYS = {
    "text":       set(),                       # its setting is the Markdown itself
    "panels":     {"id", "title", "text", "preamble", "panels"},
    "video":      {"name", "title", "rows", "cols", "time", "fixed", "horizon"},
    "grid":       {"title", "value", "rows", "cols", "fixed", "better", "threshold", "filters", "crossing", "fit"},
    "table":      {"title", "metric", "better", "threshold", "filters", "columns", "limit"},
    "divergence": {"axis", "lr", "sharpness0"},
}
PAGE_BLOCKS = ("text", "table", "grid")        # what the spec's own `blocks:`, after the sections, can hold
# The keys of the format before blocks, and what took their place.
MOVED_SPEC = {
    "groups": "`panels:`, a library of named panel groups that a section's `panels` blocks name",
    "videos": "a `video` block in the section that shows it",
    "best_runs": "a `table` block in the spec's own `blocks:`; its `sample_complexity` is a `grid` block there "
                 "with value: {best: METRIC}, rows: <d key>, cols: <n key>, crossing: true and fit: power",
    "best_run_columns": "`defaults: {table: {columns: ...}}`",
    "keys": "settings of the blocks that read them: `divergence: {axis, lr, sharpness0}`, a `grid`'s rows "
            "and cols, and `run_label:` for the learning rate in hovers and video cells",
}
MOVED_SECTION = {
    **{k: f"`runs: {{{k}: ...}}`" for k in ("sweep", "group", "sweeps")},
    **{k: f"`controls: {{{k}: ...}}`" for k in ("color_by", "filters", "horizon")},
    "groups": "`blocks:`, with a `- panels: NAME` (or `- panels: {title, panels}`) block per group",
    "regime_map": "a block `- grid: {value: regime, cols: <the learning-rate axis>}`",
}


def slug(text):
    return re.sub(r"[^A-Za-z0-9._=-]+", "-", str(text)).strip("-")


def source_key(runs):
    """A section's `runs:` as a key: sections with the same key share one pull."""
    return (runs.get("sweep"), runs.get("group"), runs.get("sweeps", "latest"))


def source_label(runs):
    return runs.get("sweep") or runs.get("group") or "?"


def group_id(group):
    """A panel group's id: its `id:`, else its title in lower case; `title` is only the label."""
    return slug(group.get("id") or group["title"]).lower()


def video_name(sid, video):
    """A video block's `name`, else one built from its section's id and its fields."""
    base = lambda k: k.split("/")[-1].split(".")[-1]
    return slug(video.get("name") or (
        f"{sid}_{'-'.join(base(m) for m in video['rows'])}_by_{base(video['cols'])}"
        f"_per_{base(video['time'])}" + "".join(f"_{base(k)}{v}" for k, v in (video.get("fixed") or {}).items())))


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_keys(where, item, allowed, moved=None):
    """Fail on a value that is not a mapping, on a key of the format before blocks (naming what
    replaced it), and on an unknown key."""
    if not isinstance(item, dict):
        raise SystemExit(f"{where}: must be a mapping, got {item!r}")
    for k in item:
        if moved and k in moved:
            raise SystemExit(f"{where}: `{k}` is now {moved[k]}")
    unknown = sorted(set(item) - set(allowed))
    if unknown:
        raise SystemExit(f"{where}: unknown keys {unknown}; known: {sorted(allowed)}")


def panel_group(where, value, library):
    """A `panels` block's group: a name in the spec's `panels:` library, or the group itself."""
    if isinstance(value, str):
        if value not in library:
            raise SystemExit(f"{where}: no panel group {value!r} in `panels:`; there are {sorted(library)}")
        return library[value]
    check_keys(where, value, BLOCK_KEYS["panels"])
    if not value.get("panels") or not (value.get("id") or value.get("title")):
        raise SystemExit(f"{where}: a panel group needs `panels` and an `id` or a `title`")
    return {"title": value.get("id"), **value, "id": group_id(value)}


def check_ranking(where, block):
    """`better` and `threshold`, shared by tables and grids."""
    if block.get("better", "below") not in ("below", "above"):
        raise SystemExit(f"{where}: better is below or above, got {block['better']!r}")
    if block.get("threshold") is not None and not is_number(block["threshold"]):
        raise SystemExit(f"{where}: threshold must be a number, got {block['threshold']!r}")
    if not isinstance(block.get("filters") or {}, dict):
        raise SystemExit(f"{where}: filters is {{key: value}}, got {block['filters']!r}")


def check_block(where, b):
    """What a block needs whatever runs it reads; check_spec checks it against its sweeps."""
    need = lambda *keys: [k for k in keys if b.get(k) in (None, "", [], {})]
    kind = b["type"]
    if kind == "video" and need("rows", "cols", "time"):
        raise SystemExit(f"{where}: a video needs rows (metrics, or a panel group's name), cols and time; "
                         f"it has no {need('rows', 'cols', 'time')}")
    if kind == "divergence" and need("axis", "lr", "sharpness0"):
        raise SystemExit(f"{where}: needs axis (the learning-rate axis), lr (the run-config key of eta) and "
                         f"sharpness0 (of lambda_0), here or in `defaults: {{divergence: ...}}`; "
                         f"it has no {need('axis', 'lr', 'sharpness0')}")
    if kind == "table":
        if need("metric", "threshold"):
            raise SystemExit(f"{where}: a table ranks runs by `metric` against `threshold`; it has no "
                             f"{need('metric', 'threshold')}")
        if b.get("limit") is not None and (not isinstance(b["limit"], int) or isinstance(b["limit"], bool) or b["limit"] < 1):
            raise SystemExit(f"{where}: limit must be a positive whole number, got {b['limit']!r}")
        check_ranking(where, b)
    if kind == "grid":
        check_ranking(where, b)
        value = b.get("value", "regime")
        if isinstance(value, dict):
            check_keys(f"{where}: value", value, {"best"})
            if not isinstance(value.get("best"), str) or not isinstance(b.get("rows"), str) or not isinstance(b.get("cols"), str):
                raise SystemExit(f"{where}: a grid of value: {{best: METRIC}} needs the metric and rows and cols, "
                                 f"each one run-config key")
            if b.get("fixed"):
                raise SystemExit(f"{where}: a best-run grid narrows its runs with `filters`, not `fixed`")
            if (b.get("crossing") or b.get("fit")) and b.get("threshold") is None:
                raise SystemExit(f"{where}: crossing and fit need a threshold")
            if b.get("fit") not in (None, False, "power"):
                raise SystemExit(f"{where}: fit is `power` (a least-squares fit of the crossing, cols* = C rows^beta), "
                                 f"got {b['fit']!r}")
            if b.get("fit") and not b.get("crossing"):
                raise SystemExit(f"{where}: fit: power fits the crossing, so it needs crossing: true")
        elif isinstance(value, str):
            if not isinstance(b.get("cols"), str):
                raise SystemExit(f"{where}: a grid of one run per cell needs cols, one axis")
            if b.get("filters") or b.get("crossing") or b.get("fit"):
                raise SystemExit(f"{where}: filters, crossing and fit belong to a grid of value: {{best: METRIC}}; "
                                 f"a grid of one run per cell pins the other axes with `fixed`")
        else:
            raise SystemExit(f"{where}: value is regime, a metric, or {{best: METRIC}}; got {value!r}")


def parse_block(where, item, spec, library, page):
    """One block as {type, ...settings}: a panel group resolved from the library, a video's `rows`
    named by a panel group expanded to its metrics, and the spec's `defaults` for the block's
    type under its own settings."""
    if isinstance(item, str):
        kind, settings = item, None
    elif isinstance(item, dict) and len(item) == 1:
        (kind, settings), = item.items()
    else:
        raise SystemExit(f"{where}: a block is one {{type: settings}} mapping, or a bare type; got {item!r}")
    if kind not in BLOCK_KEYS:
        raise SystemExit(f"{where}: no block type {kind!r}; the types are {sorted(BLOCK_KEYS)}")
    if page and kind not in PAGE_BLOCKS:
        raise SystemExit(f"{where}: a {kind} block reads one section's runs, so it goes in that section; "
                         f"the spec's own `blocks:` take {list(PAGE_BLOCKS)}")
    where = f"{where} ({kind})"
    if kind == "text":
        if not isinstance(settings, str):
            raise SystemExit(f"{where}: its setting is Markdown text, got {settings!r}")
        return {"type": "text", "text": settings}
    if kind == "panels":
        return {"type": "panels", **panel_group(where, settings, library)}
    if settings is not None and not isinstance(settings, dict):
        raise SystemExit(f"{where}: its settings are a mapping, got {settings!r}")
    settings = {**((spec.get("defaults") or {}).get(kind) or {}), **(settings or {})}
    check_keys(where, settings, BLOCK_KEYS[kind])
    if kind == "video" and isinstance(settings.get("rows"), str):
        settings["rows"] = [p["metric"] for p in panel_group(where, settings["rows"], library)["panels"]]
    block = {"type": kind, **settings}
    if isinstance(block.get("threshold"), str):  # YAML reads 1e-10 (no decimal point) as a string
        try:
            block["threshold"] = float(block["threshold"])
        except ValueError:
            pass
    check_block(where, block)
    if page and kind == "grid" and not isinstance(block.get("value"), dict):
        raise SystemExit(f"{where}: a grid over every section ranks runs, value: {{best: METRIC}}; a grid of "
                         f"one run per cell reads one section's runs, so it goes in that section")
    return block


def normalize_spec(spec):
    """The spec as the build reads it: `panels:` as {name: group, with its id}, each section with
    `runs`, `controls`, an `id` and its blocks parsed, and the spec's own `blocks` parsed. A key of
    the format before blocks fails with what replaced it."""
    check_keys("the spec", spec, SPEC_KEYS, MOVED_SPEC)
    library = {}
    for name, group in (spec.get("panels") or {}).items():
        check_keys(f"panels: {name}", group, BLOCK_KEYS["panels"])
        if not group.get("panels"):
            raise SystemExit(f"panels: {name}: needs a list of panels")
        library[name] = {"title": name, **group, "id": slug(group.get("id") or name).lower()}
    check_keys("defaults", spec.get("defaults") or {}, {"video", "grid", "table", "divergence"})
    if not isinstance(spec.get("run_label") or {}, dict):
        raise SystemExit(f"run_label is {{name: run-config key}}, got {spec['run_label']!r}")
    sections = []
    for i, sec in enumerate(spec.get("sections") or []):
        where = f"section {i + 1}"
        check_keys(where, sec, SECTION_KEYS, MOVED_SECTION)
        runs, controls = sec.get("runs") or {}, sec.get("controls") or {}
        check_keys(f"{where}: runs", runs, RUNS_KEYS)
        check_keys(f"{where}: controls", controls, CONTROLS_KEYS)
        if not (runs.get("sweep") or runs.get("group")):
            raise SystemExit(f"{where}: `runs:` needs a `sweep` (a W&B sweep name or id) or a `group`")
        sid = slug(sec.get("id") or source_label(runs))
        blocks = [parse_block(f"section {sid!r}, block {j + 1}", b, spec, library, False)
                  for j, b in enumerate(sec.get("blocks") or [])]
        for b in blocks:
            if b["type"] == "video":
                b["name"] = video_name(sid, b)
        sections.append({**sec, "id": sid, "runs": runs, "controls": controls, "blocks": blocks})
    if not sections:
        raise SystemExit("the spec has no sections")
    blocks = [parse_block(f"blocks: {j + 1}", b, spec, library, True) for j, b in enumerate(spec.get("blocks") or [])]
    return {**spec, "panels": library, "sections": sections, "blocks": blocks}


def value_index(values, v):
    """Index of v among an axis's values: exact for None and strings, nearest for numbers."""
    if v is None or isinstance(v, (str, bool)):
        return values.index(v) if v in values else None
    nums = [(i, float(x)) for i, x in enumerate(values)
            if isinstance(x, (int, float)) and not isinstance(x, bool)]
    if not nums:
        return None
    i, x = min(nums, key=lambda ix: abs(ix[1] - float(v)))
    return i if abs(x - float(v)) <= 1e-6 * max(1.0, abs(float(v))) else None


def axis_meta(spec, key, values):
    """Display information for one axis. Numeric axes are sorted ascending, so dropdowns,
    legends, color ramps and series read low to high. The spec's `labels` is a list (one per
    value, in the sweep's order) or a {value: label} map; unlabeled values show as they are,
    times the axis's `scale` when it has one. Filters and `fixed` still name the sweep's values."""
    a = (spec.get("axes") or {}).get(key, {})
    labels, fmt, scale = a.get("labels"), a.get("format"), a.get("scale", 1)
    show = lambda v: (str(v) if isinstance(v, bool) or not isinstance(v, (int, float))
                      else fmt.format(v * scale) if fmt else str(v * scale))
    if isinstance(labels, dict):
        shown = [str(labels[v]) if v in labels else show(v) for v in values]
    elif isinstance(labels, list):
        if len(labels) != len(values):
            print(f"warning: axis {key} has {len(labels)} labels for {len(values)} values; "
                  f"unlabeled values show as they are", flush=True)
        shown = [str(labels[i]) if i < len(labels) else show(v) for i, v in enumerate(values)]
    else:
        shown = [show(v) for v in values]
    pairs = list(zip(values, shown))
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        pairs.sort(key=lambda p: p[0])
    return {"key": key, "name": a.get("name", key),
            "values": [p[0] for p in pairs], "labels": [p[1] for p in pairs]}


def check_horizon(where, item):
    """A section's or video's `horizon`, the last step shown, is a positive integer or null."""
    h = item.get("horizon")
    if h is not None and (isinstance(h, bool) or not isinstance(h, int) or h < 1):
        raise SystemExit(f"{where}: horizon must be a positive whole number of steps (or null for all); got {h!r}")


def check_spec(spec, pulled):
    """Fail before rendering anything when a block does not fit the sweeps its section reads."""
    def is_axis(where, axes, key):
        if key not in axes:
            raise SystemExit(f"{where}: {key!r} is not an axis of its sweeps; axes: {list(axes)}")

    def on_axis(where, axes, key, value):
        is_axis(where, axes, key)
        meta = axis_meta(spec, key, axes[key])
        if value_index(meta["values"], value) is None:
            raise SystemExit(f"{where}: {key} = {value!r} is not one of {meta['values']}")

    ids = [s["id"] for s in spec["sections"]]
    if len(set(ids)) < len(ids):
        raise SystemExit(f"sections need distinct ids (set `id:`); got {ids}")
    names = []
    for sec in spec["sections"]:
        where = f"section {sec['id']!r}"
        axes, _ = pulled[source_key(sec["runs"])]
        controls = sec["controls"]
        check_horizon(f"{where}: controls", controls)
        groups = [b for b in sec["blocks"] if b["type"] == "panels"]
        if groups:                                # the control bar is the run set of its panels
            color_by = controls.get("color_by")
            if color_by not in axes:
                raise SystemExit(f"{where}: controls.color_by {color_by!r} is not an axis; axes: {list(axes)}")
            for k, v in (controls.get("filters") or {}).items():
                if k == color_by:
                    raise SystemExit(f"{where}: {k} is both color_by and a filter")
                if v != "all":
                    on_axis(f"{where}: controls.filters", axes, k, v)
                else:
                    is_axis(f"{where}: controls.filters", axes, k)
        gids = [g["id"] for g in groups]
        if len(set(gids)) < len(gids):
            raise SystemExit(f"{where}: panel groups need distinct ids (set `id:`); got {gids}")
        for j, b in enumerate(sec["blocks"]):
            w = f"{where}, block {j + 1} ({b['type']})"
            if b["type"] == "video":
                w = f"{where}, video {b['name']!r}"
                check_horizon(w, b)
                for k in (b["cols"], b["time"]):
                    is_axis(w, axes, k)
                if b["cols"] == b["time"]:
                    raise SystemExit(f"{w}: cols and time must be different axes")
                for k, x in (b.get("fixed") or {}).items():
                    on_axis(w, axes, k, x)
                loose = set(axes) - {b["cols"], b["time"]} - set(b.get("fixed") or {})
                if loose:
                    raise SystemExit(f"{w}: pin {sorted(loose)} in fixed, or several runs share each frame")
                names.append(b["name"])
            elif b["type"] == "divergence":
                is_axis(w, axes, b["axis"])
            elif b["type"] == "grid" and not isinstance(b.get("value"), dict):
                is_axis(w, axes, b["cols"])
                rows = [b["rows"]] if isinstance(b.get("rows"), str) else list(b.get("rows") or [])
                for k in rows:
                    is_axis(w, axes, k)
                for k, x in (b.get("fixed") or {}).items():
                    on_axis(w, axes, k, x)
                if len({b["cols"], *rows, *(b.get("fixed") or {})}) < 1 + len(rows) + len(b.get("fixed") or {}):
                    raise SystemExit(f"{w}: an axis is in more than one of rows, cols and fixed")
                loose = set(axes) - {b["cols"], *(b.get("fixed") or {})} - set(rows) if rows else set()
                if loose:
                    raise SystemExit(f"{w}: add {sorted(loose)} to rows or pin them in fixed, or several runs "
                                     f"share each cell")
    if len(set(names)) < len(names):
        raise SystemExit(f"videos need distinct names (set `name:`); got {names}")
    described = described_metrics(spec)
    undescribed = {(g["id"], p["metric"]) for s in spec["sections"] for g in s["blocks"]
                   if g["type"] == "panels" and g.get("preamble") for p in g["panels"] if p["metric"] not in described}
    docs = spec.get("metric_docs") or {}
    source = (f"{os.path.relpath(docs['path'])} \"{docs.get('section', 'Metrics')}\"" if docs.get("path")
              else "the spec (it sets no metric_docs)")
    for gid, metric in sorted(undescribed):
        print(f"warning: panel group {gid!r}: {source} has no description of "
              f"{metric!r}, so its preamble leaves it out", flush=True)


# ----------------------------------------------------------------------------- pages

def decimate(y, buckets=BUCKETS, split=None):
    """-> (steps, values) with every kept point at its own step.

    A curve no longer than 2 * buckets is kept whole. Otherwise this keeps its first and last
    steps, the min and max of each of `buckets` step ranges, and both sides of every switch
    between finite and non-finite values; non-finite points are kept as NaN, which the page
    draws as a gap. With `split` (a section's horizon), steps 0 to split and the steps after it
    are each reduced on their own, so the default view gets every bucket.
    """
    if split is not None and 0 < split + 1 < len(y):
        head, tail = decimate(y[:split + 1], buckets), decimate(y[split + 1:], buckets)
        return np.concatenate([head[0], tail[0] + split + 1]), np.concatenate([head[1], tail[1]])
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(y)
    n = len(y)
    if n <= 2 * buckets:
        keep = np.arange(n)
    else:
        keep = {0, n - 1}
        edges = np.linspace(0, n, buckets + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            if finite[a:b].any():
                seg = np.where(finite[a:b], y[a:b], np.nan)
                keep |= {a + int(np.nanargmin(seg)), a + int(np.nanargmax(seg))}
        switch = np.flatnonzero(np.diff(finite.astype(np.int8)))
        keep |= set(switch.tolist()) | set((switch + 1).tolist())
        keep = np.asarray(sorted(keep))
    return keep, np.where(finite[keep], y[keep], np.nan).astype(np.float32)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


@functools.lru_cache
def doc_metrics(path, section):
    """{metric key: description}, verbatim from the "## <section>" section of a Markdown file:
    every "- **`name`**: description" bullet, keyed with the prefix of the "### `prefix/`" heading
    above it, or none before the first heading. Bullets under other headings are left out."""
    out, prefix, inside = {}, "", False
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("## "):
                inside, prefix = line.strip() == f"## {section}", ""
            elif inside and line.startswith("### "):
                m = re.fullmatch(r"### `([^`]+/)`\s*", line)
                prefix = m.group(1) if m else None
            elif inside and prefix is not None:
                m = re.match(r"- \*\*`([^`]+)`\*\*: (.*)", line)
                if m:
                    out[prefix + m.group(1)] = m.group(2)
    return out


def described_metrics(spec):
    """{metric key: description}: the spec's metric_docs: {path, section}, and its `derived`
    curves' own descriptions."""
    docs = spec.get("metric_docs") or {}
    found = doc_metrics(docs["path"], docs.get("section", "Metrics")) if docs.get("path") else {}
    return {**found, **{key: d.get("description", "") for key, d in (spec.get("derived") or {}).items()}}


def group_text(spec, group):
    """A panel group's text, then, with `preamble: true`, each panel's title and metric with the
    metric_docs description of it."""
    text = group.get("text", "")
    if group.get("preamble"):
        described = described_metrics(spec)
        items = [f"- **{p.get('title', p['metric'])}** (`{p['metric']}`): {described[p['metric']]}"
                 for p in group["panels"] if p["metric"] in described]
        text = "\n\n".join(t for t in (text, "\n".join(items)) if t)
    return text


def table_value(run, key, scale=1, hooks=None):
    """A run's entry in the best-runs table: a metric at its last step (None unless finite), its
    regime, or its config value as hooks.format_value writes it, times its axis's `scale` when
    that leaves a number."""
    if key in run["curves"]:
        y = run["curves"][key]
        return float(y[-1]) if len(y) and np.isfinite(y[-1]) else None
    if key == "regime":
        return run.get("regime")
    value = run["config"].get(key)
    if getattr(hooks, "format_value", None):
        value = hooks.format_value(key, value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value * scale
    return value


def lr_scans(spec, axis, axes, runs):
    """-> (metas of every axis but `axis`, {index on each of them: runs}). The runs that differ
    only in `axis`, the learning rate, form one lr scan."""
    metas = [axis_meta(spec, k, v) for k, v in axes.items() if k != axis]
    scans = {}
    for r in runs:
        ix = tuple(value_index(m["values"], r["axes"].get(m["key"])) for m in metas)
        if None not in ix:
            scans.setdefault(ix, []).append(r)
    return metas, scans


def divergence(scan, lr, sharpness0):
    """-> (eta_max, eta_max * lambda_0, the largest eta * lambda_0 in the scan) for one lr scan.
    eta_max is the smallest learning rate whose run diverged, None (twice) when no run did;
    eta and lambda_0 are each run's config values under the keys `lr` and `sharpness0`."""
    usable = [r for r in scan if r["config"].get(lr) is not None
              and r["config"].get(sharpness0) is not None]
    times_lambda0 = lambda r: r["config"][lr] * r["config"][sharpness0]
    largest = max(map(times_lambda0, usable), default=None)
    diverged = [r for r in usable if r.get("regime") == "diverged"]
    if not diverged:
        return None, None, largest
    first = min(diverged, key=lambda r: r["config"][lr])
    return first["config"][lr], times_lambda0(first), largest


def divergence_text(spec, block, axes, runs):
    """A `divergence` block's threshold as Markdown: {summary, table}, or None when no lr scan
    has a trained run. The block names the learning-rate axis (`axis`) and the run-config keys of
    eta (`lr`) and lambda_0 (`sharpness0`). The table lists the scans in which a run diverged,
    with each one's eta_max; it is empty when none did."""
    lr, sharpness0 = block["lr"], block["sharpness0"]
    metas, scans = lr_scans(spec, block["axis"], axes, runs)
    lambda0 = lambda scan: next((r["config"][sharpness0] for r in scan
                                 if r["config"].get(sharpness0) is not None), None)
    rows = [([m["labels"][i] for m, i in zip(metas, ix)], lambda0(scan), *divergence(scan, lr, sharpness0))
            for ix, scan in sorted(scans.items())]
    rows = [row for row in rows if row[4] is not None]
    if not rows:
        return None
    diverged = [row for row in rows if row[3] is not None]
    reached = [row[4] for row in rows if row[3] is None]
    span = lambda xs: f"={min(xs):.3g}" if f"{min(xs):.3g}" == f"{max(xs):.3g}" else f"={min(xs):.3g}\\text{{ to }}{max(xs):.3g}"
    summary = (r"**Divergence threshold** $\eta_{\max}$, the smallest learning rate of an lr scan "
               r"(the runs that differ only in $\eta$) whose run diverged, with $\lambda_0$ the sharpness at initialization: ")
    if not diverged:
        summary += rf"no run diverged; the lr scans reach $\eta\lambda_0{span(reached)}$."
    elif not reached:
        summary += rf"$\eta_{{\max}}\lambda_0{span([row[3] for row in diverged])}$ over the {len(rows)} lr scans."
    else:
        summary += (rf"$\eta_{{\max}}\lambda_0{span([row[3] for row in diverged])}$ in {len(diverged)} of the "
                    rf"{len(rows)} lr scans; in the others no run diverged (they reach $\eta\lambda_0{span(reached)}$).")
    if not diverged:
        return {"summary": summary, "table": ""}
    table = ["| " + " | ".join([*(m["name"] for m in metas), r"$\lambda_0$", r"$\eta_{\max}$",
                                r"$\eta_{\max}\lambda_0$"]) + " |",
             "|" + "---:|" * (len(metas) + 3)]
    for labels, lambda0, eta_max, x_max, _ in diverged:
        table.append("| " + " | ".join([*labels, f"{lambda0:.4g}", f"{eta_max:.3g}", f"{x_max:.3g}"]) + " |")
    return {"summary": summary, "table": "\n".join(table)}


def run_grid(spec, block, axes, runs):
    """A grid block of one run per cell: its `value` (regime, or a metric at its last step) with one
    line per combination of the `rows` axes (default: every axis but cols and the fixed ones) and
    one column per value of `cols`, among the runs on the `fixed` values. A cell is None where no
    run trained."""
    cols, fixed, value = block["cols"], block.get("fixed") or {}, block.get("value", "regime")
    rows = block.get("rows") or [k for k in axes if k != cols and k not in fixed]
    rows = [rows] if isinstance(rows, str) else list(rows)
    metas = {k: axis_meta(spec, k, v) for k, v in axes.items()}
    pin = {k: value_index(metas[k]["values"], v) for k, v in fixed.items()}
    lines = {}
    for r in runs:
        ix = {k: value_index(metas[k]["values"], r["axes"].get(k)) for k in axes}
        if None in ix.values() or any(ix[k] != v for k, v in pin.items()):
            continue
        cells = lines.setdefault(tuple(ix[k] for k in rows), [None] * len(metas[cols]["values"]))
        cells[ix[cols]] = r.get("regime") if value == "regime" else table_value(r, value)
    return {"type": "grid", "value": value, "title": block.get("title"),
            "rows": [metas[k]["name"] for k in rows], "cols": metas[cols]["name"], "labels": metas[cols]["labels"],
            "fixed": [f"{metas[k]['name']} = {metas[k]['labels'][i]}" for k, i in pin.items()],
            "better": block.get("better", "below"), "threshold": block.get("threshold"),
            "lines": [{"labels": [metas[k]["labels"][i] for k, i in zip(rows, ix)], "cells": cells}
                      for ix, cells in sorted(lines.items())]}


def ranking_payload(spec, block):
    """A table or best-run grid as the page reads it, which ranks the runs itself: `better`
    defaulting to below, a table's `columns` to none, and filters times their axis's `scale`, as
    the page shows values. Filters still name the sweep's own values in the spec."""
    if block["type"] not in ("table", "grid"):
        return block
    scales = {k: a.get("scale", 1) for k, a in (spec.get("axes") or {}).items()}
    filters = {k: v * scales.get(k, 1) if is_number(v) else v for k, v in (block.get("filters") or {}).items()}
    out = {**block, "better": block.get("better", "below"), "filters": filters}
    if block["type"] == "table":
        out["columns"] = block.get("columns") or {}
    return out


def table_keys(spec, sec, metrics, axes):
    """The run values a section's page data holds, one per run: every panel's metric (a table's
    metric choices), and what the section's and the spec's tables, best-run grids and run labels
    read. A best-run grid's filters can be any axis, so with one the section's axes are in too."""
    keys = list(metrics)
    for b in [*sec["blocks"], *spec["blocks"]]:
        if b["type"] == "table":
            keys += [*(b.get("columns") or {}), b["metric"], *(b.get("filters") or {})]
        elif b["type"] == "grid" and isinstance(b.get("value"), dict):
            keys += [b["value"]["best"], b["rows"], b["cols"], *(b.get("filters") or {}), *axes]
    keys += list((spec.get("run_label") or {}).values())
    return list(dict.fromkeys(keys))


def block_metrics(block):
    """The metrics a block plots or ranks runs by, which its runs must pull."""
    kind, value = block["type"], block.get("value")
    if kind == "panels":
        return [p["metric"] for p in block["panels"]]
    if kind == "video":
        return list(block["rows"])
    if kind == "table":
        return [block["metric"]]
    if kind == "grid":
        return [value["best"]] if isinstance(value, dict) else [] if value in (None, "regime") else [value]
    return []


def section_payload(spec, sec, axes, runs, videos, hooks):
    """One section as the page reads it: its runs' curves (for the panels), one value per run for
    tables and grids, and its blocks in order. `videos` is {name: rendered video} for its video
    blocks; one that was not rendered (--no-videos) stays in place without a source."""
    title = sec.get("title", sec["id"])
    metas = [axis_meta(spec, k, v) for k, v in axes.items()]
    index = [[value_index(m["values"], r["axes"].get(m["key"])) for m in metas] for r in runs]
    keep = [i for i, ix in enumerate(index) if None not in ix]
    if not keep:
        raise SystemExit(f"section {title!r}: none of its {len(runs)} runs has a value on every axis")
    if len(keep) < len(runs):
        print(f"section {title!r}: leaving out {len(runs) - len(keep)} runs with a value off the axes", flush=True)
    steps = max(len(c) for i in keep for c in runs[i]["curves"].values())
    controls = sec["controls"]
    horizon = controls.get("horizon")            # the last step shown by default; None for every step
    if horizon is not None and horizon >= steps - 1:
        print(f"section {title!r}: horizon {horizon} is not before the last step ({steps - 1}); showing every step", flush=True)
        horizon = None
    step_dtype = "<u2" if steps <= 65535 else "<u4"
    metrics = {}
    for p in (p for b in sec["blocks"] if b["type"] == "panels" for p in b["panels"]):
        if p["metric"] in metrics:
            continue
        if not any(p["metric"] in runs[i]["curves"] for i in keep):
            print(f"section {title!r}: no run logged {p['metric']!r}; its panel says so", flush=True)
            continue
        parts = [decimate(runs[i]["curves"][p["metric"]], spec.get("buckets", BUCKETS), horizon) if p["metric"] in runs[i]["curves"]
                 else (np.zeros(0, int), np.zeros(0, np.float32)) for i in keep]
        offsets = np.cumsum([0] + [len(s) for s, _ in parts])
        metrics[p["metric"]] = {"s": b64(np.concatenate([s for s, _ in parts]).astype(step_dtype)),
                                "v": b64(np.concatenate([v for _, v in parts]).astype("<f4")),
                                "o": b64(offsets.astype("<u4"))}
    filters = {}
    for m in metas:
        if m["key"] != controls.get("color_by"):
            v = (controls.get("filters") or {}).get(m["key"], "all")
            filters[m["key"]] = "all" if v == "all" else value_index(m["values"], v)
    scales = {k: a.get("scale", 1) for k, a in (spec.get("axes") or {}).items()}
    table = {k: [table_value(runs[i], k, scales.get(k, 1), hooks) for i in keep]
             for k in table_keys(spec, sec, metrics, axes)}
    kept = [runs[i] for i in keep]
    blocks = []
    for b in sec["blocks"]:
        if b["type"] == "panels":
            blocks.append({**b, "text": group_text(spec, b)})
        elif b["type"] == "video":
            v = videos.get(b["name"]) or {}
            blocks.append({"type": "video", "name": b["name"], "src": v.get("src"), "caption": v.get("caption")})
        elif b["type"] == "divergence":
            d = divergence_text(spec, b, axes, kept)
            if d:
                blocks.append({"type": "divergence", **d})
        elif b["type"] == "grid" and not isinstance(b.get("value"), dict):
            blocks.append(run_grid(spec, b, axes, kept))
        else:                                    # text, and tables and best-run grids, which the page ranks
            blocks.append(ranking_payload(spec, b))
    return {"id": sec["id"], "title": title, "text": sec.get("text", ""),
            "axes": metas, "runs": [index[i] for i in keep], "steps": int(steps),
            "step_bytes": 2 if step_dtype == "<u2" else 4, "metrics": metrics, "table": table,
            "regimes": [runs[i].get("regime") for i in keep], "blocks": blocks,
            "defaults": {"color_by": controls.get("color_by"), "filters": filters, "horizon": horizon}}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def vendor(cache_root):
    """The inlined libraries, downloaded once and checked against VENDOR's hashes."""
    os.makedirs(cache_root, exist_ok=True)
    out = {}
    for name, (url, digest) in VENDOR.items():
        path = os.path.join(cache_root, name)
        if not (os.path.exists(path) and sha256(path) == digest):
            part = path + ".part"
            try:
                urllib.request.urlretrieve(url, part)
                if sha256(part) != digest:
                    raise SystemExit(f"{url} does not match its pinned SHA-256; not inlining it")
                os.replace(part, path)
            finally:
                if os.path.exists(part):
                    os.remove(part)
        out[name] = open(path, encoding="utf-8").read().replace("</script", "<\\/script")
    return out


def page_template():
    """assets/page.html with the page's own CSS and JS in place."""
    read = lambda name: open(os.path.join(ASSETS, name), encoding="utf-8").read()
    return read("page.html").replace("{{PAGE_CSS}}", read("page.css")).replace("{{PAGE_JS}}", read("page.js"))


def write_page(path, title, text, sections, blocks, libs, spec):
    """One page: `sections` (section payloads), then the spec's own `blocks` over them."""
    data = json.dumps({"title": title, "text": text, "sections": sections, "blocks": blocks,
                       "regime_colors": spec.get("regimes") or {}, "notes_key": spec.get("notes_key"),
                       "run_label": spec.get("run_label") or {}}).replace("</", "<\\/")
    html = (page_template().replace("{{TITLE}}", title).replace("{{UPLOT_CSS}}", libs["uplot.css"])
                .replace("{{UPLOT_JS}}", libs["uplot.js"]).replace("{{MARKED_JS}}", libs["marked.js"])
                .replace("{{MATHJAX_JS}}", libs["mathjax.js"]).replace("{{DATA}}", data))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {os.path.relpath(path)} ({os.path.getsize(path) / 1e6:.1f} MB)", flush=True)


# ----------------------------------------------------------------------------- videos

def wrap_text(text, width, make):
    """text broken at spaces (never inside $...$) into as few lines as fit in `width` display
    units, balanced so they come out about equally long; `make(s)` places a throwaway matplotlib
    Text to measure. A word wider than `width` gets its own line."""
    words = re.split(r"\s+(?=(?:[^$]*\$[^$]*\$)*[^$]*$)", text.strip())
    measured = {}
    def wide(s):
        if s not in measured:
            t = make(s)
            measured[s] = t.get_window_extent(t.figure.canvas.get_renderer()).width
            t.remove()
        return measured[s]
    def greedy(limit):
        lines = [words[0]]
        for w in words[1:]:
            if wide(f"{lines[-1]} {w}") <= limit:
                lines[-1] += f" {w}"
            else:
                lines.append(w)
        return lines
    n = len(greedy(width))
    lo, hi = 0.0, width                      # the narrowest limit that still needs only n lines
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(greedy(mid)) <= n else (mid, hi)
    return "\n".join(greedy(hi))


def render_video(spec, video, axes, runs, titles, path, fps=4):
    """Rows = metrics, cols = values of video['cols'], one frame per value of video['time']
    (ascending for a numeric axis). check_spec has made sure every other axis is fixed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    from matplotlib.lines import Line2D

    name = video["name"]
    metas = {k: axis_meta(spec, k, v) for k, v in axes.items()}
    col_meta, time_meta = metas[video["cols"]], metas[video["time"]]
    fixed = {k: value_index(metas[k]["values"], v) for k, v in (video.get("fixed") or {}).items()}
    table = {}
    for r in runs:
        ix = {k: value_index(metas[k]["values"], r["axes"].get(k)) for k in axes}
        if None in ix.values() or any(ix[k] != v for k, v in fixed.items()):
            continue
        cell = (ix[video["cols"]], ix[video["time"]])
        if cell in table:
            raise SystemExit(f"video {name}: runs {table[cell]['name']} and {r['name']} share a frame cell")
        table[cell] = r
    if not table:
        raise SystemExit(f"video {name}: no run matches fixed = {video.get('fixed')}")
    rows, C, T = video["rows"], len(col_meta["values"]), len(time_meta["values"])

    # Limits from the runs that did not diverge: a log row reaches their largest value, so every
    # catapult peak stays in view while diverging curves leave the top; a linear row stops at the
    # 99th percentile, where a single spike would flatten everything else.
    # A row's `hline` (its panel's) is a dashed reference line, kept inside the limits.
    # Every curve stops at the video's `horizon` (its last step), when it has one.
    stop = None if video.get("horizon") is None else video["horizon"] + 1
    curve = lambda r, m: r["curves"][m][:stop]
    log_rows = {m: titles.get(m, {}).get("log_y", False) for m in rows}
    hlines = {m: titles.get(m, {}).get("hline") for m in rows}
    usable = [r for r in table.values() if r.get("regime") != "diverged"] or list(table.values())
    limits = {}
    for m in rows:
        parts = [curve(r, m) for r in usable if m in r["curves"]]
        v = np.concatenate(parts) if parts else np.empty(0, np.float32)
        v = v[np.isfinite(v) & ((v > 0) if log_rows[m] else True)]
        if not len(v):
            print(f"video {name}: no run logged {m!r}; its row stays empty", flush=True)
            limits[m] = (1e-3, 1.0) if log_rows[m] else (0.0, 1.0)
            continue
        lo, hi = float(v.min()), float(v.max() if log_rows[m] else np.percentile(v, 99))
        if hlines[m] is not None and (hlines[m] > 0 or not log_rows[m]):
            lo, hi = min(lo, hlines[m]), max(hi, hlines[m])
        if log_rows[m]:
            limits[m] = (lo / 1.3, hi * 1.3)
        else:
            pad = 0.05 * (hi - lo) or 0.05 * abs(hi) or 1.0
            limits[m] = (lo - pad, hi + pad)

    colors = spec.get("regimes") or {}
    run_label = spec.get("run_label") or {}

    def cell_title(j, t):                    # with the cell run's `run_label` values, such as its learning rate
        r = table.get((j, t))
        values = [] if r is None else [(name, r["config"].get(key)) for name, key in run_label.items()]
        return "\n".join([f"{col_meta['name']} = {col_meta['labels'][j]}",
                          *(f"{name} = {v:.3g}" for name, v in values if is_number(v))])

    plt.style.use("dark_background")
    fig, axs = plt.subplots(len(rows), C, figsize=(3.4 * C, 2.5 * len(rows) + 1.3),
                            squeeze=False, sharex=True)
    fig.patch.set_facecolor("#0f1115")
    handles = [Line2D([], [], color=c, lw=2, label=k) for k, c in colors.items()]
    handles.append(Line2D([], [], color="#8b949e", lw=1, alpha=0.6, label=f"earlier {time_meta['name']}"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fixed_txt = "   ".join([f"{metas[k]['name']} = {metas[k]['labels'][v]}" for k, v in fixed.items()]
                           + ([] if stop is None else [f"steps 0–{stop - 1}"]))
    ylabels = {m: "" for m in rows}          # wrapped to the plot height after a first layout

    def draw(t):
        for i, m in enumerate(rows):
            for j in range(C):
                ax = axs[i, j]
                ax.clear()
                ax.set_facecolor("#171a21")
                for t_prev in range(t):
                    r = table.get((j, t_prev))
                    if r is not None and m in r["curves"]:
                        ax.plot(curve(r, m), color="#8b949e", lw=0.7, alpha=0.18)
                r = table.get((j, t))
                if r is not None and m in r["curves"]:
                    reg = r.get("regime")
                    color = colors.get(reg, NO_REGIME_COLOR)
                    ax.plot(curve(r, m), color=color, lw=1.6)
                    if i == 0 and reg:
                        ax.text(0.03, 0.05, reg, transform=ax.transAxes, ha="left", va="bottom",
                                fontsize=8, color=color)
                if hlines[m] is not None and (hlines[m] > 0 or not log_rows[m]):
                    ax.axhline(hlines[m], color="#e6e6e6", lw=0.9, ls="--", alpha=0.7)
                if log_rows[m]:
                    ax.set_yscale("log")
                ax.set_ylim(*limits[m])
                ax.grid(color="#262a33", lw=0.6)
                if i == 0:
                    ax.set_title(cell_title(j, t), fontsize=9)
                if j == 0:
                    ax.set_ylabel(ylabels[m], fontsize=10)
                if i == len(rows) - 1:
                    ax.set_xlabel("step", fontsize=9)
                ax.tick_params(labelsize=8)
        fig.suptitle(f"{video['title']}     {time_meta['name']} = {time_meta['labels'][t]}"
                     f"   ({t + 1}/{T})     {fixed_txt}", fontsize=12)
        fig.tight_layout(rect=[0, 0.07, 1, 0.95])

    # Lay the grid out without y labels, then wrap each label at spaces so every line fits its
    # row's height. A wrapped label only adds width, so the next layout keeps these heights.
    draw(0)
    renderer = fig.canvas.get_renderer()
    for i, m in enumerate(rows):
        ylabels[m] = wrap_text(titles.get(m, {}).get("title", m), 0.95 * axs[i, 0].get_window_extent(renderer).height,
                               lambda s: axs[i, 0].text(0, 0, s, fontsize=10))

    anim = FuncAnimation(fig, draw, frames=T, interval=1000 // fps)
    # H.264 in yuv420p (what browsers and W&B play) needs even frame sides: pad by a pixel.
    anim.save(path, writer=FFMpegWriter(fps=fps, codec="libx264", extra_args=[
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"]))
    plt.close(fig)
    print(f"wrote {os.path.relpath(path)} ({len(table)} runs, {T} frames)", flush=True)
    return {"name": name,
            "caption": f"rows: {', '.join(titles.get(m, {}).get('title', m) for m in rows)} · "
                       f"columns: {col_meta['name']} · frames: {time_meta['name']}"
                       + (f" · {fixed_txt}" if fixed_txt else "")}


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", default=None,
                    help="a spec file, or its name in the project's spec folder (`specs` in "
                         "[tool.wandb-ablation-dashboard]); default: that table's `default`")
    ap.add_argument("--project", default=None,
                    help="W&B project to read, ENTITY/PROJECT or PROJECT (default: the spec's wandb: block)")
    ap.add_argument("--list", nargs="?", const="", default=None, metavar="TEXT",
                    help="list the project's sweeps and groups (only rows containing TEXT) and exit")
    ap.add_argument("--outdir", default=None, help="default: <outputs>/<spec name>")
    ap.add_argument("--cache", default=None, help="run cache, shared by every spec (default: "
                                                  "the table's `cache`, else <outputs>/_dashboard_cache)")
    ap.add_argument("--refresh", action="store_true", help="re-download every run")
    ap.add_argument("--no-videos", action="store_true")
    ap.add_argument("--upload", action="store_true", help="log the pages and videos to one W&B run")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    root, settings = project_settings(os.getcwd())
    name = a.spec or settings.get("default")
    if name is None and not (a.list is not None and a.project):
        raise SystemExit(f"name a spec with --spec, or set `default` in [tool.{TOOL}] of the project's pyproject.toml")
    spec_path = find_spec(name, root, settings) if name else None
    spec = load_spec(spec_path) if spec_path else {}
    entity, project = project_path(a.project, spec)

    import wandb
    api = wandb.Api(timeout=120)
    if a.list is not None:
        list_sweeps(api, entity, project, a.list)
        return
    spec = normalize_spec(spec)

    outputs = os.path.join(root, settings.get("outputs", "output"))
    outdir = a.outdir or os.path.join(outputs, os.path.splitext(os.path.basename(spec_path))[0])
    cache = a.cache or (os.path.join(root, settings["cache"]) if "cache" in settings
                        else os.path.join(outputs, "_dashboard_cache"))
    os.makedirs(os.path.join(outdir, "videos"), exist_ok=True)
    hooks = load_hooks(spec.get("hooks"))
    derived = spec.get("derived") or {}
    aliases = spec.get("aliases") or {}
    titles = {p["metric"]: p for g in spec["panels"].values() for p in g["panels"]}
    for sec in spec["sections"]:
        titles.update({p["metric"]: p for b in sec["blocks"] if b["type"] == "panels" for p in b["panels"]})

    # One pull per distinct `runs:`, with every metric that its sections' blocks and the spec's own
    # blocks read, and what hooks.regime reads.
    sources = {}
    for sec in spec["sections"]:
        sources.setdefault(source_key(sec["runs"]), []).append(sec)
    pulled = {}
    for key, secs in sources.items():
        metrics = set(getattr(hooks, "METRICS", ()))
        for b in [*(b for s in secs for b in s["blocks"]), *spec["blocks"]]:
            metrics |= set(block_metrics(b))
        metrics = {derived[m]["metric"] if m in derived else m for m in metrics}   # pull derives the rest
        pulled[key] = pull(api, entity, project, secs[0]["runs"], sorted(metrics), aliases,
                           cache, a.refresh, a.workers, hooks, derived)
    check_spec(spec, pulled)

    videos = {}                                 # section id -> {video name: rendered video}
    if not a.no_videos:
        for sec in spec["sections"]:
            for b in sec["blocks"]:
                if b["type"] != "video":
                    continue
                v = {"title": sec.get("title", sec["id"]), "horizon": sec["controls"].get("horizon"), **b}
                path = os.path.join(outdir, "videos", f"{b['name']}.mp4")
                info = render_video(spec, v, *pulled[source_key(sec["runs"])], titles, path)
                with open(path, "rb") as f:
                    info["src"] = "data:video/mp4;base64," + base64.b64encode(f.read()).decode()
                info["path"] = path
                videos.setdefault(sec["id"], {})[b["name"]] = info

    libs = vendor(os.path.join(cache, "vendor"))
    blocks = [ranking_payload(spec, b) for b in spec["blocks"]]
    sections, pages = [], {}
    for sec in spec["sections"]:
        payload = section_payload(spec, sec, *pulled[source_key(sec["runs"])], videos.get(sec["id"], {}), hooks)
        sections.append(payload)
        page = os.path.join(outdir, f"dashboard_{payload['id']}.html")
        write_page(page, f"{spec['title']}: {payload['title']}", "", [payload], blocks, libs, spec)
        pages[payload["id"]] = page
    write_page(os.path.join(outdir, "dashboard.html"), spec["title"], spec.get("text", ""), sections,
               blocks, libs, spec)

    if a.upload:
        run = wandb.init(entity=entity, project=project, name="sweep-dashboard", group="dashboard",
                         job_type="dashboard", config={"spec": os.path.relpath(spec_path, root)})
        log = {f"dashboard/{k}": wandb.Html(p, inject=False) for k, p in pages.items()}
        log.update({f"videos/{v['name']}": wandb.Video(v["path"], format="mp4")
                    for vs in videos.values() for v in vs.values()})
        run.log(log)
        print(f"logged {len(log)} items to {run.url}", flush=True)
        run.finish()


if __name__ == "__main__":
    main()
