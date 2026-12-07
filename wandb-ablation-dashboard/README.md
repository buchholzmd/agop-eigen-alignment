# wandb-ablation-dashboard

Turns finished W&B sweeps into interactive HTML pages and MP4 videos, as a YAML spec describes. It runs locally and only reads runs: it never starts a sweep, an agent or any training. The one thing it can write to W&B is `--upload`.

Every page is self-contained, with its data, libraries (uPlot, marked, MathJax) and videos inlined, so it opens directly in a browser and can be copied on its own.

## Install

```bash
pip install -e path/to/wandb-ablation-dashboard     # numpy, pyyaml, wandb, matplotlib
```

Videos also need `ffmpeg` on the `PATH`. The `wandb-ablation-dashboard` command and `python -m wandb_ablation_dashboard` do the same thing.

## Use

Run it from anywhere inside the project that holds the specs:

```bash
wandb-ablation-dashboard                         # the project's default spec: pull the runs (cached), build pages and videos
wandb-ablation-dashboard --spec NAME.yaml        # a spec in the project's spec folder, or any path to one
wandb-ablation-dashboard --no-videos             # pages only
wandb-ablation-dashboard --list [TEXT]           # the W&B project's sweeps and groups, filtered by TEXT
wandb-ablation-dashboard --project ENT/PROJ      # read another W&B project than the spec's
wandb-ablation-dashboard --refresh               # re-download every run
wandb-ablation-dashboard --upload                # also log the pages and videos to one W&B run, sweep-dashboard
```

## Setting up a project

The dashboard keeps no project content of its own. A project gives it three things:

1. **A `[tool.wandb-ablation-dashboard]` table in its `pyproject.toml`.** The project root is the nearest directory at or above the working directory whose `pyproject.toml` has this table; without one, it is the working directory. Every key is optional and relative to the project root:

   ```toml
   [tool.wandb-ablation-dashboard]
   specs = "configs/dashboards"   # where --spec NAME looks (default: the project root)
   default = "main.yaml"          # the spec built without --spec
   outputs = "output"             # pages and videos go to <outputs>/<spec name>/ (default: output)
   cache = "output/_dashboard_cache"   # the run cache, shared by every spec (this is the default)
   ```

2. **Specs**, one YAML file per dashboard (see the [spec reference](#spec-reference)). A spec can start with `extends: <file>` to merge itself over a file of shared defaults, such as the W&B project, aliases and derived curves. Mappings merge key by key, and anything else in the spec replaces the shared value; a panel group in `panels:` replaces a shared one of the same name whole. Relative paths in a file are relative to that file.

3. **Optionally, a hooks file** (`hooks: hooks.py` in a spec) for what YAML can't say (see [Hooks](#hooks)).

When the project is a git repository, this repository can sit in it as a submodule. Keep the specs and hooks in the project, outside the submodule's folder: the parent repository cannot track files inside a submodule.

## Spec reference

Text fields are Markdown with `$...$` and `$$...$$` LaTeX. A spec is a list of **sections**: each reads the runs of one sweep and shows its **blocks** in order (panel groups, videos, grids, tables, the divergence threshold and text). The spec's own `blocks:` follow the sections, over all of them.

```yaml
title: Learning-rate sweep
panels:                                    # named panel groups, shown by `panels` blocks
  loss: {title: Loss, panels: [{metric: loss, title: Train Loss, log_y: true}]}
sections:
  - runs: {sweep: lr-sweep}                # a W&B sweep name or id, or {group: ...}
    controls: {color_by: optim.lr}         # the run set of the section's panels
    blocks:
      - grid: {value: regime, cols: optim.lr}                     # every run's regime
      - panels: loss
      - video: {rows: loss, cols: model.width, time: optim.lr}    # a frame per learning rate
blocks:                                    # after the sections
  - table: {metric: loss, threshold: 0.01}                        # each section's best run
```

| Key | What it does |
|---|---|
| `extends` | A file of shared defaults that this spec merges over. |
| `title`, `text` | The combined page's heading and introduction. |
| `wandb` | `{entity, project}` to read. `--project` overrides it. |
| `axes` | How sweep axes are shown, keyed by axis: `name`, `labels` (a list in the sweep's order, or a `{value: label}` map), `scale` (multiplies what is shown) and `format` (e.g. `"{:.2f}"`). Filters and `fixed` still name the sweep's own values. |
| `panels` | Named panel groups, `{name: {title, text, preamble, panels}}`, which `panels` blocks and video `rows` name. A group's `id` (default: its name) keys its comments in the page. With `extends`, a spec's group replaces a shared one of the same name whole. |
| `sections` | One per sweep (or set of sweeps), see [Sections](#sections). |
| `blocks` | After the sections, over all of them: `table`, `grid` (of `value: {best: METRIC}`) and `text` blocks, each under its own heading and in the page's navigation. |
| `defaults` | `{block type: settings}` that every block of that type starts from, such as `divergence: {axis, lr, sharpness0}` or a table's `columns`; a block's own settings replace them key by key. |
| `run_label` | `{name: run-config key}`: values shown with each run in hovers and video cells, such as `{η: lr_absolute}`. |
| `aliases` | `{metric: older name}`: a name, or the stem of an indexed family such as `layer/grad_norm` (for `layer/grad_norm0`, `layer/grad_norm1`, ...), to read under the name older runs logged it with. |
| `derived` | Curves computed instead of read: `{key: {metric, times, description}}` is the logged `metric` times the run-config value `times`. `description` is used in preambles. |
| `metric_docs` | `{path, section}`: a Markdown file whose `## <section>` lists metrics as ``- **`name`**: description`` bullets, under ``### `prefix/` `` headings for prefixed names. Preambles copy these word for word. |
| `hooks` | A Python file, see [Hooks](#hooks). |
| `regimes` | `{label: color}` for the regime labels `hooks.regime` returns, in legend order. |
| `buckets` | How many step ranges a page reduces each curve to (default 64), see [Output](#output). A curve no longer than twice this is kept whole. |
| `notes_key` | The browser's localStorage key for comments (default `wandb-ablation-dashboard-notes`). Projects with the same key share comments. |

### Sections

| Key | What it does |
|---|---|
| `runs` | `{sweep, group, sweeps}`: a `sweep` (by name or id), a `group`, or both. A `group` reads every sweep with runs in that W&B group and skips the group's runs that belong to no sweep. When several sweeps match, the one with the newest run is used and the others are printed; `sweeps: all` combines them, keeping the newest run of each point. `--list` shows what there is to choose from. Sections with the same `runs` share one download. |
| `id`, `title`, `text` | The section's id (default: its sweep or group name), heading and introduction. |
| `controls` | The run set of all the section's panels, shown as a control bar before its first panel group: `color_by` picks the axis that colors the curves, `filters` sets each other axis to one value or to `all`, and `horizon` is the last step plotted (default: every step). All three can be changed in the page. |
| `blocks` | What the section shows, in order: a list of `{type: settings}` mappings, or the bare type for a block without settings (`- divergence`). |

### Blocks

A block reads its section's runs; in the spec's own `blocks:`, every section's.

| Block | Settings | What it shows |
|---|---|---|
| `panels` | a name in `panels:`, or a group: `id`, `title`, `text`, `preamble`, `panels` | A grid of plots, one `metric` per run against the step, each with a `title`, a Markdown `text`, and optionally `log_y: true` and `hline` (a dashed reference line). With `preamble: true` the group opens with a list of its panels, each with its title, metric and that metric's description from `metric_docs` or `derived`; a metric with no description is left out, with a warning. |
| `video` | `rows`, `cols`, `time`, `fixed`, `horizon`, `name`, `title` | An MP4 grid with one row per metric (`rows`, or a panel group's name for its metrics) and one column per value of a sweep axis (`cols`), with one frame per value of another axis (`time`, ascending when numeric). `fixed` must pin every remaining axis. `horizon` is the last step drawn: by default the section's, and `horizon: null` draws every step. Each frame shows the current curve, colored by its regime, over faint curves for the earlier frames. |
| `grid` | `value`, `rows`, `cols`, `fixed`, `better`, `threshold`, `filters`, `crossing`, `fit`, `title` | With `value: regime` (the default) or a metric: one run per cell, its regime or the metric at its last step, with one line per combination of the `rows` axes (default: every axis but `cols` and the `fixed` ones) and one column per value of the `cols` axis; with a `threshold`, values that reach it are green. In a section only. With `value: {best: METRIC}`: the best run's value of the metric at each pair of `rows` and `cols` values (each one run-config key), among the runs that pass `filters` and did not diverge. `crossing: true` adds, per row, the smallest cols value that reaches the threshold (interpolated in log cols around the crossing), and `fit: power` the least-squares fit $\text{cols}^{\ast}\approx C\,\text{rows}^{\beta}$, such as the sample complexity $n^{\ast}(d)$. The side, threshold and filters can be changed in the page. |
| `table` | `metric`, `threshold`, `better`, `filters`, `columns`, `limit`, `title` | The best runs for one `metric`, among the runs that pass `filters` and did not diverge; `better` says whether below or above the `threshold` is good. In a section: its best runs (up to `limit`, default 10) and how many reach the threshold. After the sections: each section's best run, and how many of its runs reach the threshold. `columns` is `{key: header}`, where a key is a run-config key, `regime`, or a panel's metric at its last step. The metric, side, threshold and filters can be changed in the page. |
| `divergence` | `axis`, `lr`, `sharpness0` | $\eta_{\max}$, the smallest learning rate of an lr scan (the runs that differ only in the learning-rate `axis`) whose run diverged, in units of $\lambda_0$: `lr` and `sharpness0` are the run-config keys of $\eta$ and $\lambda_0$. |
| `text` | Markdown | A paragraph. |

Filters and `fixed` name the sweep's own values (`optim.lr: 0.786`), whatever an axis's `scale` shows. A spec written before blocks fails with a message that names what replaced each old key (`groups`, `videos`, `best_runs`, `keys`, `regime_map`, a section's `sweep`, `color_by`, ...).

`examples/minimal.yaml` is a spec with one section and nothing else.

## Hooks

A spec's `hooks:` file is a Python module that may define any of:

- **`METRICS`**: metric keys to pull for every run, whatever its panels, such as the curves `regime` reads.
- **`regime(run)`**: a run's regime label, or `None`. `run["curves"]` maps each metric (under the spec's name for it) to a float32 array over steps, and `run["config"]` is the run's W&B config. A run labeled `"diverged"` is left out of y ranges, tables, best-run grids and video limits, and sets $\eta_{\max}$.
- **`format_value(key, value)`**: a run-config value as tables show it, or `value` unchanged.

## Output

- **Pages and videos** go to `<outputs>/<spec name>/`: `dashboard.html` (every section), `dashboard_<section>.html` (one section each, for W&B's HTML panel) and `videos/*.mp4`. `--upload` logs each section page as a `wandb.Html` and each video as a `wandb.Video`.
- **Resolution.** A page keeps, for each curve, its first and last steps, the minimum and maximum of each of 64 step ranges (`buckets`), and the edges of any stretch where it is not finite, each at its own step. So the extremes, such as catapult peaks, are exact and in the right place, and a diverged run's line stops where its values do. With a section `horizon`, steps 0 to the horizon and the steps after it are reduced separately, each to `buckets` ranges, so the default view is as detailed as a whole curve. The videos use every step.
- **Cache.** Runs are cached per sweep under the cache folder, shared by every spec, along with the inlined libraries (checked against pinned SHA-256 hashes). A run is fetched again when its state has changed or is not final, or when an edited alias makes a metric resolve to a different W&B key.
- **Comments.** Every panel, panel group, video and section has a "+ comment" box that takes Markdown with `$...$` LaTeX. Comments are kept in the browser (localStorage, under `notes_key`), shared by the combined and section pages. **Export comments** turns them into one Markdown file, to download or copy: each section's current run set, and each commented panel's title, description and a PNG of the plot as shown, followed by the comment; a commented video adds its current frame. The images are inlined as `data:` URIs, which VS Code, Obsidian and Typora render; GitHub does not.
- **Checks.** The build stops before downloading anything if the spec is malformed: an unknown key or block type, a block missing a setting it needs, or a key of the format before blocks. It stops before rendering anything if a block does not fit its sweeps: an axis, filter value or `fixed` value that is not on the sweep, an unpinned video or grid axis, a `horizon` that is not a positive whole number, or a repeated section id, panel group id or video name. The message lists the valid values.
