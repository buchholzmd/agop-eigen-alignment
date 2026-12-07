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

2. **Specs**, one YAML file per dashboard (see the [spec reference](#spec-reference)). A spec can start with `extends: <file>` to merge itself over a file of shared defaults, such as the W&B project, aliases and derived curves. Mappings merge key by key, and anything else in the spec replaces the shared value. Relative paths in a file are relative to that file.

3. **Optionally, a hooks file** (`hooks: hooks.py` in a spec) for what YAML can't say (see [Hooks](#hooks)).

When the project is a git repository, this repository can sit in it as a submodule. Keep the specs and hooks in the project, outside the submodule's folder: the parent repository cannot track files inside a submodule.

## Spec reference

Text fields are Markdown with `$...$` and `$$...$$` LaTeX.

| Key | What it does |
|---|---|
| `extends` | A file of shared defaults that this spec merges over. |
| `title`, `text` | The combined page's heading and introduction. |
| `wandb` | `{entity, project}` to read. `--project` overrides it. |
| `axes` | How sweep axes are shown, keyed by axis: `name`, `labels` (a list in the sweep's order, or a `{value: label}` map), `scale` (multiplies what is shown) and `format` (e.g. `"{:.2f}"`). Filters and `fixed` still name the sweep's own values. |
| `groups` | Panel groups, usually defined once with a YAML anchor and reused by each section. |
| `sections` | One per sweep (or set of sweeps), see below. |
| `videos` | Video grids, see below. |
| `best_runs` | A table of each section's best run for one metric, see below. |
| `aliases` | `{metric: older name}`: a name, or the stem of an indexed family such as `layer/grad_norm` (for `layer/grad_norm0`, `layer/grad_norm1`, ...), to read under the name older runs logged it with. |
| `derived` | Curves computed instead of read: `{key: {metric, times, description}}` is the logged `metric` times the run-config value `times`. `description` is used in preambles. |
| `metric_docs` | `{path, section}`: a Markdown file whose `## <section>` lists metrics as ``- **`name`**: description`` bullets, under ``### `prefix/` `` headings for prefixed names. Preambles copy these word for word. |
| `hooks` | A Python file, see [Hooks](#hooks). |
| `regimes` | `{label: color}` for the regime labels `hooks.regime` returns, in legend order. |
| `keys` | Run-config keys behind the learning-rate and sample-complexity features: `lr_axis` (the sweep axis of the learning rate), `lr` (the absolute learning rate $\eta$), `sharpness0` (the sharpness at initialization $\lambda_0$), and `d` and `n` (the axes of `best_runs.sample_complexity`). |
| `best_run_columns` | `best_runs.columns` for a spec whose `best_runs` sets none. |
| `buckets` | How many step ranges a page reduces each curve to (default 64), see [Output](#output). A curve no longer than twice this is kept whole. |
| `notes_key` | The browser's localStorage key for comments (default `wandb-ablation-dashboard-notes`). Projects with the same key share comments. |

- **Runs.** Each section and video names a `sweep` (by name or id), a `group`, or both. A `group` reads every sweep with runs in that W&B group and skips the group's runs that belong to no sweep. When several sweeps match, the one with the newest run is used and the others are printed; `sweeps: all` combines them, keeping the newest run of each point. `--list` shows what there is to choose from.
- **Sections.** A section's control bar is the run set for all of its panels: `color_by` picks the axis that colors the curves, `filters` sets each other axis to one value or to `all`, and `horizon` is the last step plotted (default: every step), which the page's horizon box changes. Each panel plots one `metric` per run against the step, with a `title`, a Markdown `text`, and optionally `log_y: true` and `hline` (a dashed reference line). A panel group with `preamble: true` opens with a list of its panels, each with its title, metric and that metric's description from `metric_docs` or `derived`; a metric with no description is left out, with a warning. A panel group's `id` identifies it, and its `title` is only the label.
- **Learning rate.** With `keys.lr_axis`, the runs that differ only in that axis form an lr scan. With `keys.lr` and `keys.sharpness0` too, each section opens with $\eta_{\max}$, the smallest learning rate of an lr scan whose run diverged, in units of $\lambda_0$. With `regime_map: true`, a section also shows the regime of every run, one row per lr scan and one column per learning rate.
- **Videos** are grids with one row per metric (`rows`) and one column per value of a sweep axis (`cols`), with one frame per value of another axis (`time`, ascending when numeric). `fixed` must pin every remaining axis, and `horizon` is the last step drawn: by default the `horizon` of the section that shows the video, and `horizon: null` draws every step. A video's `section` says where it is shown: `<section id>/<group id>` puts it under that panel group, and `<section id>` at the end of the section. A video with only `section` reads that section's runs; without `section`, a video goes at the end of the section that reads the same runs. Each frame shows the current curve, colored by its regime, over faint curves for the earlier frames.
- **Best runs.** `best_runs` ends the page with a table of each section's best run for one `metric`, among the runs that pass `filters` and did not diverge, and how many of them reach `threshold`; `better` says whether below or above the threshold is good. The metric, threshold, side and filters can be changed in the page. `columns` is `{key: header}`, where a key is a run-config key, `regime`, or a panel's metric at its last step.
- **Sample complexity.** `best_runs.sample_complexity` lists metrics, and for each adds the grid of the best run's last value at every $(d, n)$, the estimate $n^{\ast}(d)$ (the smallest $n$ that reaches the threshold, interpolated in $\log n$ around the crossing) and the least-squares fit $n^{\ast}\approx C d^{\beta}$. It needs `keys.d` and `keys.n`.

`examples/minimal.yaml` is a spec with one section and nothing else.

## Hooks

A spec's `hooks:` file is a Python module that may define any of:

- **`METRICS`**: metric keys to pull for every run, whatever its panels, such as the curves `regime` reads.
- **`regime(run)`**: a run's regime label, or `None`. `run["curves"]` maps each metric (under the spec's name for it) to a float32 array over steps, and `run["config"]` is the run's W&B config. A run labeled `"diverged"` is left out of y ranges, best runs and video limits, and sets $\eta_{\max}$.
- **`format_value(key, value)`**: a run-config value as the best-runs table shows it, or `value` unchanged.

## Output

- **Pages and videos** go to `<outputs>/<spec name>/`: `dashboard.html` (every section), `dashboard_<section>.html` (one section each, for W&B's HTML panel) and `videos/*.mp4`. `--upload` logs each section page as a `wandb.Html` and each video as a `wandb.Video`.
- **Resolution.** A page keeps, for each curve, its first and last steps, the minimum and maximum of each of 64 step ranges (`buckets`), and the edges of any stretch where it is not finite, each at its own step. With a section `horizon`, steps 0 to the horizon and the steps after it are reduced separately, each to `buckets` ranges, so the default view is as detailed as a whole curve. So the extremes, such as catapult peaks, are exact and in the right place, and a diverged run's line stops where its values do. The videos use every step.
- **Cache.** Runs are cached per sweep under the cache folder, shared by every spec, along with the inlined libraries (checked against pinned SHA-256 hashes). A run is fetched again when its state has changed or is not final, or when an edited alias makes a metric resolve to a different W&B key.
- **Comments.** Every panel, panel group, video and section has a "+ comment" box that takes Markdown with `$...$` LaTeX. Comments are kept in the browser (localStorage, under `notes_key`), shared by the combined and section pages. **Export comments** turns them into one Markdown file, to download or copy: each section's current run set, and each commented panel's title, description and a PNG of the plot as shown, followed by the comment; a commented video adds its current frame. The images are inlined as `data:` URIs, which VS Code, Obsidian and Typora render; GitHub does not.
- **Checks.** The build stops before rendering anything if the spec does not fit its sweeps: an axis, filter value or `fixed` value that is not on the sweep, an unpinned video axis, a `horizon` that is not a positive whole number, or a repeated section id or video name. The message lists the valid values.
