# GP+ GUI architecture

A short map for contributors: where things live, how a change flows through the app, and how to add the usual
kinds of features. Every module starts with a docstring that says what it does; this page links them together.

## The big picture

```
 spec.py (ModelSpec) ── the one description of every builder choice (plain dataclasses, saved as JSON)
     │
     ├── codegen.py ──▶ a readable GP+ script ──▶ runner.py runs it in its own process
     │                                               │
     │                         recording.py writes a .gprun (runfile.py) while / after it trains
     │                                               │
     ├── adapter.py ──▶ GP+ objects in the GUI process (kernel previews, covariance, predictions)
     │
     └── state.py (AppState) ── the loaded table + the spec + derived arrays (design, prepared), cached
             │
             └── the page (app.py MainPage + page_*.py) shows and edits it; AppState.changed() refreshes views
```

* **One source of truth**: the builder edits a `ModelSpec`; the script, the previews and the saved files are
  all made from it. A new option is a field in `spec.py`, a control in the builder, and a line in `codegen.py`.
* **Training runs out of process**: the GUI writes the script and runs it (`runner.py`), so a crash or a long fit
  never freezes the window, and the script you export is exactly what was run.
* **Results are files**: a run is a `.gprun` zip (numpy arrays + a JSON manifest; `runfile.py`), an experiment is
  a `.gpexp` zip (spec + data copy + runs; `experiment.py`). Both open without GP+ installed.
* **GP+ versions**: `capabilities.py` detects what the installed GP+ can do (by looking, not by version numbers);
  options it lacks are hidden, and the generated script only uses what exists.

## The page

`app.py` defines `MainPage`: `__init__`, the page build (header, bar, panels), autosave and verbosity. The rest
of its methods live in mixins, one module per area, all importing the shared names from `pagecommon.py`
(imports, the singletons `STATE` / `RUNNER` / `SESSION` / `STUDY` / `BENCH`, constants, CSS, small helpers):

| Module | Area |
|---|---|
| `page_shell.py` | commands (palette, shortcuts), status bar, undo / redo, night mode, settings entry points |
| `page_tools.py` | experiment explorer, data inspector, predictions on new data, start page, notifications, settings dialog |
| `page_builder.py` | left side of the builder: step layout, data, variables, preprocessing, kernel |
| `page_hyper.py` | the GP setup step "Inits, priors & constraints" |
| `page_trainer.py` | the trainer steps: optimizer, loss, train and export (recording choice) |
| `page_views.py` | right side of the builder: data, preprocessing, covariance (with the matrix diagram), model, hyper views |
| `page_console.py` | console, code panel, run / export actions |
| `page_training.py` | Training view: live plots, results, summary boxes, plot grid, tables, overlay |
| `page_files.py` | projects and experiments: save, open, the experiments manager |
| `page_updates.py` | the "!" on Restart when the code on disk changed; upstream checks |

Other pages: `studypage.py` (Studies; logic in `study.py`, guided grids in `comparison.py`) and `benchpage.py`
(Benchmarks; logic in `benchmark.py`).

Feature modules used by the page (each small, with its own tests):

| Module | What |
|---|---|
| `experiment.py` | `.gpexp` files and the experiments folder (save, open, list, rename, duplicate, delete, import) |
| `predictnew.py` | predictions of a trained run on a new data file (same preprocessing, original units) |
| `codegen_mo.py` | the script for a multi-output model (GP+'s MTGPR, K = B ⊗ Kx); `codegen.generate_script` hands over to it |
| `tabledesign.py`, `tabledialog.py` | table designs (columns, order, formats, pivot) and their CSV / Markdown / LaTeX renderers; the dialog |
| `figexport.py` | figure export with presets (size, DPI, font, PNG / SVG) |
| `matrixflow.py` | the GP as matrices (X, hyperparameters, K, f, y; one prediction) as SVG |
| `history.py` | undo / redo of the builder settings (spec snapshots restored in place) |
| `comparison.py` | the guided comparison study's model grid |
| `external_models.py` | comparison models for studies (TabPFN, scikit-learn GP, random forest, MLP ensemble, mean) |
| `settingsio.py`, `paths.py` | settings export / import / reset; where the settings folder is |
| `kfnotes.py` | Kernel Flows texts the page shows (kept apart from `kflow.py`, which needs gpytorch) |

The shell (`shell.py`) is independent of the page: a `Shell` holds `Command`s (id, title, category, shortcut,
handler). `page_shell.build_shell` registers them; the palette, the shortcut map and Help > Keyboard shortcuts all
read the same list.

## How a change flows

1. A control edits the spec (bound with `bind_value`, or a handler that sets a field) and calls `self.touch()`.
2. `touch()` calls `AppState.changed()`: the cached design / prepared arrays are cleared and every listener runs;
   `MainPage.on_state_change` (page_console.py) refreshes the views that depend on the spec (and the script in the code panel).
3. A timer records an undo step when the spec changed (`history.py`), and autosaves the session (`session.py`).

## Adding things

* **A metric column**: one `Metric(...)` entry in `metrics.METRICS` (key, label, function of a `GPRun`, format,
  better). The results table, the table designer and exports pick it up. Users can add their own without code
  changes in Settings > Custom test metrics (`module:function`).
* **A plot in the Training view**: a builder function in `trainviz.py` that takes a `GPRun` and returns ECharts
  options, and one entry in `trainlayout.FIXED_PLOTS`. Export, zoom, overlay and layout come for free.
* **A command / shortcut**: one `add(...)` line in `page_shell.build_shell`.
* **A kernel**: `kernel_expr.LEAF_KINDS` (label, GP+ class) and, if it has parameters, `adapter._leaf_kernel` and
  `codegen`; `capabilities` hides it when the installed GP+ lacks the class.
* **A comparison model for studies**: a factory in `external_models.py` (anything with `fit` / `predict`) and
  one entry in `EXTERNAL_MODELS`; it appears in the Studies model list and the guided comparison dialog.
* **A check that stops a run**: `ModelSpec.problems` (settings only) or `AppState.problems` (needs the data);
  the bar, the Run button and the readiness text all read `AppState.problems`.
* **A setting**: a field in `settings.Settings` (saved automatically) and a control in the settings dialog.

## Start-up time

The page modules do not import torch / GP+ at start-up: `pagecommon.adapter` is a lazy module (imported on first
use), and the Kernel Flows texts the page shows live in `kfnotes.py` (not `kflow.py`, which needs gpytorch). Keep it
that way: import torch, gpytorch or gpplus inside functions, or in modules the page does not import at start-up.
`python -X importtime -c "import gpplus_gui.app"` shows what a change costs.

## Files the GUI keeps

All in the settings folder (`paths.CONFIG_DIR`: `~/.gpplus_gui`, or `GPPLUS_GUI_HOME`): `settings.json`,
`ui.json` (layout), `training_layout.json`, `session/` (autosave), `recent.json`, `table_designs.json`,
`figure_presets.json`, `hyper_presets.json`, `experiments_open/` (unpacked experiments). Settings > ⋮ exports,
imports or resets them.

## Tests

`pytest tests` (about 340 tests; the slow ones run real GP+ scripts). Run them from a copy of the tree that is not
being edited (scripts started by the tests import the source files while they run). The fixtures in
`tests/conftest.py` give a small mixed (continuous + categorical + source) dataset and spec.

## Multi-output models

`KernelSpec.multitask` (and `task_rank`) turns several output columns into one model. The pieces:

- `ModelSpec.outputs` / `is_multi_output`; `Design.Y` and `Prepared.Y_train` / `Y_test` / `y_scalers` (one transform
  per output, fitted on its training rows; `preprocess.inverse_output`).
- `codegen_mo.py` writes the script; `recording.save_multitask_run` saves the ordinary run file plus arrays with one
  column per output and `manifest.test.metrics_per_output` (`metrics` holds their means). Old run files are unchanged.
- `runfile.OutputView(run, j)` shows one output as an ordinary `GPRun`, so the Training view, metrics, tables and
  predictions need no special cases; `metrics.per_output` turns a multi-output run into one table row per output.
- Studies: the script reports `RRMSE[name]` etc.; `study.summary` adds their medians and
  `tabledesign.study_columns` offers them as columns.
- `matrixflow.multitask_svg` draws B ⊗ Kx (B from the shown run, else the data's output correlation).
