# GP+ GUI (beta)

> **Beta: expect rough edges; please use Report / ask.** **Early development.** GP+ GUI is still being built: some features may have issues or be missing, and the
> Studies and Benchmarks pages are works in progress. Please report problems and ask for features in the app ((?) > Report / ask) or on the
> [issues page](https://github.com/kianswarehouse/gpplus-gui/issues).

![GP+ GUI: the Training view after a run, with every restart's loss curve and the test predictions](docs/screenshots/training_view.png)
*The Training view after a run: run info, every restart's loss curve (selected restart in red) and test predictions.*

A step-by-step window for building GPplus Gaussian process models. Your choices become one plain
Python script, which the GUI runs in its own process and which you can export, read and edit.

## Install

Python 3.10 or newer (3.11 tested) and Git. In a new environment (e.g. `conda create -n gpplus-gui python=3.11`
then `conda activate gpplus-gui`):

```bash
pip install "git+https://github.com/kianswarehouse/gpplus-gui"
gpplus-gui
```

The first command also installs GP+ (from its `kian/trainer-update` branch until its pull requests are merged) with
its own dependencies (gpytorch, linear_operator, torch, numpy). See GP+'s
[installation notes](https://github.com/Bostanabad-Research-Group/GP-Plus) for details.

* **GPU / CPU torch**: pip installs PyTorch's default build (CPU-only on Windows). For an NVIDIA GPU, install torch
  first with the command from https://pytorch.org/get-started/locally/, then the line above.
* **Already have GP+** (e.g. an editable clone you work on): add `--no-deps`, otherwise pip replaces it with the
  GitHub version. For a GUI clone: `pip install -e . --no-deps` (plus `pip install nicegui pywebview pandas openpyxl
  scipy` once).
* **Update**: `pip install --upgrade --force-reinstall --no-deps "git+https://github.com/kianswarehouse/gpplus-gui"`.
* **Older GP+** (`main`): works too; options it lacks are hidden, and (?) > About shows what it supports.

### Troubleshooting

* `gpplus-gui` not recognized: activate the environment first. `git` not found: install Git, open a new terminal.
* No window appears: `gpplus-gui --browser`. Port already in use: `gpplus-gui --port 8090`.
* Anything else: (?) > Report / ask in the app, or the issues page.

## Start

```bat
gpplus-gui                       :: opens its own window
gpplus-gui my_data.xlsx          :: opens with a file loaded
gpplus-gui --browser             :: opens in a browser tab instead
python -m gpplus_gui             :: same as gpplus-gui
gpplus-gui --fresh               :: start empty instead of restoring the last session
gpplus-gui --no-restart          :: run without the Restart button (no helper process)
```

**Update badge on Restart.** Every 30 s the app checks whether its own checkout or the GP+ checkout it imports has
new commits or edited source files since it started (it reads `.git` and file times directly; no git process
unless something changed). If so, ↻ gets an orange **!**; its tooltip lists the new commits. Runs already use the
code on disk (each run is a new Python); Restart updates the app itself. Settings > Runs > "Check the branch's
upstream" (on, every 6 h) also asks the upstream of the checked-out branch, e.g. origin/main on GitHub, for its newest
commit with `git ls-remote`: read only, nothing is fetched or pulled. A blue **↑** then means run `git pull`, then
Restart. Branches without an upstream (a local dev branch) are skipped quietly.

**Restart button** (the ↻ icon next to Settings): restarts the app in place, so code changes (a `git pull`,
or edits to GPplus or the GUI) take effect without closing the terminal. Your data, builder settings and
Training tab come back as they were. A running training or benchmark is stopped first (it asks). The button
shows only when the app was started with `gpplus-gui` or `python -m gpplus_gui`, which keep a small helper
process in the terminal that starts the app again; `launch(X, y)` from a script has no button.

From a Python script (not a Jupyter cell):

```python
import gpplus_gui
gpplus_gui.launch(X, y, x_names=["span", "area"])  # numpy arrays, torch tensors or a DataFrame
```

## Shortcuts and the command palette

**Ctrl+K** (or Ctrl+Shift+P) opens the command palette: type a few letters of any action. **Ctrl+/** lists every
shortcut. The main ones:

| Shortcut | Action | Shortcut | Action |
| --- | --- | --- | --- |
| Ctrl+S / Ctrl+Shift+S | Save project / Save as | Ctrl+Enter | Run (train) |
| Ctrl+O | Open project | Ctrl+Shift+X | Stop |
| Ctrl+Alt+S | Save experiment | Ctrl+E | Experiments manager |
| Ctrl+B | Experiment explorer (side panel) | Ctrl+T | Table designer |
| Ctrl+I | Data inspector | Ctrl+Shift+E | Predict on a new data file |
| Ctrl+Z / Ctrl+Y | Undo / redo (builder settings) | Ctrl+1 ... Ctrl+6 | Data, Preprocessing, Covariance, Model, Inits, Training views |
| Alt+1 / 2 / 3 | Builder / Studies / Benchmarks | Ctrl+J | Show or hide the script |
| Ctrl+Alt+D | Night mode | Ctrl+, | Settings |
| F1 | Help | Ctrl+Shift+H | Start page |

The **status bar** (bottom) shows the open file (a dot when there are unsaved changes), the data, the kernel, the
run state, the recording choice (click to change), errors of this session (click for the list) and the GP+ in use.

## The window

| Area | What it does |
| --- | --- |
| Experiment bar (top, always shown) | What is set up, in three chips (data, kernel, trainer; click one to go to its step), whether it is ready to run (or what to fix first), **Run** / **Stop** from any step, **Results** (the Training view) and **Runs**: every run of this session with its test RRMSE / NIS and the change against the run before it (▼ better), click one to show it again |
| Builder (left) | Three sections, each with its steps: **1 Data** (Load, Variables, Preprocessing), **2 GP setup** (Kernel, Mean and likelihood, Inits, priors & constraints), **3 Trainer setup** (Optimizer, Train and export) |
| Visualizations (right top) | The same three sections, linked to the builder: picking a section or step on one side opens it on the other. Data: Data matrix and view sets: tick which rows to compare (both, train, test, each fold) and which variable plots to show, in up to 3 or more sets; subsets overlay on shared bins (click a plot to switch its variable off/on; drag checkboxes to reorder, y first by default, shared with Preprocessing); preprocessing cards for every variable with its own transform, sliders and before/after histograms; prior covariance heatmap with hyperparameter sliders (GP setup: Covariance); model structure; where each restart starts and the priors (GP setup: Inits, priors & constraints); Training (Trainer setup, see below) |
| Console (right bottom) | GUI messages and the live output of the running script. Click its title to fold it to one line (the newest output) so the views get the height; drag its top edge to resize. It opens by itself when a run fails |
| Code (header button) | The generated script. Edit it and press Run to run your version; Reset goes back to the builder's choices. S / M / L set its width; below 1600 px of window width it slides over the views instead of squeezing them |
| Builder / Benchmarks (header) | Switches between building one model and rerunning the paper's experiments (see Benchmarks) |
| Gear (header) | Settings: GPplus verbosity for every script the GUI runs, and the benchmark setup |

**Settings > Layout** (saved in `~/.gpplus_gui/ui.json`; Save reloads the page, your data and results stay;
"Reset layout to defaults" puts every choice and panel size back):

| Option | Choices (default first) |
| --- | --- |
| Builder steps | Vertical stepper on the left · one row: sections side by side, step tabs below |
| Console position | Below the views · right of the views |
| Console when the app opens | Folded to one line (click its title to open) · open · as you left it |
| Experiment bar | Shown · hidden; its setup chips: full text · icons only (text on hover) · hidden |
| Code panel | Beside the views on wide windows, over them below 1600 px · always beside · always over; width S / M / L |
| Density | Comfortable · compact (less padding) |
| Text size | 100% · 90% · 110% · 120% |
| Builder panel width | 460 px (dragging the divider changes it too) |
| Training view "Show and order" panel | Folded · open (its button toggles it too) |

**Settings > Runs**:

| Option | Default |
| --- | --- |
| Keep a copy of every run | On: after each run its run files are copied to `<project>/runs/<model>/<model>_<date-time>[_fold<k>].gprun`. The script and its own `<model>.gprun` are unchanged; the copies let every entry of the Runs menu be reopened, overlaid or deleted |
| Keep at most N runs per model | 0 = keep all (oldest copies go first; only copies in `runs/` are ever deleted) |
| Allow run overlay | On: the Runs menu's layers button draws that run over the Training view's plots (near black, dashed lines and hollow points; the legend names both runs): its selected restart's loss, test RRMSE / NIS and hyperparameter paths, its test predictions, its 1D fit and z-scores |

Files go to the project folder (default `gpplus_gui_projects` in the folder you started from):
`<name>.py`, `<name>.ipynb`, `<name>.gpplus.json` (reopen with Open project), `<name>_model.pth` and
`<name>.gprun` (the training history, below). Change the folder under Trainer setup > Train and export; the last one you used comes
back at the next start.

## Last session, restored at start

The app saves its state as you work (every few seconds when something changed, after each run, and when it
closes) and brings it back the next time it starts: the loaded data, every builder setting, the generator
settings, a hand-edited script, the project folder and the run shown in the Training tab (with the fold table
of a multi-fold run). So after closing and reopening there is no need to load the data or run again.

It lives in `~/.gpplus_gui/session/` (on Windows `C:\Users\<you>\.gpplus_gui\session\`): `session.json`,
`data.pkl` (a copy of the table, so data passed from Python or generated into the temp folder comes back too)
and `runs/` (copies of run files that were in the temp folder, which is deleted on close; run files in the
project folder are only referenced). **New** in the header starts over, `gpplus-gui --fresh` starts empty
once, and the gear's Settings can turn restoring off. Starting with data (`gpplus-gui my_data.csv` or
`launch(X, y)`) uses that data instead of the last session.

## Generated test problems

Data > Load → "...or generate a test problem" makes train and test sets the way the GP-vs-TabPFN benchmarks
do: pick a function (1D toys: sine, damped sine, chirp, discontinuity, localized bump, triangle wave;
any-D: Ackley, Rosenbrock, Zakharov, Griewank, Dixon-Price; engineering: wing 10D, borehole 8D), the
number of training and test points, the seed, train / test noise (std as a fraction of std of the clean
test outputs, Gaussian or uniform), and the sampling: Sobol (scrambled, default; one sequence split train
first), Latin hypercube or uniform random. The table is saved as `data/<problem>_..._seed<k>.csv` with a
`split` column; a column holding only `train` / `test` gets the role "Train/test label", and the script
then uses it as the split instead of the test fraction. This works for your own files too.

**Folds (seeds).** Ask for K folds to get K independent training sets that share one test set, like the
benchmark seeds. With Sobol (or random) sampling the generator draws one sequence and cuts it into
consecutive blocks: the test set first, then fold 1, fold 2, and so on. So no point is ever used twice, each
block is itself evenly spread, and the blocks are nested: fold k and the test set are the same whatever K is
(asking for 10 folds gives the 5 of a 5-fold request plus 5 more), with no need to draw a fixed pool of 20.
LHS makes each block its own Latin hypercube from its own seed. Noise also comes from one seeded stream per
block, so it is nested too. The `split` column then holds `test`, `train_1` ... `train_K`. The Preprocessing
view lets you pick the fold the GUI previews, and "Run every fold" makes the script train one model per fold
(`<name>_fold<k>.gprun`) and print a fold table with mean and median RRMSE and NIS. The Training tab shows that
table; click a fold to see its training. "Same noise for test and train" (on by default) gives the test rows
the training noise level.

**Test set + folds for your own data.** An imported file (or arrays from Python) gets the same kind of split
from the switch at the top of the Preprocessing view: **Random split** (test fraction, seed, shuffle) or
**Test set + folds**. The second shuffles the rows once with the seed (42 by default), takes the first
*test rows* as the fixed test set, then the next *training rows per fold* as fold 1, the next as fold 2, and
so on. As with generated data the folds are nested (fold k is the same whatever the number of folds), no row
is used twice, and rows left over are labelled `unused`, which suits large files: "Suggest sizes" uses 20%
of the rows for testing (at most 5,000) and shares the rest over the folds (at most 1,000 rows per fold).
The labels go in a `split` column (`split_folds` if your file already has a column of that name) that is
kept in memory only: your file is not changed, the settings are saved in the project and the session, and
the exported script rebuilds exactly the same labels with a copy of `folds.split_labels`. "Save table with
folds" writes a CSV copy with the column if you want it elsewhere. A file that already has a train/test
label column keeps using it; set that column to "Not used" under Data > Variables to make new folds instead.

## Test metrics

The script prints **RRMSE** (RMSE / std(y_test), original units) and **NIS** (the normalized interval
score of the 95% prediction interval: width plus 40 × the distance of points outside it, over
std(y_test), as in `compute_nis` of the benchmarks; the interval is mean ± 1.96 std mapped back through
the y transform). The `.gprun` file also keeps RMSE, MAE, R², NLPD, CRPS, coverage and z-score stats,
for the selected model and for every restart.

## Trainer setup

**Loss** (Trainer setup > Loss) picks what each restart minimizes (minus the objective, per training point):

| Objective | What it is |
| --- | --- |
| MLE (default) | The exact log marginal likelihood log p(y given θ), gpytorch `ExactMarginalLogLikelihood`. Priors set in the GUI are left out (a warning says so) |
| MAP | The marginal likelihood plus the log density of the priors: the posterior mode. The priors are edited right there per hyperparameter (Normal or half-horseshoe on GP+'s log10 number; LogNormal, Gamma or HalfCauchy on the value itself), with a preview of each density; GP setup > Inits, priors & constraints shows the same priors |
| LOO-CV (log pseudo-likelihood) | The leave-one-out predictive log density, the sum over points of log p(y_i given the other points), in closed form (gpytorch `LeaveOneOutPseudoLikelihood`) (Rasmussen & Williams, Sec. 5.4.2). Priors, if set, are added |
| Kernel flow (ρ) | ρ = 1 − [(y_s − m_s)ᵀ K_s⁻¹ (y_s − m_s)] / [(y − m)ᵀ K⁻¹ (y − m)] (paper Eq. 5, Owhadi and Yoo), K the prior kernel matrix, averaged over K fixed random subsets s (default 5 subsets of half the points, from a seed), so L-BFGS sees the same objective every step. ρ ignores the scale of K and the noise, so it cannot set those on its own |
| Kernel flow + MLE | log p(y given θ) − λ·ρ (λ = 1 by default), like the paper's `nll_kf`: the likelihood sets the scale and noise, ρ rewards kernels that generalize from half the data |
| KL divergence | Not offered: for an exact GP, minimizing KL(data to model) on the training points is maximum likelihood again; a KL between posterior and prior belongs to variational or sparse GPs (the ELBO), which GP+'s exact GPR does not have |

**Kernel flow ρ trace** (Loss step, on by default): ρ along each restart, on the same fixed subsets, computed from the
training data only, so it is shown in the deployment view too: live while training (in the script's main process)
and after training at up to 30 points per restart (saved as `kflow_curve_*` in the run file, plus each restart's
final ρ). Plot "Kernel flow ρ vs iteration"; the Runs overlay draws it too. Each point costs O(n³) (one n x n and K
half-size Cholesky factorizations), so turn it off for large n.

The choice goes into the script (`OBJECTIVE`, `MLL_CLASS`, passed to the trainer as `mll_class`), the project
file, the session and each run file's spec, and shows on the experiment bar's trainer chip. Choosing a prior while
MLE is selected switches the loss to MAP (with a notice). A uniform prior is not offered: use the constraint
(Interval bounds), which is the same plus a constant, without the -inf outside that stops L-BFGS. Projects saved
before the Loss step that have priors open with MAP, since their priors were always in the loss.


**Optimizer** holds everything GP+'s trainer takes, with GP+'s defaults (hover a field to see it):

| Optimizer | Settings |
| --- | --- |
| L-BFGS (`gpplus.training.optimizers.LBFGSScipy`, one scipy L-BFGS-B call per restart) | Max iterations (2000), max evaluations (5000), gradient tolerance (1e-5), loss change tolerance (1e-9), history size (10) |
| Adam (`torch.optim.Adam`) | Max epochs (1000), learning rate (GUI 0.01; torch 0.001), β1, β2, weight decay, AMSGrad; early stopping: patience (20 epochs without a new best loss), min loss change (1e-7), min epochs (0) |
| Both | Restarts, train seed, Cholesky jitter (1e-6, under More) |

GP+'s patience and min-loss-change conditions are checked once per epoch, and L-BFGS runs as a single
epoch, so they only matter for Adam; L-BFGS stops on its own tolerances. "Reset to GP+ defaults" puts every
optimizer and stopping setting back (not the restarts or seed). The script writes them as `OPTIMIZER_KWARGS`,
`PATIENCE`, `MIN_LOSS_CHANGE`, `MIN_EPOCHS` and `CHOLESKY_JITTER`.

## Initializations, priors and constraints (GP setup)

Every restart starts from GP+'s `DefaultParameterInitializer`: each kind of hyperparameter has a
distribution (lengthscales ω ~ Normal(-2, 2), output scale ~ Normal(-2, 0.5), noise ~ Uniform(-7, -1),
mean constant ~ Normal(0, 1), MVMF latent maps orthogonal with gain 0.1, all log10 where GP+ uses log10),
and one scrambled Sobol sequence spreads the restarts over them. The GUI reads these defaults from the
installed GP+, so they follow GP+ if it changes.

* **Start from**: change the distribution (normal, uniform or a fixed value; for latent maps orthogonal,
  normal or uniform) and its numbers. Only kinds you change are written to the script, as `INIT_CONFIGS`,
  passed to GP+ as `initializer_kwargs={"parameter_configs": ...}`.
* **Prior**: none (GP+'s default), Normal on the log10 value, or GP+'s half-horseshoe for the noise. The
  script registers them with `add_priors(model, PRIORS)`, and `ExactMarginalLogLikelihood` adds their log
  density to the training loss (so losses with priors are not comparable to losses without).
* **Save as…** keeps the set under a name in `~/.gpplus_gui/hyper_presets.json`; **Load a saved set**
  brings it into any project ("GP+ defaults" goes back). The project file and the autosaved session keep
  the current set too.
* **Constraint**: the bounds the hyperparameter is kept in while training: None, Greater than, Less than
  or Interval, on the same log10 scale (the mean constant as is). Each row starts at the installed GP+'s
  own constraint (read from GP+, marked "default"; ↺ puts it back). GP+'s defaults are SoftClamps:
  lengthscale ω [-5, 3], output scale [-5, 4], noise [-7, 3] with the log-Gaussian likelihood (other GP+
  copies may differ, the GUI shows the installed one); GPyTorch's Gaussian likelihood keeps the noise
  variance above 1e-4 (log10 -4); the mean constant has none. Your bounds become a GP+ `SoftClamp`
  (the value as is inside the bounds, squeezed smoothly onto a bound within the **soft margin**, 0.01 by
  default), so GP+'s initializer still starts where you asked. With GPyTorch's Gaussian likelihood the
  log10 bounds become `Positive` / `GreaterThan` / `Interval` on the variance. Red lines under a row
  block training (lower ≥ upper, a margin too wide); orange ones warn when the initializer or the prior
  lies outside the bounds. Only changed constraints are saved and written to the script, as
  `CONSTRAINTS`, applied by `add_constraints(model, CONSTRAINTS)` right after the model is built; project
  files without constraints load with the defaults.
* The **Inits, priors & constraints** view plots, per kind, the initializer density, the prior, the exact
  starting value of every restart (GP+'s own initializer with your restarts and train seed) and the
  constraint's bounds (grey bands).

## Live training view and timing

While a script runs from the GUI with "Save training history" on, the Training tab shows the loss and the
ticked hyperparameter trajectories of every restart as they train, updated every second. Each restart
buffers its rows and writes them to a temporary folder at most every 0.5 s (only when the GUI sets
`GPPLUS_GUI_LIVE`; a script run on its own writes nothing extra), so watching costs about nothing.

Recording is timed on its own. The `.gprun` keeps, per restart, `fit_s` (the optimizer's own time) and
`record_s` (copying hyperparameters each iteration, the starting loss, the live file), and the script
prints both. Measured with 8 restarts: about 12% extra on a 20-point 1D problem, 5% at 200 points in 8D,
1.5% at 500 points in 10D. Test data is never touched during training, so recording every iteration
stays cheap.

## Test scores along training, and the deployment view

With deployment mode off, the saved run also has every restart's test RRMSE and NIS at up to 30 of its
recorded iterations (iteration 0 is the starting point). They are computed after training from the
saved hyperparameters, so training never sees the test data and its time is not affected; the time it
takes is saved as `test_curve_time_s`. The Training tab plots them as "Test RRMSE vs iteration" and
"Test NIS vs iteration". `run.test_curve(restart, "rrmse")` reads them in Python.

The same two plots also update while the GP trains, in the live view. The script's main process, which
otherwise just waits for the restarts, reads the hyperparameters they write for the live view and scores
the newest one of each restart on the test rows about once a second (more rarely if that is slow). The
restarts themselves never see the test data, and the time is printed as "Live test scores" and is not
counted as training. Plain script runs (outside the GUI) and deployment mode skip this.

The "Deployment view" switch (top of the Show and order panel) hides what you would not have in practice.
In deployment there is no test data while the model trains, so the "vs iteration" plots are hidden, and
so are the "vs training loss" plots, which score every restart on the test data. The file keeps
everything; switch it off to see it again.

## Results table (folds)

The table above the Training view lists the run's folds as rows. **Columns** picks the metrics (a newly ticked
column goes last; saved in `training_layout.json`; "Default columns" goes back): test RRMSE / NIS / coverage, train
loss, restarts at the best loss and times by default; optional test RMSE, MAE, R², NLPD, NCRPS (CRPS of the Gaussian
predictive / std(y_test), paper Eq. 9-10), z-score std, iterations, kernel flow ρ, restarts, loss, train / test rows,
and mean / std / median / min / max of train y, test y and the (scaled) train inputs. **Export** downloads CSV or
copies Markdown / LaTeX. Metrics live in one registry (`gpplus_gui/metrics.py`: name, function of a run file,
format, higher or lower is better); rows come from a row source, so a later mode can compare different GP models on
one problem (GP model 1, GP model 2, ...) instead of folds. User-defined metric rules: planned.

## Plot style

**Plot style** (next to Show and order) sets the defaults for every Training-view plot: line widths of the other and
the chosen restarts, line type (solid / dashed / dotted), dot sizes of other and chosen points, opacity of the other
restarts and points, text size (zoom, 75-200 %), plot height, and the one-run main / highlight colours. Each plot's
gear overrides any of them for that plot ("Default" = the master value; "Reset this plot's style"). Each plot has a
save-as-PNG button that exports it as drawn. All of it is saved in `training_layout.json` (`style_defaults`,
`plot_styles`).

## Several folds in the Training tab

During a multi-fold run the live view says which fold is training ("Fold 2 of 4") and shows that fold's
restarts. Afterwards, tick any folds under the fold table (or All) to see their restarts together: every
restart is drawn, and each fold's selected restart is highlighted in that fold's colour. Loss curves are
measured against each fold's own best. The summary boxes then show the mean (± std) over the ticked folds.
Plots of a single model (predicted vs true, z-scores, 1D fit) need one fold: click its row.

## Training tab layout

The "Show and order" panel on the left of the Training tab lists every summary box and plot of the run
(one trajectory plot per hyperparameter). Untick to hide, use the arrows to reorder, Reset for the default.
The choice is saved in `~/.gpplus_gui/training_layout.json` and applies to every run.

## Deployment mode

With **Deployment mode** on (Trainer setup > Train and export, off by default), only the selected restart (lowest training loss) is
scored on the test data, as in practice, where the other restarts are thrown away. Every restart's
training history is still kept, since it never touches the test data, but the per-restart test predictions,
scores and the "does the lowest loss give the best test score?" charts are not produced.

## Temp data

Tick **Temp data** under Trainer setup > Train and export to write the script, run files, trained weights and any generated or uploaded
data to a temporary folder instead of the project folder. When a run finishes the app asks whether to save
them: **Save** moves them into the project folder (same layout), **Discard** deletes them but keeps the
dataset you have loaded so you can run again. Anything still in the temp folder is deleted when the app closes.
Folders left behind by an app that crashed or was closed mid-run are removed the next time the app starts:
live training folders (`gpplus_live_*`) untouched for a day and temp data folders (`gpplus_gui_*`) untouched for a week.

## What is saved where

| File | Where | What it holds |
| --- | --- | --- |
| `<model>.gprun` (`_fold<k>` per fold) | project folder | The run: every setting at the top of the script (data path, roles, transforms, split / folds, seeds, `MODEL` = kernel, mean, likelihood, objective, priors, inits, constraints, trainer and hardware settings), the GUI's exact setup (`spec.json`, for scripts the GUI ran), every restart's history and scores, the selected model's trained values and test predictions, the preprocessed training data and the train / test row numbers, the **run environment** (below) and the script that ran (`script.py`) |
| `runs/<model>/<model>_<date-time>.gprun` | project folder | A copy of each run (Settings > Runs), so later runs with the same name do not replace it |
| `<model>.py` / `.ipynb` | project folder | The script (or notebook) that rebuilds and trains the model from the data file |
| `<model>_model.pth`, `<model>_model.json` | project folder | The trained model: weights, and GP+'s model file for `gpplus.load_model` |
| `<model>.gpplus.json` | project folder | The project (Save): every builder choice and the data path |
| data | where it was | Your file is only referenced (with its SHA-256 in each run); generated data goes to `data/`, arrays from Python to `<model>_data.csv` |
| studies | `<output>/<study>/` | `study.json`; per job `script.py`, `log.txt`, `scores.jsonl`, `run_env.jsonl` (the environment of each fit), `done.json`; the combined tables |
| benchmarks | the results folder's `_jobs/` | per job its settings, log, live monitor and `<job>.env.json` (start, end, duration and the environment of the jobs' Python) |
| app state | `~/.gpplus_gui/` | `session/`, `settings.json`, `ui.json`, `training_layout.json`, `hyper_presets.json`, `study_draft.json` |

**Run environment** (`manifest["environment"]` of each run file, `GPRun.environment`; shown under **Run info** in the
Training view and from the Runs menu, with Copy and "Script of this run"; printed as `#` lines when a run starts):
start and end time (ISO, with the UTC offset) and duration; Python (and its path), torch, gpytorch,
linear_operator, numpy, scipy, pandas, GP+ (its folder, git branch, commit and whether it has uncommitted changes)
and GP+ GUI (version, git branch and commit); OS and version, machine, computer name (Settings > Runs can leave it
out); CPU model, physical cores, logical cores and cores the process may use; total and free RAM; CUDA available,
torch's CUDA build, GPU names and memory, cuDNN, and whether the run used the GPU; parallel workers and backend,
torch threads and inter-op threads (and `OMP_NUM_THREADS` / `MKL_NUM_THREADS` when set); device and dtype; and the
data file's path, size, modified time, SHA-256 and rows x columns. psutil is used when installed; without it the
standard library reads the same numbers. Run files saved before this show what they have (time and versions).

## Training history (`.gprun`)

With "Save training history" on (Trainer setup > Train and export, default), the script trains with `RecordingTrainer` and writes
`<name>.gprun`: every restart's loss and hyperparameters at each optimizer iteration, start and end values,
the selected model's `state_dict`, the train/test split, every restart's test scores (in the restart table)
and one row of test predictions, the selected restart's (`run.prediction("test_mean")`; pass
`keep_restart_predictions=True` to `save_training_run` to keep every restart's predictions, as format
version 1 files did). `y_test` is float32, and `X_test` is stored only for 1D models (the data file has the
test rows at `test_idx`). It is a zip
of a small `manifest.json` plus numpy arrays (float32 trajectories, one column per hyperparameter), about
160 to 175 KB for 16 restarts of an 8- or 10-input model with 5,000 test rows (about 18 KB per 1,000 test
rows for the stored predictions and targets, the rest mostly hyperparameter trajectories). After a run the Training tab shows: loss per restart,
any hyperparameter's trajectory, final values across restarts, training loss against test RRMSE per
restart, predicted against true, and test z-score calibration. Open any `.gprun` there too.

Reading one needs only numpy:

```python
from gpplus_gui.runfile import load_run, summarize_runs
run = load_run("my_gp.gprun")
run.restart_table()                      # loss, iterations, time, test RRMSE / NLPD / CRPS / coverage
it, loss, theta = run.trace(run.selected)
run.prediction("test_mean")             # the selected model's test predictions (scaled y)
run["theta_final"], run.hyper_labels     # restarts x hyperparameters
summarize_runs(glob.glob("runs/*.gprun"))  # one row per file, for tables across seeds
```

The array list is in `runfile.py`'s docstring. Turning the switch off gives a script that uses only GPplus.

## Transforms

Defaults: inputs min-max to [-1, 1], output standardized (mean 0, std 1). Any variable can be
switched to: none, [-1, 1], [0, 1], standardize, log (with a shift slider, for log-normal data),
Yeo-Johnson power (λ slider), or Beta CDF warping (a and b sliders, inputs only). Categorical and
fidelity columns are one-hot encoded and never transformed; a numeric column that looks
categorical (text, or a few whole-number codes) gets a warning if you treat it as continuous.

## Kernel composer

The Covariance tab starts with the kernel composer. The box always shows the kernel the model uses; at
start that is GP+'s default, σ² × RBF (`LogScaleKernel(GaussianKernel)`). Drag kernels (RBF, power
exponential, periodic, cosine), the output scale σ², operators (+ − × ÷) and brackets into the box, or
click them to add at the end. Drag a chip to move it, or onto "drop to remove". Click a kernel in the box to
pick the inputs it looks at (empty means all continuous inputs), its ARD switch and, for the power
exponential, its power. "Examples" loads common shapes, and "Back to the picked kernel" undoes the composing.

σ² is a learnable output scale (10^s) and multiplies whatever it sits in a product with: σ² × RBF +
σ² × Periodic gives each term its own variance; a kernel with no σ² has its variance fixed at 1.

Below the box the GUI writes the kernel out with GP+'s log10 parameters (ω for lengthscales, ρ for periods,
s for output scales) and the model y = f(x) + ε. The equations are typeset by a bundled copy of KaTeX
(`static/katex`, MIT license), so they work offline with nothing extra to install.

Sums and products of kernels are kernels, so GP+ trains them, and the exported script builds them with
`active_dims` and GPyTorch's `+` and `*`. A difference or quotient is not a valid covariance in general:
the heatmap previews it, and the line under the heatmap reports the smallest eigenvalue of K, which turns
negative as soon as it stops being a covariance. Training and export are blocked for those, with a message
saying why. Categorical and source variables still go through GP+'s MVMF kernel, with the composed kernel
as its continuous part.

## Settings and verbosity

The **Verbose** menu in the Console header (0 Silent, 1 Warnings only, 2 Progress, 3 Everything) and the
gear at the top right set the same thing; settings are saved in `~/.gpplus_gui/settings.json`. **GPplus
verbosity** sets how much GPplus prints in every script the GUI starts (builder runs and benchmark
jobs, in the main process and in every restart's worker process); the badge next to the gear shows it.

| Level | What GPplus prints |
| --- | --- |
| Silent | nothing |
| Warnings (default) | failed restarts, raised jitter, a best loss only one restart reached, an unconverged best restart, hyperparameters at the top of their range, NaN predictions |
| Progress | plus one line per restart (loss, iterations, time, stop reason), one per fit (best restart, how many restarts reached it) and each model's test RRMSE / NIS |
| Info | plus setup messages (device, parallel workers, defaults filled in) |
| Debug | plus one line per optimizer iteration |

The GUI passes the level as the environment variable `GPPLUS_VERBOSITY`, and generated scripts read it
(run on their own they use warnings). With the GPplus from the `gpplus-monitoring` patches, the script
calls `gpplus.set_verbosity`, which also reaches the restarts' worker processes and adds the progress
lines. With an older GPplus (such as 0.1.0.0) the script sets GPplus's logger in the main process only:
warnings and messages printed there follow the level, restarts in worker processes do not, and
"Progress" shows what GPplus logs at info level.

## Benchmarks

**Benchmarks** in the header reruns the paper's experiment scripts (the GP-vs-TabPFN-vs-GPyTorch
repository) from the GUI and shows every fit while it trains.

The GUI does not copy the experiments. It asks the repository for the job list its own runner would start
(`run_all.py --rerun --list-jobs`), and starts each job the same way that runner does: one process per job,
`run_all.py --job-file`, the same result folders, `failures.jsonl` and `FAILED.txt` on errors and timeouts.
So a run from the GUI and a run from the command line write the same files, and the Results tab reads both.

1. In Settings, set the repository folder (Find looks next to the GUI, in the working folder and in
   `~/Repos`) and the Python of the experiments environment (the repository asks for its own; blank uses
   the GUI's Python).
2. Load jobs, then pick the slice: section (benchmarks, log-scale target, 1D examples), problem, model
   (GP+, GP+ power exponential, GP+ LOO, GPyTorch, TabPFN 2.0 / 2.5), training size and noise.
   Runs per job is 10 in the paper; fewer is a quick check. Skip finished jobs skips a job whose result file
   already holds at least that many runs. Save to another folder keeps test runs out of
   `regression_new_results`.
3. Run selected. Skip job stops the current job and goes on; Stop ends the queue.

**Live tab** (the running job, or any job you click in the list; finished jobs replay from their saved
events): loss of every restart of the current fit as it trains (loss minus the lowest so far, log scale; the
best restart in red), the final loss by restart (red: reached the best), test RRMSE and NIS of each run next
to the paper's archived run with the same seed, and GPplus's warnings grouped by message. Runs reuse the
paper's seeds, so the points should sit on top of each other: "Largest per-run difference" says how close
they are.

**Results vs paper**: one row per selected job, median RRMSE and NIS of this run against the archived run in
`*_original_results` (cut to the same runs), the largest per-run difference and training time per run.

**Job console**: the job's own output, at the chosen verbosity. Each job's log, its live events
(`<label>.monitor/`) and its job file stay in `<results>/_jobs/`.

How watching works: with `GPPLUS_MONITOR_DIR` set, GPplus writes JSON lines to `<pid>.jsonl` there, one
file per process (`gpplus/monitor.py`: `fit_start`, `restart_start`, `iter`, `restart_end`, `fit_end`,
`eval`, `log`). Rows are buffered and written at most every 0.5 s, so the cost is a list append per
iteration. Experiment scripts can add their own events with `gpplus.monitor.emit("note", text=...)`.
GPyTorch fits report their test scores only; TabPFN reports its scores per run.

Other suites (Bayesian optimization, calibration, operator learning) plug in as a subclass of
`benchmark.Suite` with `list_jobs`, `command` and `archive_dir`, added to `benchmark.SUITES`.

## Screenshots

<details open>
<summary>Click to fold the screenshots</summary>

**Start page: new model, open, experiments, examples to try, recent files, what is new.**

![Start page: new model, open, experiments, examples to try, recent files, what is new.](docs/screenshots/start_page.png)

**Command palette (Ctrl+K): every action by name, with its shortcut.**

![Command palette (Ctrl+K): every action by name, with its shortcut.](docs/screenshots/command_palette.png)

**Experiment explorer (Ctrl+B): saved experiments with their scores; open, compare, draw over the shown run.**

![Experiment explorer (Ctrl+B): saved experiments with their scores; open, compare, draw over the shown run.](docs/screenshots/experiment_explorer.png)

**Data inspector (Ctrl+I): the rows (sortable, filterable) and every column's type, missing values and range.**

![Data inspector (Ctrl+I): the rows (sortable, filterable) and every column's type, missing values and range.](docs/screenshots/data_inspector.png)

**Predict on a new data file: same preprocessing, mean / std / 95% interval in original units, CSV export.**

![Predict on a new data file: same preprocessing, mean / std / 95% interval in original units, CSV export.](docs/screenshots/predict_new_data.png)

**Table designer: pick the metric columns and their order; CSV, Markdown or LaTeX (booktabs).**

![Table designer: pick the metric columns and their order; CSV, Markdown or LaTeX (booktabs).](docs/screenshots/table_designer.png)

**The GP as matrices (Covariance view): X and the hyperparameters give K, f and y; one prediction x* to y-hat.**

![The GP as matrices (Covariance view): X and the hyperparameters give K, f and y; one prediction x* to y-hat.](docs/screenshots/matrix_diagram.png)

**Studies > Set up a comparison study: kernels x restarts x optimizers x losses, plus baselines.**

![Studies > Set up a comparison study: kernels x restarts x optimizers x losses, plus baselines.](docs/screenshots/comparison_study.png)

**Settings: search box, custom test metrics, export / import / reset.**

![Settings: search box, custom test metrics, export / import / reset.](docs/screenshots/settings_search.png)


**Builder, 1. Data: load a file or generate a test problem; the data matrix and per-column histograms.**

![Builder, 1. Data: load a file or generate a test problem; the data matrix and per-column histograms.](docs/screenshots/builder_data.png)

**Builder, 2. GP setup: kernel, mean and likelihood; the Covariance view shows the kernel matrix with sliders.**

![Builder, 2. GP setup: kernel, mean and likelihood; the Covariance view shows the kernel matrix with sliders.](docs/screenshots/builder_kernel.png)

**Kernel composer: drag kernels, output scales and operators to build sums and products.**

![Kernel composer: drag kernels, output scales and operators to build sums and products.](docs/screenshots/builder_composer.png)

**Inits, priors & constraints: where each restart starts and the bounds of each hyperparameter.**

![Inits, priors & constraints: where each restart starts and the bounds of each hyperparameter.](docs/screenshots/builder_inits.png)

**Builder, 3. Trainer setup: optimizer, restarts, narrow / wide starts and restart averaging.**

![Builder, 3. Trainer setup: optimizer, restarts, narrow / wide starts and restart averaging.](docs/screenshots/builder_trainer.png)

**Projects: Save, Save as and Open (.gpplus.json).**

![Projects: Save, Save as and Open (.gpplus.json).](docs/screenshots/projects_open.png)

**Studies (in progress): compare models on datasets with the same splits; one results table.**

![Studies (in progress): compare models on datasets with the same splits; one results table.](docs/screenshots/studies_results.png)

**Benchmarks (in progress): your own benchmarks of built-in test problems are in Studies; paper reruns need the experiments repository.**

![Benchmarks (in progress)](docs/screenshots/benchmarks.png)

**(?) Help & Support > How to use: step-by-step guides and help for every page.**

![(?) Help & Support > How to use: step-by-step guides and help for every page.](docs/screenshots/help_guide.png)

**(?) Report / ask: bug reports, feature requests, questions; opens a filled-in GitHub issue.**

![(?) Report / ask: bug reports, feature requests, questions; opens a filled-in GitHub issue.](docs/screenshots/report_form.png)

**(?) About: versions, and what the installed GP+ supports.**

![(?) About: versions, and what the installed GP+ supports.](docs/screenshots/about.png)

**Settings: verbosity, session, tickets, benchmarks, runs and layout.**

![Settings: verbosity, session, tickets, benchmarks, runs and layout.](docs/screenshots/settings.png)

**Night mode (sun / moon button in the header).**

![Night mode (sun / moon button in the header).](docs/screenshots/night_mode.png)

</details>

## Headless studies (no GUI)

`python -m gpplus_gui.headless my.study.json [--shard k/n] [--collect]` runs a study's jobs like the Studies page,
but also keeps every GP+ fit's `.gprun` and model files, for the Training view; the Studies page then reads the
finished jobs. `headless.import_rows` brings results made elsewhere into the same table.

## Code layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the module map, how a change flows through the app, and how to
add a metric, a plot, a command, a kernel or a setting. In short: `spec.py` holds every builder choice,
`codegen.py` turns it into the script, `recording.py` / `runfile.py` / `experiment.py` are the saved files,
`app.py` + `page_*.py` (sharing `pagecommon.py`) are the window, `shell.py` the commands, shortcuts and status bar.

## Tests

```bat
pip install pytest
pytest
```

`tests/test_adapter.py` checks the GUI against the installed GPplus; run it after updating GPplus.
`tests/test_codegen.py` runs generated scripts end to end and checks that their preprocessing
matches what the GUI previews. `tests/test_benchmark.py` runs the benchmark queue against a stand-in
experiments repository (no GPplus needed).

## Planned

**Data-informed priors** (not built yet; for the loss / prior editor and for the restarts' initial ranges):
noise prior from the data (std of the output, or the variance of replicates at repeated inputs); lengthscale
priors from the input ranges or from quantiles of pairwise distances between training inputs; output scale
prior from the output variance; and the same numbers as starting ranges for the hyperparameter initializations.
