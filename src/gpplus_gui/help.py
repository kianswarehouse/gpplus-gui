"""How-to text for each page and builder step, the "How to use this tab" panels, and "In progress" markers.

``SECTIONS`` holds the text (markdown). :func:`how_to` puts a collapsed "How to use this tab" panel at the top of a
page or step; the Help & Support dialog (:mod:`gpplus_gui.support`) shows every section in full. :data:`IN_PROGRESS`
lists the parts that still change, each shown with :func:`in_progress`.
"""

from __future__ import annotations

from nicegui import ui

SECTIONS: dict[str, dict] = {
    "overview": {
        "title": "What GP+ GUI does",
        "text": """
GP+ GUI builds, trains and inspects Gaussian process (GP) models made with **GP+**, without writing code, and
writes the Python script for every model so you can run it yourself.

The header has three pages:

* **Builder**: one model at a time. Load data, choose the kernel and the training settings, press **Run**, and
  look at how every restart trained. Most work starts here.
* **Studies** *(in progress)*: compare several models on several datasets in one table (RRMSE, NIS, time), with the same splits for
  every model.
* **Benchmarks** *(in progress)*: rerun the experiment scripts of the GP+ paper's repository and compare with the
  archived results.

**Save** keeps the whole setup as a `.gpplus.json` project; **Code** shows the generated script; the gear opens
Settings. The **(?)** button opens this help and the form to report a bug or ask a question.
""",
    },
    "data": {
        "title": "Builder, step 1: Data",
        "text": """
1. **Load**: a CSV, Excel, `.npy` or `.npz` file (Browse..., drag it onto the drop box, or type the path), or
   *generate a test problem* (wing, borehole, sine, ...) to try things out.
2. **Variables**: pick the output column (y) and the inputs. Inputs can be continuous, categorical or a
   fidelity / source column.
3. **Preprocessing**: scaling and transforms per column, and how the test set is chosen: a random fraction, or
   a column that labels train / test rows or folds (each fold is then trained and scored in turn).
4. **Several outputs** (Variables, switch at the top): model two or more output columns together with GP+'s
   multi-output GP (MTGPR). Every output shares the kernel on the inputs, Kx, and a learned T × T matrix
   B = W Wᵀ + diag(v) says how the outputs are correlated, so the covariance of all training values is K = B ⊗ Kx
   (2. GP setup > Covariance shows it). *Output correlation rank* is the number of columns of W: 1 ties the outputs
   to one shared latent function, higher is freer. Each output gets its own transform and its own test scores;
   the Training view has an *Output shown* menu, tables list one row per output, and summaries give the outputs'
   mean. For now it takes continuous inputs only, a constant mean, GP+'s starting values and MLE (the app says
   when a setting is not used).

The right side shows the data: tables, histograms and scatter plots. **Open editor** shows this step's settings on
the right instead of in the side column.
""",
    },
    "gp": {
        "title": "Builder, step 2: GP setup",
        "text": """
* **Kernel composer**: drag kernels (RBF, Matern, Periodic, ...), output scales σ² and operators (+, ×) into the
  box to build the covariance, e.g. `σ² × RBF + σ² × Periodic`. Click a kernel in the box to choose its inputs,
  one lengthscale per input (ARD), and whether GP+ stores its hyperparameters as log10 values (GP+'s default) or as
  plain values. Kernels and options the installed GP+ lacks are not shown; the line *More options are
  available with a newer GP+* lists them and how to get them.
* **Mean and likelihood**: constant or zero mean; GP+'s Gaussian likelihood with log10 noise.
* Right side: **Covariance** (the kernel matrix and samples from the prior, with sliders for the hyperparameters),
  **Model structure** (the GP+ model as built) and **Inits, priors & constraints** (where each restart starts, the
  bounds, and priors when the loss uses them, e.g. MAP).
""",
    },
    "trainer": {
        "title": "Builder, step 3: Trainer setup",
        "text": """
* **Optimizer**: L-BFGS (GP+'s default) or Adam, with their settings, and the number of restarts (each starts
  from different hyperparameters; the one with the lowest loss is kept).
* **Loss**: MLE (marginal likelihood), MAP (adds the priors), leave-one-out, or kernel flows (marked *,
  experimental: they may not be working correctly in the current build).
* **Train and export**: writes the script and runs it (the **Run** button in the bar does the same). With
  *Save training history* on, every restart's path is saved in a `.gprun` file for the Training view.
* Hardware: CPU or GPU, precision, parallel workers.
""",
    },
    "training": {
        "title": "Builder: Training view and Results",
        "text": """
After a run (or **Browse...** to any `.gprun` file) the Training view shows:

* **Run info**: selected restart, loss, train time (without logging), logging time, test RRMSE / NIS / coverage.
* Plots: loss against iteration for every restart (the selected one in red), hyperparameters along each path,
  test scores against iteration, predicted against true, z-scores, and more. Drag plots to reorder them, X to hide
  them, the gear for their style.
* Opening one fold of a fold run loads all folds. **Results** (in the bar) opens this view; **Runs** lists this
  session's runs with their test scores, to show or compare them.
""",
    },
    "studies": {
        "title": "Studies (in progress): compare models across datasets",
        "text": """
*Studies is still a work in progress: it works, but its layout and options may change.*

**What a study is:** a list of **datasets** × a list of **models** × a number of **random splits** (train/test). The
study runs every combination as a queue, one fit at a time, with the same splits, transforms and scores for every
model, and fills one comparison table: median and spread of RRMSE and NIS, coverage and time per dataset and model.

**When to use it:** use the Builder to design and understand one model; use a study when you want to know which
of several models (GP+ setups, or others such as a mean predictor or TabPFN) does best, and how consistently.

**How:**

1. Name the study and set **Random splits** (train/test splits per dataset) and the first split seed.
2. **Datasets**: *Add the Builder's data* (with its roles, transforms and split), or add files by path. A file
   with a train/test or fold column uses those labels.
3. **Models**: *Add the Builder's GP setup* takes the Builder's current model (change it in the Builder and add it
   again for the next model), or add an external model (mean predictor, TabPFN, ...) or your own Python model.
4. **Run study**. Finished jobs are kept in the output folder, so a stopped study resumes: they
   are read back without training again unless *Rerun finished jobs* is on.
5. **Results** shows the comparison table; **Every fit** one row per split or fold; **Console** the jobs' output.

A study is saved as a `.study.json`; the same file runs without the GUI with `python -m gpplus_gui.headless`.
""",
    },
    "benchmarks": {
        "title": "Benchmarks (in progress)",
        "text": """
*Your own benchmark, no repository needed:* Studies > Add a dataset > **Generated test problems**: pick test
functions (wing, borehole, sine, Ackley, ...), training sizes, noise levels and seeds; each combination becomes a
dataset with a fixed test set, and every model in the study is fitted and scored on all of them.

Reruns the experiment scripts of the GP+ paper's repository exactly as its runner does (same jobs and seeds), then
compares the new results with the archived ones in **Results vs paper**.

1. Point Settings (gear) to the experiments repository.
2. **Load** the jobs, pick a slice, and **Run**. **Live** shows the running job's restarts.

This page still changes: the job list, the comparison table and the output folders may change in later versions.
""",
    },
}

# Parts that still change: (where, what is unfinished). Shown with in_progress() and listed in the help.
IN_PROGRESS = {
    "studies": "The Studies page is still being worked on: it works, but its layout and options may change.",
    "benchmarks": "The Benchmarks page is still being worked on: the job list, comparisons and output folders may change.",
    "data_priors": "Data-informed priors are not available yet.",
    "multi_output": "Multi-output models are new: continuous inputs, a constant mean, GP+'s starting values and MLE "
                    "only; no per-restart test curves yet.",
    "metric_rules": "Custom metric rules for the Results table are not available yet.",
    "average_view": "With restart averaging on, the Training view still shows the restarts and the selected one; the "
                    "averaged scores are in the console and the study results.",
}


# Pictures shown under a help section (static/help/*.webp, from the README screenshots): key -> [(file, caption)].
PICTURES = {
    "data": [("builder_data", "1. Data: the table as a heat map, one column per input")],
    "gp": [("builder_kernel", "2. GP setup: the kernel and its prior covariance"),
           ("builder_composer", "The kernel composer and the kernel written out")],
    "trainer": [("builder_trainer", "3. Trainer setup: optimizer, restarts, recording")],
    "training": [("training_view", "The Training view after a run")],
    "studies": [("studies_results", "Studies: one row per dataset and model")],
    "benchmarks": [("benchmarks", "Benchmarks")],
    "settings": [("settings", "Settings")],
    "model": [("builder_kernel", "Kernel and covariance"), ("builder_inits", "Inits, priors and constraints")],
    "projects": [("projects_open", "Opening a project")],
    "runs": [("training_view", "The Training view: Predict, Table and per-plot export are in its toolbar")],
}


def pictures(key: str) -> None:
    """The section's pictures (if any), small, each with a caption."""
    from .composer import STATIC

    for name, caption in PICTURES.get(key, []):
        with ui.column().classes("gap-0 items-center w-full my-1"):
            ui.image(f"{STATIC}/help/{name}.webp").classes("rounded border").style("max-width: 760px; width: 100%")
            ui.label(caption).classes("text-xs text-grey-7")


def how_to(key: str) -> None:
    """A collapsed "How to use this tab" panel with ``SECTIONS[key]``."""
    sec = SECTIONS[key]
    with ui.expansion("How to use this tab", icon="help_outline", value=False) \
            .classes("w-full gp-howto").props("dense header-class='text-caption text-primary'"):
        ui.markdown(sec["text"]).classes("text-sm")


def in_progress(key: str, dense: bool = False) -> None:
    """An orange "In progress" banner with the note for ``key``."""
    with ui.row().classes("items-center no-wrap gap-2 w-full rounded px-2 py-1 gp-wip") \
            .style("background:#fff4e5;border:1px solid #f0b46a"):
        ui.badge("In progress", color="orange").props("rounded")
        if not dense:
            ui.label(IN_PROGRESS[key]).classes("text-xs text-grey-9")


PLANNED = {
    "comparison": (
        "Trained models and studies",
        "The guided setup (button above) makes the model grid from the Builder's setup: kernels x restarts x "
        "optimizers x losses, plus baselines (TabPFN, scikit-learn GP, random forest, a neural network, the mean). "
        "Already-trained models are compared without refitting in Experiments > Compare in a table (a study refits "
        "every model on its own splits, so a model trained on other rows would not be scored fairly there).",
    ),
}


def planned(key: str) -> None:
    """A grey "Planned" card: a feature that is designed but not built yet."""
    title, text = PLANNED[key]
    with ui.row().classes("items-start no-wrap gap-2 w-full rounded px-2 py-1 gp-soft") \
            .style("border:1px dashed #9aa1ab"):
        ui.badge("Planned", color="grey-7").props("rounded")
        with ui.column().classes("gap-0"):
            ui.label(title).classes("text-xs font-medium")
            ui.label(text).classes("text-xs text-grey-7")


def more_options_line() -> None:
    """One small line when the installed GP+ lacks options (they are hidden); click for what and how."""
    from . import capabilities as caps

    gone = caps.missing()
    if not gone:
        return

    def show():
        with ui.dialog() as d, ui.card().classes("w-[36rem] max-w-full"):
            ui.label("More options with a newer GP+").classes("text-h6")
            ui.label("The installed GP+ does not have these, so the GUI does not show them:").classes("text-sm")
            for g in gone:
                ui.label("- " + g).classes("text-sm")
            ui.label(caps.UPGRADE_HELP).classes("text-xs font-mono whitespace-pre-line mt-2")
            ui.button("Close", on_click=d.close).props("flat")
        d.open()

    ui.label("More options are available with a newer GP+").classes("text-xs text-primary cursor-pointer") \
        .on("click", show).tooltip("Click to see what is missing and how to get it")


# Step-by-step walkthroughs, in the order a new user needs them (shown first in (?) > How to use).
WALKTHROUGHS: dict[str, dict] = {
    "settings": {
        "title": "1. Changing GUI settings",
        "text": """
1. Click the **gear** (top right) to open Settings.
2. **GPplus verbosity**: how much GP+ prints in the console for every run (Silent, Warnings, Progress, Info,
   Debug). Warnings is the default.
3. **Session**: bring the last session back when the app starts, and warm GP+ up in the background so the first
   run is not slower.
4. **Help & Support**: the GitHub repository tickets go to (blank = the GUI's own repository).
5. **Runs**: keep a copy of every run in the project folder (`runs/<model>/`), how many to keep, and whether the
   Runs menu can draw one run over another.
6. **Layout**: builder steps as stacked sections or a stepper, sub-sections as dropdowns or tabs, where the console
   sits, the code panel, density and text size. **Save** applies it (the page reloads).

Training-history detail is set per model, not in Settings: Trainer setup > Train and export > *Save training
history* and *keep every n-th iteration* (`record_every`; 5 makes runs and files smaller).
""",
    },
    "model": {
        "title": "2. Setting up and training a model",
        "text": """
1. **Data** (1. Data > Load): open a CSV / Excel / `.npy` file, or *generate a test problem* (e.g. wing, 10
   inputs) to try things out.
2. **Inputs and output** (Variables): pick the output column (y); every other column is an input unless you
   switch it off. Mark categorical columns as categorical.
3. **Preprocessing**: inputs are scaled to [-1, 1] and y is standardized by default. Choose the test set: a random
   fraction (20% by default) or a column that labels train / test rows or folds.
4. **Kernel** (2. GP setup > Kernel): the default is σ² × RBF with one lengthscale per input. *Compose a kernel*
   lets you build sums and products, e.g. σ² × RBF + σ² × Periodic. Kernels your GP+ lacks are not shown (see *More options are available with a
   newer GP+*).
5. **Mean and likelihood**: a constant mean and GP+'s Gaussian likelihood are the defaults.
6. **Inits, priors & constraints**: where each restart starts and the bounds of each hyperparameter. Priors are
   used only with a loss that includes them (MAP and the others; not MLE).
7. **Trainer** (3. Trainer setup): L-BFGS with 16 restarts by default. With a newer GP+ you also get narrow / wide
   starts and restart averaging. **Loss**: MLE by default (kernel flow losses are experimental, marked *).
8. **Run** (green button): the GUI writes the script, runs it and shows the Training view. The console shows the
   output; **Code** shows the script.

*Make your own:* combine the built-in kernels in the composer; set your own start values, priors and bounds in
Inits, priors & constraints. Your own kernel classes are planned (today: edit the exported script).
""",
    },
    "projects": {
        "title": "3. Projects and experiments: save, open, switch",
        "text": """
* An **experiment** (`.gpexp`) is the easiest way to keep a problem: one file with the data setup, the GP model,
  the trainer settings, **a copy of the data** and **the trained model** with its whole training history (every
  fold's run after a multi-fold run). Opening one shows its results in the Training view **without retraining**.
  * Save one with **Save > Save experiment...** (name and optional notes). It goes to the project folder's
    `experiments` subfolder; saving again under the same name replaces it.
  * **Experiments** (header) lists them with their model, data and test scores. **Open**, **rename**,
    **duplicate** (to try a variation) or **delete** (moved to `experiments/.trash`, so you can get it back).
    **Import...** copies an experiment someone sent you into the folder.
  * The file is a plain zip: `experiment.json` (all settings), `data.csv` and `runs/*.gprun`, so it can be read
    without the GUI (`gpplus_gui.experiment.read_info` / `unpack`).
* A **project** (`.gpplus.json`) is lighter: it keeps the data file's path (not a copy) and every setting of the
  builder, but no trained model.
* **Save** writes it to its file (the first time it asks for a folder and a name). The arrow next to Save gives
  **Save as...**: pick a folder and a new name.
* **Open** lists the projects in the project folder and recent ones, or Browse... to any `.gpplus.json`.
* **New** starts over with no data. The last session also comes back by itself when the app starts (Settings >
  Session).
""",
    },
    "runs": {
        "title": "4. Models and runs: save, export and import",
        "text": """
* **Predict on new data**: Training view > **Predict** (or Ctrl+Shift+E). Pick a CSV / Excel file with the same
  input columns; the trained model predicts each row (mean, std and 95% interval, in original units) with the
  training preprocessing. If the file also has the output column, RRMSE and coverage are shown. **Export CSV**
  saves the table in the project folder's `predictions` subfolder. New categorical levels are refused with a message.
* Every run writes, in the project folder: the script, `<model>.gprun` (the trained model and every restart's
  history; with *Save training history* on) and `<model>_model.pth` (trained weights). With a newer GP+ it also
  writes `<model>_model.json` (the whole model, `gpplus.load_model`).
* **Open a run later**: Training view > Browse... to a `.gprun`. **Runs** (bar) lists this session's runs; with
  Settings > Runs > *keep a copy* on, older runs can be reopened and overlaid.
* **Export the code**: Trainer setup > Train and export > *Script (.py)* or *Notebook*; or **Code** > copy. The
  script runs on its own with GP+ installed.
* **Export tables**: results tables have **Export** > Download CSV, Copy as Markdown, Copy as LaTeX. Plots have a
  download button in their toolbar.
* **In Python**: `from gpplus_gui.runfile import load_run; run = load_run("my_gp.gprun")` gives the restarts,
  hyperparameter paths and test predictions as numpy arrays.
* *In progress:* predicting with a trained model on a new data file inside the GUI (use the exported script).
""",
    },
    "trainer": {
        "title": "5. Reading the trainer info (Training view)",
        "text": """
* **Run info** boxes: the selected restart (lowest final loss), its training loss, iterations, how many restarts
  reached the best loss (agreement), **Train time** (training only, without logging), optimizer time over all
  restarts, recording time, **Logging time** (recording + saving: test curves, kernel flow, writing the file),
  logged iterations and the run file size, then the test scores.
* **Loss vs iteration**: every restart's loss above the best final loss (log scale); the selected one in red. Many
  restarts ending at the same loss is a good sign.
* **Hyperparameters vs iteration**: how each lengthscale, scale and noise moved. A noise at its lower bound warns
  that intervals may be too narrow.
* **Test RRMSE / NIS vs iteration**: test scores along each restart's path (computed after training; never used to
  pick the restart).
* **Final values of every restart**, **predicted vs true**, **z-scores**: compare restarts and check calibration.
* Drag plots to reorder, X to hide, gear for style; **Show and order** brings hidden ones back.
""",
    },
    "metrics": {
        "title": "6. Test metrics, and making your own",
        "text": """
All scores are on the test rows, in the original units of y; lower is better unless noted.

* **RRMSE**: RMSE divided by the standard deviation of the test y. 0 is perfect; 1 is no better than predicting
  the mean. Below 0.1 is usually a good fit.
* **NIS**: interval score of the 95% interval (its width, plus a penalty for points outside it), divided by the
  std of the test y. It rewards intervals that are narrow *and* honest.
* **95% coverage**: share of test points inside the 95% interval; close to 95% is well calibrated.
* **RMSE, MAE, R²** (higher is better), **NLPD** (negative log predictive density), **NCRPS**, **std of
  z-scores** (1 = calibrated): available in the Results tables (choose columns).
* Where: Run info, the Runs menu, the Results tables (Builder and Studies), `scores.jsonl` in study folders.

*Make your own:* write a function in a .py file the GUI can import (e.g. in the project folder):

```python
# my_metrics.py
import numpy as np
def mape(y_true, mean, std):  # numpy arrays of the test rows, original units
    return float(np.mean(np.abs((mean - y_true) / y_true)))
```

then add a line to **Settings > Custom test metrics**: `MAPE = my_metrics:mape lower`. It becomes a column of the
results table and the table designer (group *Custom*); `lower` / `higher` says which is better (for bold best).
""",
    },
    "studies_how": {
        "title": "7. Studies (in progress): compare models across datasets",
        "text": """
**What for:** to see which of several models works best, and how consistently, on several datasets with the same
splits. Use the Builder to design one model; use a study to compare finished ones.

**Quick example (a few minutes):**
1. In the Builder, generate the *wing* test problem (1. Data > Load > generate a test problem), keep the default
   model and Run once to check it works.
2. Open **Studies**. Set *Random splits* to 2.
3. **Datasets** > *Add the Builder's data*.
4. **Models** > *Add the Builder's GP setup*. Back in the Builder change the kernel (e.g. Matern) and add it again
   with a new name. Add the external model *Mean of the training y (baseline)*.
5. **Run study**. Each job runs in turn (Console tab shows them).
6. **Results** shows one row per dataset and model: median RRMSE and NIS (with spread), coverage, time; the best
   median RRMSE per dataset is bold. **Every fit** lists each split.

*Make your own comparison model:* a Python function `make_model(**kwargs)` returning an object with `fit(X, y)` and
`predict(X)` (returning the mean, or `(mean, std)`); add it under Models as `my_module:make_model`.
The same study file runs without the GUI: `python -m gpplus_gui.headless my.study.json`.
""",
    },
    "bench_how": {
        "title": "8. Benchmarks (in progress): rerun the paper's experiments",
        "text": """
**What for:** to rerun the GP+ paper's experiment scripts exactly as their repository does (same jobs, seeds and
result files) and compare the new results with the archived ones.

**Needs** the experiments repository (*GP-vs-TabPFN-vs-GPyTorch*) on your computer. Without it this page can only
show that the repository is missing; use Studies instead.

**With it:**
1. Settings (gear) > Benchmarks: point to the repository folder (and a Python if it needs a different one).
2. Benchmarks page: choose the suite (Regression), **Load jobs**, pick a slice, **Run**.
3. **Live** shows the running job's restarts; **Results vs paper** compares medians with the archived runs.
""",
    },
}


if not __import__("gpplus_gui.capabilities", fromlist=["KERNEL_FLOWS"]).KERNEL_FLOWS:  # this build hides Kernel Flows
    _KF_TEXT = [(", or kernel flows (marked *,\n  experimental: they may not be working correctly in the current build).", "."),
                (" (kernel flow losses are experimental, marked *)", ""),
                ("test curves, kernel flow, writing the file", "test curves, writing the file")]
    for _d in (SECTIONS, WALKTHROUGHS):
        for _sec in _d.values():
            for _a, _b in _KF_TEXT:
                _sec["text"] = _sec["text"].replace(_a, _b)
