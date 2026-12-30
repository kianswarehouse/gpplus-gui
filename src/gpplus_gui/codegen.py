"""Turn a ModelSpec into one runnable, readable GPplus script.

The generated script is the real product of the builder: the GUI runs it (in its own
process) and you can also copy it into your own projects. It only uses the public
GPplus API plus numpy / pandas / torch, and it repeats the exact preprocessing
formulas of ``preprocess.py`` so the GUI preview and the script agree.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Optional

import inspect

from . import capabilities as caps
from . import folds as F
from . import hyper as H
from . import transforms as T
from .spec import KERNELS, OBJECTIVES, ModelSpec, workers_formula
from .transforms import TRANSFORMS


def _py(value) -> str:
    """Python literal for a value (paths as raw strings so Windows backslashes survive)."""
    if isinstance(value, str) and ("\\" in value or "/" in value):
        if not value.endswith("\\") and '"' not in value:
            return f'r"{value}"'
    return repr(value)


def _kernel_lines(spec: ModelSpec) -> list[str]:
    from . import kernel_expr as E

    k = spec.kernel
    cont = spec.continuous
    lines = []
    base = "None"
    outer_scale = bool(k.output_scale) and not cont
    if cont:
        tree = E.parse(k.tokens())  # output scales are σ² tokens in the expression
        if isinstance(tree, E.Scale) and (spec.uses_mvmf or isinstance(tree.child, E.Leaf)):
            tree, outer_scale = tree.child, True  # σ² × (whole kernel): wrap it below, as GP+'s examples do
        scaled = tree
        single = isinstance(tree, E.Leaf) and not tree.token.get("inputs")
        if single:
            base = E.leaf_code(tree, cont)[0]
        else:
            eq = E.plain(k.tokens())
            lines.append(f"    # Composed kernel on the continuous inputs: k = {eq}  (active_dims index CONTINUOUS)")
            names = {}
            for lf in E.leaves(tree):
                call, comment = E.leaf_code(lf, cont)
                names[lf.number] = f"k{lf.number}"
                lines.append(f"    k{lf.number} = {call}  # {comment}")
            expr = E.code_expr(scaled, names)
            if spec.uses_mvmf:
                lines.append(f"    cont_kernel = {expr}")
                base = "cont_kernel"
            else:
                lines.append(f"    kernel = {expr}")

    if spec.uses_mvmf:
        lines.append("    # MVMF kernel: continuous kernel x categorical kernel x source kernel (on learned latent maps)")
        lines += [
            "    kernel = gpplus.kernels.MVMFKernel(",
            "        cont_cols=cont_cols or None,",
            "        cat_cols=cat_cols or None,",
            "        source_cols=source_cols or None,",
            f"        cont_kernel={base},",
            f"        z_dim={int(k.z_dim)},",
            "    )",
        ]
    elif base != "None":
        lines.append(f"    kernel = {base}")
    if outer_scale:
        lines.append("    kernel = gpplus.kernels.LogScaleKernel(kernel)  # adds a learnable output scale (log10)")
    return lines


def _kernel_title(spec: ModelSpec) -> str:
    if spec.kernel.custom:
        from .kernel_expr import plain

        return "composed (" + plain(spec.kernel.tokens()) + ")"
    return KERNELS[spec.kernel.kind]


def _used_transforms(spec: ModelSpec) -> tuple[list[str], str]:
    pp = spec.preprocess
    kinds = []
    for name in spec.continuous:
        k = pp.transform_for(name)[0]
        if k not in kinds:
            kinds.append(k)
    y_kind = pp.transform_for(spec.output, is_output=True)[0]
    if y_kind not in kinds:
        kinds.append(y_kind)
    return kinds, y_kind


def _made_folds(spec: ModelSpec) -> Optional[F.FoldSpec]:
    """The test set + folds GP+ GUI added to the table, when its label column is the one in use."""
    fs = F.FoldSpec.from_dict(spec.data.folds)
    return fs if fs is not None and spec.split_column == fs.column else None


def _transform_helpers(spec: ModelSpec) -> list[str]:
    """Copy the transform functions this model uses, verbatim from transforms.py."""
    kinds, y_kind = _used_transforms(spec)
    lines = ["", "# ============================================================================",
             "# Transforms: each fits on training values and returns (train, test, state)",
             "# ============================================================================"]
    for k in kinds:
        lines += [""] + inspect.getsource(getattr(T, f"t_{k}")).rstrip().splitlines() + [""]
    lines += [""] + inspect.getsource(getattr(T, f"inv_{y_kind}")).rstrip().splitlines() + [""]
    lines += ["", "FORWARD = {" + ", ".join(f"{k!r}: t_{k}" for k in kinds) + "}"]
    lines += ["INVERSE = {" + f"{y_kind!r}: inv_{y_kind}" + "}", ""]
    return lines


def _load_lines(spec: ModelSpec) -> list[str]:
    suffix = Path(spec.data.path or "data.csv").suffix.lower()
    if suffix in (".csv", ".txt"):
        return ['    df = pd.read_csv(DATA_PATH, header=HEADER_ROW, sep=None, engine="python")']
    if suffix == ".tsv":
        return ['    df = pd.read_csv(DATA_PATH, header=HEADER_ROW, sep="\\t")']
    if suffix in (".xlsx", ".xls"):
        return ["    df = pd.read_excel(DATA_PATH, sheet_name=SHEET if SHEET else 0, header=HEADER_ROW)"]
    # numpy files: same column naming as the GUI (2D array "x" -> x0, x1, ...; 1D array "y" -> y)
    lines = ["    def stack(arrays):", "        cols = {}"]
    lines += [
        "        order = lambda k: 0 if k in (\"X\", \"x\") else 2 if k in (\"y\", \"Y\") else 1",
        "        for key in sorted(arrays, key=order):",
        "            a = np.asarray(arrays[key])",
        "            if a.ndim == 0:",
        "                continue",
        "            a = a[:, None] if a.ndim == 1 else a",
        "            names = [key] if a.shape[1] == 1 else [f\"{key}{i}\" for i in range(a.shape[1])]",
        "            for i, name in enumerate(names):",
        "                cols[name] = a[:, i]",
        "        return pd.DataFrame(cols)",
        "",
    ]
    if suffix == ".npy":
        lines += [
            "    arr = np.load(DATA_PATH, allow_pickle=False)",
            "    df = stack({\"x\": arr}) if arr.ndim == 2 else stack({\"y\": arr})",
        ]
    else:
        lines += [
            "    with np.load(DATA_PATH, allow_pickle=False) as z:",
            "        df = stack({k: z[k] for k in z.files})",
        ]
    return lines


def _version_checks(w, spec: ModelSpec) -> None:
    """Stop early, with a clear message, when the installed GP+ lacks a kernel or the linear space this model uses."""
    from . import capabilities as caps
    from . import kernel_expr as E

    tr = spec.train
    newer = []  # (name to import from gpplus.training, what it is)
    if tr.starts == "narrow_wide":
        newer.append(("NarrowWideParameterInitializer", "Narrow / wide starts"))
    if tr.average_restarts:
        newer.append(("GPEnsemble", "Restart averaging"))
    for name, what in newer:
        w("try:")
        w(f"    from gpplus.training import {name}")
        w("except ImportError:")
        w(f'    raise SystemExit("{what}: needs a newer GP+ (kian/trainer-update or later).")')
    leaves = caps.leaves(spec)
    classes = sorted({E.LEAF_KINDS[t["kind"]]["cls"] for t in leaves if t["kind"] in E.LEAF_KINDS}
                     - {"GaussianKernel", "PowerExponentialKernelFixed"})  # in every GP+
    linear = any(t.get("space", "log10") == "linear" for t in leaves)
    if not classes and not linear:
        return
    w("# Stop early if the installed GP+ lacks what this model uses (older GP+ ignores space=\"linear\")")
    if classes:
        w(f"_missing = [c for c in {classes!r} if not hasattr(gpplus.kernels, c)]")
        w("if _missing:")
        w(f'    raise SystemExit(f"This GP+ has no {{\', \'.join(_missing)}}: {caps.NEEDS_NEWER_GP}.")')
    if linear:
        w('if "space" not in inspect.signature(gpplus.kernels.UnconstrainedKernel.__init__).parameters:')
        w(f'    raise SystemExit("Linear hyperparameter storage: {caps.NEEDS_NEWER_GP}.")')


def generate_script(spec: ModelSpec, data_path: Optional[str] = None, save_model: bool = True) -> str:
    """Return the full Python script for ``spec``.

    ``data_path`` overrides ``spec.data.path`` (used when the data came from Python
    arrays and was saved next to the script).
    """
    if spec.is_multi_output:  # several outputs: GP+'s multitask GP (codegen_mo.py)
        from .codegen_mo import generate

        return generate(spec, data_path=data_path, save_model=save_model)
    problems = spec.problems()
    if problems:
        raise ValueError(" ".join(problems))
    path = data_path or spec.data.path
    if not path:
        raise ValueError("The spec has no data file; save the data first.")
    pp, tr = spec.preprocess, spec.train
    has_cat = bool(spec.categorical or spec.sources)
    out: list[str] = []
    w = out.append

    w('"""')
    w(f"GP+ model '{spec.name}', built with GP+ GUI on {_dt.date.today().isoformat()}.")
    w("")
    w("Steps: load data -> build X and y -> split -> scale -> build GP -> train -> evaluate.")
    w(f"Run it with:  python {spec.name}.py")
    w('"""')
    w("import inspect")
    w("import logging")
    w("import os")
    w("import time")
    w("")
    w("import gpytorch")
    w("import numpy as np")
    w("import pandas as pd")
    w("import torch")
    w("")
    if "beta" in _used_transforms(spec)[0]:
        w("from scipy.special import betainc")
        w("")
    w("import gpplus")
    w("from gpplus.models import GPR")
    w("from gpplus.training import GPTrainer, evaluate_gp_model")
    if spec.hyper.init:
        w("from gpplus.training.parameter_initializer import DefaultParameterInitializer")
    if tr.optimizer == "adam":
        w("from gpplus.training.stop_conditions import ConvergencePatienceStopCondition, MinLossChangeStopCondition")
    else:
        w("from gpplus.training.optimizers import LBFGSScipy")
    w("from gpplus.utils import set_seed")
    if tr.record:
        w("from gpplus_gui.recording import (RecordingTrainer, live_test_scores, logging_summary, save_training_run,")
        w("                                  timing_summary)  # keeps the training history")
    if spec.train.objective in ("kflow", "kflow_mle"):
        w("from gpplus_gui.kflow import mll_class as kernel_flow_loss  # kernel flow objectives (Owhadi & Yoo, 2019)")
    w("try:  # the run environment: when, with which software, on which computer (saved with the results)")
    w("    from gpplus_gui import runenv")
    w("except ImportError:  # run without GP+ GUI installed: no environment record")
    w("    runenv = None")
    w("")
    w("# How much GPplus prints: silent, warnings, progress, info or debug. The GUI's Verbose menu sets")
    w("# GPPLUS_VERBOSITY; run on its own, the script uses warnings.")
    w('VERBOSITY = os.environ.get("GPPLUS_VERBOSITY", "warnings")')
    w('if hasattr(gpplus, "set_verbosity"):')
    w("    gpplus.set_verbosity(VERBOSITY)")
    w("else:  # older GPplus: set its logger here (restarts in worker processes keep GPplus's own level)")
    w("    from gpplus.config import configure_logger")
    w("")
    w('    configure_logger({"silent": logging.CRITICAL + 10, "warnings": logging.WARNING, "progress": logging.INFO,')
    w('                      "info": logging.INFO, "debug": logging.DEBUG}.get(VERBOSITY, logging.WARNING))')
    w("")
    w("# ============================================================================")
    w("# 1. Settings (chosen in GP+ GUI)")
    w("# ============================================================================")
    if spec.data.generator:
        gen = ", ".join(f"{k}={v!r}" for k, v in spec.data.generator.items())
        w(f"# The data file was generated by GP+ GUI (gpplus_gui.synthetic.GenSpec({gen}))")
    w(f"DATA_PATH = {_py(str(path))}")
    if Path(path).suffix.lower() in (".xlsx", ".xls"):
        w(f"SHEET = {spec.data.sheet!r}")
    if Path(path).suffix.lower() in (".csv", ".txt", ".tsv", ".xlsx", ".xls"):
        w(f"HEADER_ROW = {int(spec.data.header_row)}")
    w(f"CONTINUOUS = {spec.continuous!r}  # continuous inputs")
    if spec.categorical:
        w(f"CATEGORICAL = {spec.categorical!r}  # categorical inputs (one-hot encoded)")
    if spec.sources:
        w(f"SOURCE = {spec.sources!r}  # fidelity / source column (one-hot encoded)")
    w(f"OUTPUT = {spec.output!r}")
    w("TRANSFORMS = {  # variable: (transform, parameters); one-hot columns are never transformed")
    for name in spec.continuous + [spec.output]:
        kind, params = pp.transform_for(name, is_output=(name == spec.output))
        params = {k: round(float(v), 6) for k, v in params.items()}
        w(f"    {name!r}: ({kind!r}, {params!r}),  # {TRANSFORMS[kind]['label']}")
    w("}")
    folds = bool(spec.split_column) and pp.n_folds > 1
    made = _made_folds(spec)
    if made is not None:
        w(f"SPLIT_COLUMN = {made.column!r}  # made below from the settings that follow (not stored in the data file)")
        w(f"N_TEST = {int(made.n_test)}  # rows in the fixed test set")
        w(f"N_TRAIN = {int(made.n_train)}  # training rows per fold")
        w(f"N_FOLDS = {int(made.n_folds)}  # nested: fold k is the same whatever N_FOLDS is, and no row repeats")
        w(f"SPLIT_SEED = {int(made.seed)}  # one shuffle of the rows: test first, then fold 1, fold 2, ...")
    elif spec.split_column:
        w(f"SPLIT_COLUMN = {spec.split_column!r}  # rows labelled 'test' here are the test set")
    if folds:
        w(f"TRAIN_FOLD = {int(pp.train_fold)}  # train on the rows labelled train_<fold>")
        run = list(range(1, int(pp.n_folds) + 1)) if pp.run_all_folds else [int(pp.train_fold)]
        w(f"FOLDS = {run!r}  # running the script trains one model per fold (same test set)")
    else:
        w(f"TEST_FRACTION = {float(pp.test_fraction)}")
        w(f"SHUFFLE = {bool(pp.shuffle)}")
    w(f"SEED = {int(pp.seed)}")
    w(f"MODEL = {H.literal(_model_setup(spec))}  # the model built in build_kernel / main below")
    w(f"NUM_INITS = {int(tr.num_inits)}  # random restarts of the optimizer; the best one is kept")
    w(f"TRAIN_SEED = {int(tr.seed)}")
    w(f"CHOLESKY_JITTER = {float(tr.cholesky_jitter)!r}  # added to the kernel diagonal while training")
    if tr.optimizer == "adam":
        w(f"NUM_EPOCHS = {int(tr.num_epochs)}  # Adam steps per restart (at most)")
        w("OPTIMIZER_KWARGS = {  # torch.optim.Adam")
        w(f'    "lr": {float(tr.learning_rate)!r},')
        w(f'    "betas": ({float(tr.adam_beta1)!r}, {float(tr.adam_beta2)!r}),')
        w(f'    "weight_decay": {float(tr.adam_weight_decay)!r},')
        w(f'    "amsgrad": {bool(tr.adam_amsgrad)!r},')
        w("}")
        w(f"PATIENCE = {int(tr.patience) if tr.patience > 0 else None!r}  # stop after this many epochs without a new best loss")
        w(f"MIN_LOSS_CHANGE = {float(tr.min_loss_change)!r}  # stop when the loss changes less than this between epochs")
        w(f"MIN_EPOCHS = {int(tr.min_epochs)}  # the two stop conditions wait this many epochs")
    else:
        w("OPTIMIZER_KWARGS = {  # gpplus.training.optimizers.LBFGSScipy (scipy's L-BFGS-B, one call per restart)")
        w(f'    "max_iter": {int(tr.lbfgs_max_iter)},  # iterations')
        w(f'    "max_eval": {int(tr.lbfgs_max_eval)},  # loss and gradient evaluations')
        w(f'    "tolerance_grad": {float(tr.lbfgs_tolerance_grad)!r},  # stop when every gradient entry is smaller')
        w(f'    "tolerance_change": {float(tr.lbfgs_tolerance_change)!r},  # stop when the relative loss change is smaller')
        w(f'    "history_size": {int(tr.lbfgs_history_size)},  # past steps kept for the curvature estimate')
        w("}")
    hy = spec.hyper
    priors = spec.active_priors  # MLE leaves the priors out of the loss (and the script)
    if hy.init:
        w("# Starting values of each restart: GP+'s DefaultParameterInitializer, with these kinds changed")
        w("# (log10 scale for lengthscale, output scale and noise)")
        w(f"INIT_CONFIGS = {H.literal(H.gpplus_configs(hy))}  # GUI values are log10 numbers (units: log10)")
    if hy.constraints:
        w("# Constraints changed from GP+'s defaults (bounds on log10 values; mean constant as is).")
        w("# See add_constraints below; the other hyperparameters keep GP+'s own constraints.")
        w(f"CONSTRAINTS = {H.literal(hy.constraints)}")
    if priors:
        w("# Priors on the hyperparameters (log10 values; LogNormal / Gamma / HalfCauchy on the value itself;")
        w("# mean constant as is). See add_priors below; the objective adds their log density to the loss.")
        w(f"PRIORS = {H.literal(priors)}")
    w("# Training objective (GP+ GUI: Trainer setup > Loss). The trainer minimizes minus it, per training point.")
    obj = spec.train.objective if spec.train.objective in OBJECTIVES else "mle"
    if obj == "loo":
        w("OBJECTIVE = 'loo'  # LOO-CV log pseudo-likelihood: sum_i log p(y_i | y_-i), (Rasmussen & Williams, Sec. 5.4.2)")
        w("MLL_CLASS = gpytorch.mlls.LeaveOneOutPseudoLikelihood" + ("  # adds the priors' log density too"
                                                                      if priors else ""))
    elif obj in ("kflow", "kflow_mle"):
        w(f"OBJECTIVE = {obj!r}  # " + ("kernel flow: minimize rho on fixed random subsets (Owhadi & Yoo)"
                                        if obj == "kflow" else "MLE + lambda * kernel flow rho")
          + " - experimental, may not be working correctly in this build")
        lam = f"lam={float(tr.kflow_lambda)!r}, " if obj == "kflow_mle" else ""
        w(f"MLL_CLASS = kernel_flow_loss({obj!r}, {lam}k={int(tr.kflow_k)}, fraction={float(tr.kflow_fraction)!r}, "
          f"seed={int(tr.kflow_seed)}, jitter=CHOLESKY_JITTER)  # gpplus_gui.kflow")
    else:
        w(f"OBJECTIVE = {obj!r}  # " + ("maximum marginal likelihood" if obj == "mle"
                                        else "MAP: marginal likelihood + log priors"))
        w("MLL_CLASS = gpytorch.mlls.ExactMarginalLogLikelihood  # adds the log density of any registered priors")
        if obj == "mle" and hy.priors:
            w("# GP+ GUI has priors set, but MLE leaves them out (choose MAP in Trainer setup > Loss to use them).")
    w("# Hardware and parallel restarts")
    w(f"DEVICE = {tr.device!r}  # 'cpu' or 'cuda' (GP+ falls back to the CPU when no GPU is found)")
    n_jobs = tr.workers()
    how = ("1: one after another, in this process" if not tr.parallel else
           f"set in GP+ GUI" if int(tr.n_workers) > 0 else workers_formula(tr.num_inits))
    w(f"N_JOBS = {n_jobs}  # restarts at once ({how})")
    w(f"BACKEND = {tr.backend!r}  # joblib: 'loky' = worker processes, 'threading' = threads in this process")
    w("# GP+ versions before the backend option (main up to 2026-12) always use loky on the CPU")
    w('BACKEND_KW = {"backend": BACKEND} if "backend" in inspect.signature(GPTrainer.__init__).parameters else {}')
    _version_checks(w, spec)
    if tr.warmup:
        w("WARMUP = True  # fit a tiny GP first, untimed: see warm_up() below")
    if tr.record:
        run_file = spec.name + ("_fold{fold}.gprun" if folds else ".gprun")
        w(f"RUN_FILE = {run_file!r}  # model + training history + test predictions (gpplus_gui.runfile)")
        light = tr.recording == "light"
        every = max(int(tr.record_every), 5) if light else int(tr.record_every)
        w(f"RECORDING = {('light' if light else 'full')!r}  # light: every 5th iteration, no test curves (cheaper)")
        w(f"RECORD_EVERY = {every}  # keep every n-th optimizer iteration in the history")
        w(f"TEST_CURVES = {not light}  # score every restart on the test rows along its iterations (after training)")
        w(f"DEPLOYMENT_MODE = {bool(tr.deployment_mode)}  # True: only the selected restart is scored on the test data")
        kf = ({"k": int(tr.kflow_k), "fraction": float(tr.kflow_fraction), "seed": int(tr.kflow_seed),
               "jitter": float(tr.cholesky_jitter)} if tr.kflow_metric and caps.KERNEL_FLOWS else None)
        w(f"KERNEL_FLOW = {H.literal(kf) if kf else None}  # kernel flow rho traced along each restart"
          " (training data only; None: off)")
    w(f"DTYPE = torch.{tr.dtype if tr.dtype in ('float32', 'float64') else 'float64'}")
    w("")
    out.extend(_transform_helpers(spec))
    if made is not None:
        out.extend(["", "# ============================================================================",
                    "# Train / test folds: the same labels GP+ GUI showed (copied from gpplus_gui/folds.py)",
                    "# ============================================================================", ""])
        out.extend(inspect.getsource(F.split_labels).rstrip().splitlines())
        w("")
    if hy.constraints:
        out.extend(["", ""] + inspect.getsource(H.add_constraints).rstrip().splitlines())
        w("")
    if priors:
        out.extend(H.PRIOR_HELPER.rstrip().splitlines())
        w("")
    if tr.warmup:
        w("")
        w("def warm_up():")
        w('    """Fit a tiny GP once before the real fit, and leave it out of the timing.')
        w("")
        w("    The first fit in a process pays one-time costs: starting the restarts' worker processes,")
        w("    importing torch and GPplus in each of them, and torch's first-call setup. The workers")
        w("    stay up, and the timed fit reuses them as long as it asks for as many restarts.")
        w('    """')
        w("    t0 = time.time()")
        w("    x = torch.rand(8, 2, dtype=DTYPE, generator=torch.Generator().manual_seed(0))")
        w("    y = torch.sin(3 * x).sum(dim=1)")
        w("    GPTrainer(")
        w("        model=GPR(x, y),")
        w("        num_inits=NUM_INITS,  # same number of workers as the real fit")
        w("        seed=0,")
        w("        device=DEVICE,")
        w("        dtype=DTYPE,")
        w("        n_jobs=N_JOBS,")
        w("        **BACKEND_KW,")
        w("        mll_class=gpytorch.mlls.ExactMarginalLogLikelihood,")
        if tr.optimizer == "adam":
            w("        optimizer_class=torch.optim.Adam,")
            w("        optimizer_kwargs=OPTIMIZER_KWARGS,")
            w("        num_epochs=5,")
        else:
            w("        optimizer_class=LBFGSScipy,")
            w('        optimizer_kwargs={"max_iter": 5},')
        w("    ).train()")
        w('    print(f"Warm-up took {time.time() - t0:.1f} s (one-time startup costs, not counted as training).")')
        w("")
    w("")
    w("def main(train_fold=TRAIN_FOLD):" if folds else "def main():")
    w("    set_seed(SEED)")
    w("")
    w("    # ------------------------------------------------------------------------")
    w("    # 2. Load the data and keep the chosen columns")
    w("    # ------------------------------------------------------------------------")
    w("    run_info = runenv.start(device=DEVICE, dtype=DTYPE, n_jobs=N_JOBS, backend=BACKEND) if runenv else None")
    w("    if run_info:  # versions, start time and computer, at the top of the output")
    w('        print("\\n".join(runenv.header(run_info)))')
    out.extend(_load_lines(spec))
    w("    if run_info:")
    w("        run_info[\"data\"] = runenv.data_fingerprint(DATA_PATH, df)  # which data: size, date, SHA-256, shape")
    w("    df.columns = [str(c).strip() for c in df.columns]")
    if made is not None:
        w("    df[SPLIT_COLUMN] = split_labels(len(df), N_TEST, N_TRAIN, N_FOLDS, SPLIT_SEED)  # before rows are dropped")
    used = "CONTINUOUS" + (" + CATEGORICAL" if spec.categorical else "") + (" + SOURCE" if spec.sources else "")
    split_sel = " + [SPLIT_COLUMN]" if spec.split_column else ""
    w(f"    df = df[{used} + [OUTPUT]{split_sel}].copy()")
    w("    for c in CONTINUOUS + [OUTPUT]:")
    w('        df[c] = pd.to_numeric(df[c], errors="coerce")')
    w("    n_rows = len(df)")
    w("    df = df.dropna()")
    w('    print(f"Loaded {n_rows} rows, kept {len(df)} after removing rows with missing values.")')
    w("")
    w("    # ------------------------------------------------------------------------")
    w("    # 3. Build X (continuous columns first" + (", then one-hot blocks" if has_cat else "") + ") and y")
    w("    # ------------------------------------------------------------------------")
    w("    blocks = [df[CONTINUOUS].to_numpy(dtype=float)] if CONTINUOUS else []")
    w("    cont_cols = list(range(len(CONTINUOUS)))")
    w("    cat_cols, source_cols = [], []")
    if has_cat:
        loop = " + ".join(x for x in (["CATEGORICAL"] if spec.categorical else []) + (["SOURCE"] if spec.sources else []))
        w("    col = len(cont_cols)")
        w(f"    for name in {loop}:")
        w("        values = df[name].astype(str).to_numpy()")
        w("        levels = sorted(set(values))")
        w("        blocks.append((values[:, None] == np.array(levels)[None, :]).astype(float))")
        w("        idx = list(range(col, col + len(levels)))")
        w("        col += len(levels)")
        if spec.categorical and spec.sources:
            w("        if name in CATEGORICAL:")
            w("            cat_cols.append(idx)")
            w("        else:")
            w("            source_cols.extend(idx)")
        elif spec.categorical:
            w("        cat_cols.append(idx)")
        else:
            w("        source_cols.extend(idx)")
        w('        print(f"  {name}: levels {levels} -> columns {idx}")')
    w("    X = np.hstack(blocks)")
    w("    y = df[OUTPUT].to_numpy(dtype=float)")
    w('    print(f"X: {X.shape}, cont_cols={cont_cols}, cat_cols={cat_cols}, source_cols={source_cols}")')
    w("")
    w("    # ------------------------------------------------------------------------")
    w("    # 4. Train / test split")
    w("    # ------------------------------------------------------------------------")
    if spec.split_column:
        w("    labels = df[SPLIT_COLUMN].astype(str).str.strip().str.lower().to_numpy()")
        if folds:
            w('    train_idx, test_idx = np.flatnonzero(labels == f"train_{train_fold}"), np.flatnonzero(labels == "test")')
            w('    print(f"Fold {train_fold}")')
        else:
            w('    train_idx, test_idx = np.flatnonzero(labels == "train"), np.flatnonzero(labels == "test")')
    else:
        w("    idx = np.random.default_rng(SEED).permutation(len(y)) if SHUFFLE else np.arange(len(y))")
        w("    n_test = int(round(len(y) * TEST_FRACTION))")
        w("    train_idx, test_idx = idx[n_test:], idx[:n_test]")
    w("    X_train, X_test = X[train_idx].copy(), X[test_idx].copy()")
    w('    print(f"Train rows: {len(train_idx)}, test rows: {len(test_idx)}")')
    w("")
    w("    # ------------------------------------------------------------------------")
    w("    # 5. Transform each variable (fit on the training rows only; see TRANSFORMS above)")
    w("    # ------------------------------------------------------------------------")
    w("    for j, name in enumerate(CONTINUOUS):")
    w("        kind, params = TRANSFORMS[name]")
    w("        X_train[:, j], X_test[:, j], _ = FORWARD[kind](X_train[:, j], X_test[:, j], **params)")
    w("    kind, params = TRANSFORMS[OUTPUT]")
    w("    y_train_scaled, y_test_scaled, y_state = FORWARD[kind](y[train_idx], y[test_idx], **params)")
    w("")
    w("    def to_original_y(y_scaled):")
    w("        return torch.as_tensor(INVERSE[kind](np.asarray(y_scaled), y_state), dtype=DTYPE)")
    w("")
    w("    X_train = torch.tensor(X_train, dtype=DTYPE)")
    w("    X_test = torch.tensor(X_test, dtype=DTYPE)")
    w("    y_train_scaled = torch.tensor(y_train_scaled, dtype=DTYPE)")
    w("    y_test = torch.tensor(y[test_idx], dtype=DTYPE)")
    w("")
    w("    # ------------------------------------------------------------------------")
    w(f"    # 6. Build the GP: {_kernel_title(spec)} kernel")
    w("    # ------------------------------------------------------------------------")
    out.extend(_kernel_lines(spec))
    mean = "gpytorch.means.ZeroMean()" if spec.kernel.mean == "zero" else "gpytorch.means.ConstantMean()"
    lik = ("gpytorch.likelihoods.GaussianLikelihood()" if spec.kernel.likelihood == "gaussian"
           else "gpplus.likelihoods.LogGaussianLikelihood()")
    w("    model = GPR(")
    w("        X_train,")
    w("        y_train_scaled,")
    w("        kernel_module=kernel,")
    w(f"        mean_module={mean},")
    w(f"        likelihood={lik},")
    w("    )")
    if hy.constraints:
        w("    add_constraints(model, CONSTRAINTS)")
    if priors:
        w("    add_priors(model, PRIORS)")
    w("    print(model)")
    w("")
    w("    # ------------------------------------------------------------------------")
    w("    # 7. Train (each restart runs in its own worker process)")
    w("    # ------------------------------------------------------------------------")
    w("    trainer = RecordingTrainer(" if tr.record else "    trainer = GPTrainer(")
    w("        model=model,")
    w("        num_inits=NUM_INITS,")
    w("        seed=TRAIN_SEED,")
    w("        device=DEVICE,")
    w("        dtype=DTYPE,")
    w("        n_jobs=N_JOBS,")
    w("        **BACKEND_KW,")
    w("        cholesky_jitter=CHOLESKY_JITTER,")
    w("        mll_class=MLL_CLASS,")
    if tr.optimizer == "adam":
        w("        optimizer_class=torch.optim.Adam,")
        w("        optimizer_kwargs=OPTIMIZER_KWARGS,")
        w("        num_epochs=NUM_EPOCHS,")
        w("        stop_conditions=[ConvergencePatienceStopCondition(patience=PATIENCE),")
        w("                         MinLossChangeStopCondition(min_loss_change=MIN_LOSS_CHANGE)],")
        w("        min_epochs=MIN_EPOCHS,")
    else:
        w("        optimizer_class=LBFGSScipy,")
        w("        optimizer_kwargs=OPTIMIZER_KWARGS,")
    if tr.starts == "narrow_wide":
        w("        initializer_class=NarrowWideParameterInitializer,  # half the restarts start narrow, half wide")
        if hy.init:
            w('        initializer_kwargs={"parameter_configs": INIT_CONFIGS},')
    elif hy.init:
        w("        initializer_class=DefaultParameterInitializer,  # GP+'s own; the class must be named for the kwargs to apply")
        w('        initializer_kwargs={"parameter_configs": INIT_CONFIGS},')
    if tr.record:
        w("        record_every=RECORD_EVERY,")
        w("        x_names=CONTINUOUS,")
        if folds:
            w("        fold=train_fold, n_folds=len(FOLDS),  # shown in the GUI's live view")
    w("    )")
    w("    start = time.time()")
    if tr.record:
        w("    # Only while GP+ GUI watches the run: score each restart's newest hyperparameters on the test rows")
        w("    # in this process for the live view. The restarts themselves never see the test data.")
        w("    with live_test_scores(model, X_test, y_test_scaled, y_test, to_original_y,")
        w("                          enabled=TEST_CURVES and not DEPLOYMENT_MODE,")
        w("                          kernel_flow=KERNEL_FLOW):  # rho uses the training data only")
        w("        results = trainer.train()")
    else:
        w("    results = trainer.train()")
    w("    train_time_s = time.time() - start  # wall clock; restarts may run in parallel")
    if tr.device != "cpu":
        w("    model = model.cpu()  # trained on the GPU; evaluate and save on the CPU like the test tensors")
    w("    losses = [r['loss'] for r in results if r.get('loss') is not None]")
    w('    print(f"Training took {train_time_s:.1f} s. Best loss {min(losses):.4f} over {len(losses)} restarts.")')
    if tr.record:
        w("    timing = timing_summary(results, train_time_s)  # summed over restarts, which may run in parallel")
        w('    print(f"Optimizer time {timing[\'fit_s\']:.2f} s; recording the history took {timing[\'record_s\']:.2f} s "')
        w('          f"on top ({timing[\'record_share\'] or 0:.1%} of the total); training without it took about "')
        w('          f"{timing[\'train_s\']:.1f} s of the {train_time_s:.1f} s.")')
    w("")
    w('    print("Learned hyperparameters (GPplus log10 parameterization):")')
    w("    for name, param, constraint in model.named_parameters_and_constraints():")
    w("        value = constraint.transform(param) if constraint is not None else param")
    w('        print(f"  {name}: {value.detach().cpu().numpy().round(4).tolist()}")')
    w("")
    w("    # ------------------------------------------------------------------------")
    w("    # 8. Evaluate on the test rows (in original y units)")
    w("    # ------------------------------------------------------------------------")
    w("    if len(test_idx) > 0:")
    w("        mean_s, _, _, std_s = evaluate_gp_model(model, X_test)")
    w("        y_pred = to_original_y(mean_s.detach())")
    w("        y_std = y_test.std(correction=0).item()")
    w("        if not y_std > 0:  # one test row, or all the same: RRMSE / NIS are not defined (nan)")
    w("            y_std = float(\"nan\")")
    w("        rmse = torch.sqrt(torch.mean((y_pred - y_test) ** 2)).item()")
    w("        rrmse = rmse / y_std  # relative RMSE: 0 is perfect, 1 is no better than predicting the mean")
    w("        # NIS: normalized interval score of the 95% prediction interval (its width, plus 40 x how far")
    w("        # points fall outside it), divided by std(y_test). Lower is better; it rewards honest uncertainty.")
    w("        lower = to_original_y((mean_s - 1.959964 * std_s).detach())")
    w("        upper = to_original_y((mean_s + 1.959964 * std_s).detach())")
    w("        alpha = 0.05")
    w("        score = (upper - lower) + (2 / alpha) * ((lower - y_test).clamp(min=0) + (y_test - upper).clamp(min=0))")
    w("        nis = score.mean().item() / y_std")
    w("        coverage = ((y_test >= lower) & (y_test <= upper)).double().mean().item()")
    w('        print(f"Test RRMSE: {rrmse:.4f}   Test NIS: {nis:.4f}   (RMSE {rmse:.4g}, 95% interval coverage {coverage:.0%})")')
    if tr.average_restarts:
        w("        # Restart averaging: the restarts' fits weighted by exp(power * (log posterior - best)) (GPEnsemble).")
        w("        # The scores above are the selected restart's; the ones reported from here on are the average's.")
        w("        selected_scores = {\"RRMSE_selected\": rrmse, \"NIS_selected\": nis, \"coverage_selected\": coverage}")
        w(f"        ensemble = GPEnsemble(power={float(tr.average_power)!r}, cutoff={float(tr.average_cutoff)!r})")
        w("        ensemble.add_trainer_results(model, results)")
        w("        mean_e, lower_e, upper_e = (t.detach() for t in ensemble.predict(X_test))")
        w("        y_pred, lower, upper = to_original_y(mean_e), to_original_y(lower_e), to_original_y(upper_e)")
        w("        rmse = torch.sqrt(torch.mean((y_pred - y_test) ** 2)).item()")
        w("        rrmse = rmse / y_std")
        w("        score = (upper - lower) + (2 / alpha) * ((lower - y_test).clamp(min=0) + (y_test - upper).clamp(min=0))")
        w("        nis = score.mean().item() / y_std")
        w("        coverage = ((y_test >= lower) & (y_test <= upper)).double().mean().item()")
        w("        n_fits = len(ensemble.members)")
        w('        print(f"Averaged over {n_fits} fits: Test RRMSE {rrmse:.4f}   Test NIS {nis:.4f}   (coverage {coverage:.0%})")')
    w("        study_row = {\"fold\": " + ("int(train_fold)" if folds else "None")
      + ", \"RRMSE\": rrmse, \"NIS\": nis, \"RMSE\": rmse, \"coverage\": coverage,")
    w("                     \"time_s\": train_time_s, \"time_wall_s\": train_time_s, \"n_restarts\": len(results),")
    w("                     \"n_train\": len(train_idx), \"n_test\": len(test_idx)}")
    if tr.average_restarts:
        w("        study_row.update(averaged_fits=n_fits, **selected_scores)")
    if folds:
        w("        SCORES.append({'fold': train_fold, 'RRMSE': rrmse, 'NIS': nis, 'time_s': train_time_s,")
        w("                       'n_restarts': len(results)})")
    if tr.record:
        w("")
        w("    # ------------------------------------------------------------------------")
        w("    # 9. Save the model, every restart's training history and the test predictions")
        w("    # ------------------------------------------------------------------------")
        w("    save_training_run(")
        w("        RUN_FILE.format(fold=train_fold), trainer, results," if folds else "        RUN_FILE, trainer, results,")
        w("        X_test=X_test, y_test=y_test, y_test_scaled=y_test_scaled, to_original_y=to_original_y,")
        w("        train_idx=train_idx, test_idx=test_idx, x_names=CONTINUOUS,")
        w("        per_restart_predictions=not DEPLOYMENT_MODE,  # unused restarts never see the test data")
        w("        test_curve_points=30 if TEST_CURVES else 0,  # test RRMSE / NIS along each restart (full recording)")
        w("        environment=runenv.finish(run_info) if run_info else None,  # versions, times, computer")
        w("        kernel_flow=KERNEL_FLOW,  # rho along each restart, from the training data")
        w('        script_path=globals().get("__file__"),  # this script, kept in the run file')
        w('        settings={k: v for k, v in globals().items() if k.isupper() and k not in ("FORWARD", "INVERSE", "DTYPE")},')
        w("    )")
        w('    print(f"Saved the training history to {RUN_FILE.format(fold=train_fold)}")' if folds
          else '    print(f"Saved the training history to {RUN_FILE}")')
    w("")
    w("    if os.environ.get(\"GPPLUS_STUDY_RESULT\") and len(test_idx) > 0:  # the GUI's study runner: one JSON line per fit")
    w("        import json")
    w("")
    if tr.record:
        w("        log = logging_summary(RUN_FILE.format(fold=train_fold))" if folds
          else "        log = logging_summary(RUN_FILE)")
        w("        # time_s: training without the recording; the recording and saving costs are kept beside it")
        w("        study_row.update(time_s=log[\"train_s\"] if log[\"train_s\"] is not None else train_time_s,")
        w("                         record_s=log[\"record_wall_s\"], save_s=log[\"save_s\"], log_s=log[\"log_s\"],")
        w("                         test_curve_s=log[\"test_curve_s\"], kflow_s=log[\"kflow_s\"],")
        w("                         n_logged=log[\"n_logged\"], record_every=RECORD_EVERY, gprun_bytes=log[\"gprun_bytes\"])")
    w("        with open(os.environ[\"GPPLUS_STUDY_RESULT\"], \"a\", encoding=\"utf-8\") as f:")
    w("            f.write(json.dumps(study_row) + \"\\n\")")
    w("        if run_info:  # the study keeps each fit's environment next to its scores")
    w("            env_file = os.path.join(os.path.dirname(os.environ[\"GPPLUS_STUDY_RESULT\"]), \"run_env.jsonl\")")
    w("            with open(env_file, \"a\", encoding=\"utf-8\") as f:")
    w("                f.write(json.dumps({\"fold\": " + ("int(train_fold)" if folds else "None")
      + ", **runenv.finish(run_info)}, default=str) + \"\\n\")")
    if save_model:
        w("")
        pth = spec.name + ("_fold{train_fold}" if folds else "") + "_model.pth"
        w(f'    model.save(f"{pth}")')
        w(f'    print(f"Saved trained weights to {pth}")')
        js = pth[: -len("_model.pth")] + "_model.json"
        w('    if hasattr(gpplus, "save_model"):  # newer GP+ (gpplus.utils.model_saving): structure + start setup + trained values, as JSON')
        w(f'        gpplus.save_model(model, f"{js}", description="Saved by GP+ GUI")')
        w(f'        print(f"Saved the model setup to {js} (rebuild with gpplus.load_model)")')
    w("    return model")
    w("")
    w("")
    if folds:
        w("SCORES = []  # test scores of every fold, filled by main()")
        w("")
        w("")
    w('if __name__ == "__main__":  # required: the trainer starts worker processes')
    if tr.warmup:
        w("    if WARMUP:")
        w("        warm_up()")
    if folds:
        w("    for fold in FOLDS:")
        w("        main(fold)")
        w("    if len(SCORES) > 1:")
        w("        rr = np.array([s['RRMSE'] for s in SCORES])")
        w("        ni = np.array([s['NIS'] for s in SCORES])")
        w('        print("\\nFold   RRMSE     NIS   Train time   Time per restart (wall / restarts)")')
        w("        for s in SCORES:")
        w("            print(f\"{s['fold']:>4}  {s['RRMSE']:.4f}  {s['NIS']:.4f}  {s['time_s']:9.2f} s  {s['time_s'] / s['n_restarts']:9.2f} s\")")
        w('        print(f"Mean  {rr.mean():.4f}  {ni.mean():.4f}   (median RRMSE {np.median(rr):.4f}, std {rr.std():.4f})")')
    else:
        w("    main()")
    w("")
    return "\n".join(out)


def _model_setup(spec: ModelSpec) -> dict:
    """The model choices as plain values, so every run file has them (the kernel is otherwise only code)."""
    from .summary import kernel_text

    k = spec.kernel
    out = {"kernel": kernel_text(spec), "kernel_kind": "composed" if k.custom else k.kind, "ard": k.ard,
           "output_scale": k.output_scale, "space": k.space, "mean": k.mean, "likelihood": k.likelihood}
    if not k.custom and k.kind == "matern":
        out["nu"] = k.nu
    if not k.custom and k.kind == "power_exponential":
        out["power"] = k.power
    if not k.custom and k.kind == "polynomial":
        out["degree"] = k.degree
    if spec.uses_mvmf:
        out["mvmf_z_dim"] = k.z_dim
    return out


def generate_notebook(spec: ModelSpec, data_path: Optional[str] = None) -> str:
    """The same script as a one-cell-per-section Jupyter notebook (JSON text)."""
    script = generate_script(spec, data_path=data_path, save_model=False)
    marker = "def main(train_fold=TRAIN_FOLD):" if "def main(train_fold=TRAIN_FOLD):" in script else "def main():"
    head, _, body = script.partition(marker)
    body = body.split('if __name__ == "__main__"')[0].split("SCORES = []")[0]
    body_lines = [line[4:] if line.startswith("    ") else line for line in body.splitlines()]
    body_lines = [line for line in body_lines if "SCORES.append" not in line]
    if marker != "def main():":
        head = head.rstrip() + "\ntrain_fold = TRAIN_FOLD  # the notebook trains one fold; change it to try another"
    body_lines = [line for line in body_lines if line.strip() not in ("return model",)]
    cells_src = [head.strip()]
    current: list[str] = []
    for line in body_lines:
        if line.startswith("# ---"):
            continue
        is_title = line.startswith("# ") and line[2:3].isdigit() and ". " in line[:6]
        if is_title and any(s.strip() for s in current):
            cells_src.append("\n".join(current).strip())
            current = []
        current.append(line)
    if current:
        cells_src.append("\n".join(current).strip())
    cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": [s + "\n" for s in src.splitlines()]} for src in cells_src if src]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, indent=1)


def generate_external_script(spec: ModelSpec, model_path: str, model_kwargs: Optional[dict] = None,
                             data_path: Optional[str] = None, label: str = "") -> str:
    """A script that runs a non-GP+ model on exactly the data, split, transforms and scores of ``spec``.

    It is ``generate_script(spec)`` with the GP build and training swapped for ``model_path``
    ("module:factory"). The factory returns an object with ``fit(X, y)`` and ``predict(X)``;
    ``predict`` gives the mean, or ``(mean, std)`` for an uncertainty (needed for NIS and coverage).
    Both work in the scaled y units the GP sees, so every model is scored the same way.
    """
    from dataclasses import replace

    plain = replace(spec, train=replace(spec.train, record=False, warmup=False, starts="default",
                                        average_restarts=False))  # GP+-only training options do not apply
    lines = generate_script(plain, data_path=data_path, save_model=False).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("    # 6. Build the GP")) - 1
    end = next(i for i, line in enumerate(lines) if line.startswith("    # 8. Evaluate")) - 1
    name = label or model_path
    block = [
        "    # ------------------------------------------------------------------------",
        f"    # 6-7. Fit the comparison model: {name}",
        "    # ------------------------------------------------------------------------",
        "    module_name, _, factory_name = EXTERNAL_MODEL.partition(':')",
        "    model = getattr(importlib.import_module(module_name), factory_name)(**EXTERNAL_KWARGS)",
        "    start = time.time()",
        "    model.fit(X_train.cpu().numpy(), y_train_scaled.cpu().numpy())",
        "    train_time_s = time.time() - start",
        "    results = [{}]  # one fit, no restarts",
        '    print(f"Fitting {EXTERNAL_MODEL} took {train_time_s:.1f} s.")',
        "",
        "    def evaluate_gp_model(model, X):  # the same four outputs as GP+'s (scaled y units)",
        "        out = model.predict(X.cpu().numpy())",
        "        mean, std = out if isinstance(out, tuple) else (out, np.full(len(X), np.nan))",
        "        mean = torch.as_tensor(np.asarray(mean, dtype=float).ravel(), dtype=DTYPE)",
        "        std = torch.as_tensor(np.asarray(std, dtype=float).ravel(), dtype=DTYPE)",
        "        return mean, mean - 1.959964 * std, mean + 1.959964 * std, std",
        "",
    ]
    lines = lines[:start] + block + lines[end:]
    at = next(i for i, line in enumerate(lines) if line.startswith("DTYPE = "))
    lines[at + 1:at + 1] = [
        f"EXTERNAL_MODEL = {model_path!r}  # module:factory of the comparison model",
        f"EXTERNAL_KWARGS = {dict(model_kwargs or {})!r}",
    ]
    at = next(i for i, line in enumerate(lines) if line == "import logging")
    lines.insert(at, "import importlib")
    lines[0:3] = ['"""', f"Comparison model '{name}' on the data and split of GP+ model '{spec.name}' (GP+ GUI study).",
                  ""] if lines[0] == '"""' else lines[0:3]
    return "\n".join(lines) + "\n"
