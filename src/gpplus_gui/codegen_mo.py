"""The script for a multi-output model (several output columns): GP+'s MTGPR.

The model is gpytorch's multitask GP as GP+ wraps it: the kernel on the inputs (the Builder's kernel, Kx) is
shared by every output, and a learned output covariance B = W Wᵀ + diag(v) (W has ``task_rank`` columns) ties
the outputs together, so the covariance of all training values is K = B ⊗ Kx. Each output gets its own transform
(fitted on its training rows) and its own test scores; the run file keeps every output's predictions
(``recording.save_multitask_run``). The steps match the single-output script's, so the two read alike.
"""

from __future__ import annotations

import datetime as _dt
import inspect
from pathlib import Path
from typing import Optional

from . import transforms as T
from .codegen import _kernel_lines, _load_lines
from .spec import ModelSpec


def _transforms(spec: ModelSpec) -> tuple[list[str], list[str]]:
    pp = spec.preprocess
    kinds, inv = [], []
    for name in spec.continuous:
        k = pp.transform_for(name)[0]
        if k not in kinds:
            kinds.append(k)
    for name in spec.outputs:
        k = pp.transform_for(name, is_output=True)[0]
        if k not in kinds:
            kinds.append(k)
        if k not in inv:
            inv.append(k)
    return kinds, inv


def generate(spec: ModelSpec, data_path: Optional[str] = None, save_model: bool = True) -> str:
    problems = spec.problems()
    if problems:
        raise ValueError(" ".join(problems))
    path = data_path or spec.data.path
    if not path:
        raise ValueError("The spec has no data file; save the data first.")
    pp, tr, k = spec.preprocess, spec.train, spec.kernel
    outs = spec.outputs
    kinds, inv = _transforms(spec)
    out: list[str] = []
    w = out.append
    w('"""')
    w(f"GP+ multi-output model '{spec.name}' ({len(outs)} outputs), built with GP+ GUI on "
      f"{_dt.date.today().isoformat()}.")
    w("")
    w("Steps: load data -> build X and Y -> split -> scale -> build the multitask GP -> train -> evaluate.")
    w("K = B (x) Kx: the kernel on the inputs is shared; B (learned) says how the outputs are correlated.")
    w(f"Run it with:  python {spec.name}.py")
    w('"""')
    for line in ("import inspect", "import json", "import os", "import time", "", "import gpytorch",
                 "import numpy as np", "import pandas as pd", "import torch", ""):
        w(line)
    if "beta" in kinds:
        w("from scipy.special import betainc")
    w("import gpplus")
    w("from gpplus.models import MTGPR")
    w("from gpplus.training import GPTrainer, evaluate_gp_model")
    w("from gpplus.training.optimizers import LBFGSScipy" if tr.optimizer != "adam" else "")
    if tr.record:
        w("from gpplus_gui.recording import RecordingTrainer, save_multitask_run  # keeps the training history")
    w("")
    w(f"DATA_PATH = {str(path)!r}")
    w(f"HEADER_ROW = {int(spec.data.header_row)}")
    w(f"SHEET = {spec.data.sheet!r}")
    w(f"CONTINUOUS = {list(spec.continuous)!r}  # inputs")
    w(f"OUTPUTS = {list(outs)!r}  # modelled together")
    tf = {n: list(pp.transform_for(n)) for n in spec.continuous}
    tf.update({n: list(pp.transform_for(n, is_output=True)) for n in outs})
    w(f"TRANSFORMS = {tf!r}  # column -> (kind, parameters)")
    w(f"SPLIT_COLUMN = {spec.split_column!r}  # train / test labels in the data (None: a random split)")
    w(f"TRAIN_FOLD = {int(pp.train_fold)}")
    w(f"TEST_FRACTION = {float(pp.test_fraction)}")
    w(f"SHUFFLE = {bool(pp.shuffle)}")
    w(f"SEED = {int(pp.seed)}")
    w(f"TASK_RANK = {int(k.task_rank)}  # columns of W in B = W W^T + diag(v)")
    w(f"NUM_INITS = {int(tr.num_inits)}  # random restarts; the best one is kept")
    w(f"TRAIN_SEED = {int(tr.seed)}")
    w(f"N_JOBS = {tr.workers()}  # restarts at once")
    w(f"DEVICE = {tr.device!r}")
    w(f"DTYPE = torch.{tr.dtype if tr.dtype in ('float32', 'float64') else 'float64'}")
    if tr.optimizer == "adam":
        w(f"NUM_EPOCHS = {int(tr.num_epochs)}")
        w(f'OPTIMIZER_KWARGS = {{"lr": {float(tr.learning_rate)!r}}}  # torch.optim.Adam')
    else:
        w(f'OPTIMIZER_KWARGS = {{"max_iter": {int(tr.lbfgs_max_iter)}, "max_eval": {int(tr.lbfgs_max_eval)}}}'
          "  # LBFGSScipy")
    if tr.record:
        w(f"RUN_FILE = {spec.name + '.gprun'!r}  # model + training history + every output's test predictions")
        w(f"RECORD_EVERY = {max(int(tr.record_every), 5) if tr.recording == 'light' else int(tr.record_every)}")
    w("")
    w("# Transforms: each fits on training values and returns (train, test, state)")
    for kind in kinds:
        w("")
        out.extend(inspect.getsource(getattr(T, f"t_{kind}")).rstrip().splitlines())
    for kind in inv:
        w("")
        out.extend(inspect.getsource(getattr(T, f"inv_{kind}")).rstrip().splitlines())
    w("")
    w("FORWARD = {" + ", ".join(f"{x!r}: t_{x}" for x in kinds) + "}")
    w("INVERSE = {" + ", ".join(f"{x!r}: inv_{x}" for x in inv) + "}")
    w("")
    w("")
    w("def main():")
    w("    torch.manual_seed(SEED)")
    w("    np.random.seed(SEED)")
    w("    # 1. Load the data and keep the chosen columns")
    out.extend(_load_lines(spec))
    w("    df.columns = [str(c).strip() for c in df.columns]")
    w("    cols = CONTINUOUS + OUTPUTS + ([SPLIT_COLUMN] if SPLIT_COLUMN else [])")
    w("    df = df[cols].copy()")
    w("    for c in CONTINUOUS + OUTPUTS:")
    w("        df[c] = pd.to_numeric(df[c], errors='coerce')")
    w("    n_rows = len(df)")
    w("    df = df.dropna()")
    w("    print(f'Loaded {n_rows} rows, kept {len(df)} after removing rows with missing values.')")
    w("    X = df[CONTINUOUS].to_numpy(dtype=float)")
    w("    Y = df[OUTPUTS].to_numpy(dtype=float)  # one column per output")
    w("    cont_cols, cat_cols, source_cols = list(range(len(CONTINUOUS))), [], []")
    w("")
    w("    # 2. Train / test split")
    w("    if SPLIT_COLUMN:")
    w("        labels = df[SPLIT_COLUMN].astype(str).str.strip().str.lower().to_numpy()")
    w("        train_lab = 'train' if np.any(labels == 'train') else f'train_{TRAIN_FOLD}'")
    w("        train_idx, test_idx = np.flatnonzero(labels == train_lab), np.flatnonzero(labels == 'test')")
    w("    else:")
    w("        idx = np.random.default_rng(SEED).permutation(len(Y)) if SHUFFLE else np.arange(len(Y))")
    w("        n_test = int(round(len(Y) * TEST_FRACTION))")
    w("        train_idx, test_idx = idx[n_test:], idx[:n_test]")
    w("    print(f'Train rows: {len(train_idx)}, test rows: {len(test_idx)}, outputs: {len(OUTPUTS)}')")
    w("")
    w("    # 3. Transform each variable (fit on the training rows only)")
    w("    X_train, X_test = X[train_idx].copy(), X[test_idx].copy()")
    w("    for j, name in enumerate(CONTINUOUS):")
    w("        kind, params = TRANSFORMS[name]")
    w("        X_train[:, j], X_test[:, j], _ = FORWARD[kind](X_train[:, j], X_test[:, j], **params)")
    w("    Y_train_s, Y_test_s, inverses = [], [], []")
    w("    for j, name in enumerate(OUTPUTS):")
    w("        kind, params = TRANSFORMS[name]")
    w("        a, b, state = FORWARD[kind](Y[train_idx, j], Y[test_idx, j], **params)")
    w("        Y_train_s.append(a)")
    w("        Y_test_s.append(b)")
    w("        inverses.append(lambda v, kind=kind, state=state: INVERSE[kind](np.asarray(v), state))")
    w("    Y_train_s, Y_test_s = np.column_stack(Y_train_s), np.column_stack(Y_test_s)")
    w("    X_train = torch.tensor(X_train, dtype=DTYPE)")
    w("    X_test = torch.tensor(X_test, dtype=DTYPE)")
    w("    T = len(OUTPUTS)")
    w("")
    w("    # 4. Build the multitask GP: the Builder's kernel on the inputs, shared by every output")
    out.extend(_kernel_lines(spec))
    w("    model = MTGPR(")
    w("        X_train,")
    w("        torch.tensor(Y_train_s, dtype=DTYPE),")
    w("        num_tasks=T,")
    w("        rank_kernel=TASK_RANK,")
    w("        kernel_module=gpytorch.kernels.MultitaskKernel(kernel, num_tasks=T, rank=TASK_RANK),")
    w("        mean_module=gpytorch.means.MultitaskMean(gpytorch.means.ConstantMean(), num_tasks=T),")
    w("        likelihood=gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=T),")
    w("    )")
    w("    print(model)")
    w("")
    w("    # 5. Train")
    trainer_cls = "RecordingTrainer" if tr.record else "GPTrainer"
    w(f"    trainer = {trainer_cls}(")
    w("        model=model, num_inits=NUM_INITS, seed=TRAIN_SEED, device=DEVICE, dtype=DTYPE, n_jobs=N_JOBS,")
    if tr.optimizer == "adam":
        w("        optimizer_class=torch.optim.Adam, optimizer_kwargs=OPTIMIZER_KWARGS, num_epochs=NUM_EPOCHS,")
    else:
        w("        optimizer_class=LBFGSScipy, optimizer_kwargs=OPTIMIZER_KWARGS,")
    if tr.record:
        w("        record_every=RECORD_EVERY, x_names=CONTINUOUS,")
    w("    )")
    w("    start = time.time()")
    w("    results = trainer.train()")
    w("    train_time_s = time.time() - start")
    w("    losses = [r['loss'] for r in results if r.get('loss') is not None]")
    w("    print(f'Training took {train_time_s:.1f} s. Best loss {min(losses):.4f} over {len(losses)} restarts.')")
    w("")
    w("    # 6. Evaluate every output on the test rows (original units)")
    w("    scores = {}")
    w("    if len(test_idx) > 0:")
    w("        mean_s, _, _, std_s = evaluate_gp_model(model, X_test)")
    w("        mean_s = mean_s.detach().cpu().numpy().reshape(len(test_idx), T)")
    w("        std_s = std_s.detach().cpu().numpy().reshape(len(test_idx), T)")
    w("        for j, name in enumerate(OUTPUTS):")
    w("            y_true = Y[test_idx, j]")
    w("            y_pred = inverses[j](mean_s[:, j])")
    w("            lo, hi = inverses[j](mean_s[:, j] - 1.959964 * std_s[:, j]), inverses[j](mean_s[:, j] + 1.959964 * std_s[:, j])")
    w("            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)")
    w("            sd = y_true.std()")
    w("            rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))")
    w("            nis = float(np.mean((hi - lo) + 40 * (np.clip(lo - y_true, 0, None) + np.clip(y_true - hi, 0, None))))")
    w("            scores[name] = {'RRMSE': rmse / sd if sd > 0 else float('nan'),")
    w("                            'NIS': nis / sd if sd > 0 else float('nan'),")
    w("                            'coverage': float(np.mean((y_true >= lo) & (y_true <= hi)))}")
    w("            s = scores[name]")
    w("            print(f\"{name}: Test RRMSE {s['RRMSE']:.4f}   Test NIS {s['NIS']:.4f}   (coverage {s['coverage']:.0%})\")")
    w("")
    if tr.record:
        w("    # 7. Save the model, every restart's training history and every output's test predictions")
        w("    save_multitask_run(")
        w("        RUN_FILE, trainer, results, X_test=X_test, Y_test=Y[test_idx], Y_test_scaled=Y_test_s,")
        w("        inverses=inverses, outputs=OUTPUTS, train_idx=train_idx, test_idx=test_idx, x_names=CONTINUOUS,")
        w('        script_path=globals().get("__file__"),')
        w('        settings={k: v for k, v in globals().items() if k.isupper() and k not in ("FORWARD", "INVERSE", "DTYPE")},')
        w("    )")
        w("    print(f'Saved the training history to {RUN_FILE}')")
    w("    if os.environ.get('GPPLUS_STUDY_RESULT') and scores:  # GP+ GUI's study runner: one JSON line per fit")
    w("        row = {'fold': None, 'n_train': int(len(train_idx)), 'n_test': int(len(test_idx)),")
    w("               'time_s': train_time_s, 'n_restarts': len(losses)}")
    w("        for key in ('RRMSE', 'NIS', 'coverage'):  # the mean over the outputs, and each output's own")
    w("            row[key] = float(np.nanmean([s[key] for s in scores.values()]))")
    w("            row.update({f'{key}[{n}]': s[key] for n, s in scores.items()})")
    w("        with open(os.environ['GPPLUS_STUDY_RESULT'], 'a', encoding='utf-8') as f:")
    w("            f.write(json.dumps(row) + '\\n')")
    if save_model:
        w(f"    model.save({spec.name + '_model.pth'!r})")
    w("")
    w("")
    w('if __name__ == "__main__":')
    w("    main()")
    w("")
    return "\n".join(x for x in out)
