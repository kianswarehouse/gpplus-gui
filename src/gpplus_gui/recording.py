"""Record how GPplus trains a model and save it as a ``.gprun`` file (see ``runfile.py``).

Generated scripts use this when "Save training history" is on::

    trainer = RecordingTrainer(model=model, num_inits=16, seed=42)
    results = trainer.train()
    save_training_run("my_gp.gprun", trainer, results, X_test=X_test, y_test=y_test, ...)

Why a trainer subclass: GPplus runs every restart in its own worker process and only
returns ``loss`` and ``state_dict``, so anything a callback collects in the worker is
lost. ``RecordingTrainer`` adds a ``TraceRecorder`` callback and sends what it collected
back with each result (``result["trace"]``). If GPplus later returns callback data
itself, this file is the only place to change.

Like ``adapter.py``, this file imports GPplus.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import math
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import gpytorch
import numpy as np
import torch
from gpplus.training import GPTrainer, evaluate_gp_model
from gpplus.training.callbacks import Callback

from . import livetrace, runfile

# Traces finished in this process, keyed by thread (CUDA runs use threads, CPU runs use processes).
_FINISHED: dict[int, dict] = {}
_RUN_INDEX: dict[int, int] = {}  # the restart each thread is training, for the live files

_LEAF_LABELS = {
    "raw_lengthscale": "Lengthscale ω (log10)",
    "raw_outputscale": "Output scale (log10)",
    "raw_period": "Period (log10)",
    "raw_noise": "Noise (log10)",
    "raw_constant": "Mean constant",
    "projection_matrix": "Latent map",
}


# ---------------------------------------------------------------------------
# Hyperparameters as one flat vector
# ---------------------------------------------------------------------------
def hyper_columns(model, x_names: Optional[Sequence[str]] = None) -> list[dict]:
    """One entry per scalar model parameter, in the order of ``theta_vector``.

    Values are reported after each parameter's constraint (the numbers GPplus prints,
    e.g. log10 for its kernels); unconstrained parameters are reported as they are.
    """
    cols = []
    for name, param, _constraint in model.named_parameters_and_constraints():
        leaf = name.split(".")[-1]
        what = _LEAF_LABELS.get(leaf, leaf)
        n = param.numel()
        for i in range(n):
            where = ""
            if n > 1:
                if "cat_" in name:
                    where = f"categorical {i}"
                elif "source_" in name:
                    where = f"source {i}"
                elif leaf == "raw_lengthscale" and x_names and i < len(x_names):
                    where = str(x_names[i])
                else:
                    where = str(i)
            cols.append({"name": f"{name}[{i}]" if n > 1 else name, "param": name, "index": i,
                         "label": f"{what}, {where}" if where else what})
    return cols


def theta_vector(model) -> np.ndarray:
    """All scalar parameters after their constraints, as one float64 vector."""
    out = []
    with torch.no_grad():
        for _name, param, constraint in model.named_parameters_and_constraints():
            value = constraint.transform(param) if constraint is not None else param
            out.append(value.detach().reshape(-1).double().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def set_theta(model, theta) -> None:
    """Put a vector from ``theta_vector`` back into the model (inverse of the constraints)."""
    theta = torch.as_tensor(np.asarray(theta, dtype=np.float64))
    i = 0
    with torch.no_grad():
        for _name, param, constraint in model.named_parameters_and_constraints():
            n = param.numel()
            value = theta[i:i + n].reshape(param.shape).to(param.dtype)
            param.copy_(constraint.inverse_transform(value) if constraint is not None else value)
            i += n


def _curve_points(iters: np.ndarray, k: int) -> np.ndarray:
    """Up to ``k`` row indices spread evenly over the recorded iterations, first and last included."""
    n = len(iters)
    if n <= k:
        return np.arange(n)
    return np.unique(np.r_[np.linspace(0, n - 1, k).round().astype(int), n - 1])


# ---------------------------------------------------------------------------
# Recording during training
# ---------------------------------------------------------------------------
class TraceRecorder(Callback):
    """Keeps the loss and every hyperparameter at each iteration of one restart.

    L-BFGS: one record per accepted L-BFGS iteration. Adam (and other torch
    optimizers): one record per epoch. ``every`` keeps only every n-th record.

    Time spent recording (copying the hyperparameters, the starting loss, writing the
    live file) is measured on its own as ``record_s``; ``fit_s`` is the optimizer's time
    without it, so the reported training cost is not inflated by watching it.
    """

    def __init__(self, every: int = 1, x_names: Optional[Sequence[str]] = None, num_inits: Optional[int] = None,
                 fold: Optional[int] = None, n_folds: Optional[int] = None):
        self.every = max(1, int(every))
        self.fold, self.n_folds = fold, n_folds
        self.x_names = list(x_names) if x_names is not None else None
        self.num_inits = num_inits

    def on_train_start(self, context: dict) -> None:
        t = time.perf_counter()
        self.model = context["model"]
        self.iters: list[int] = []
        self.losses: list[float] = []
        self.thetas: list[np.ndarray] = []
        self.by_iteration = False
        self.theta_init = theta_vector(self.model)
        self.init_loss = self._loss_now(context.get("trainer"))
        self.live = None
        folder = livetrace.live_dir()
        if folder is not None:
            try:
                labels = [c["label"] for c in hyper_columns(self.model, x_names=self.x_names)]
                self.live = livetrace.LiveWriter(folder, _RUN_INDEX.get(threading.get_ident(), 0), {
                    "labels": labels, "theta_init": [float(v) for v in self.theta_init],
                    "init_loss": self.init_loss, "num_inits": self.num_inits,
                    "fold": self.fold, "n_folds": self.n_folds})
            except Exception:  # noqa: BLE001  (watching is optional)
                self.live = None
        self.start_s = time.perf_counter() - t  # recording work before the optimizer starts
        self.iter_s = 0.0  # recording work inside the optimizer's iterations
        self.t0 = time.perf_counter()

    def _loss_now(self, run) -> float:
        """The training loss at the starting point (before the optimizer moves)."""
        try:
            mll = (getattr(run, "mll_class", None) or gpytorch.mlls.ExactMarginalLogLikelihood)(
                self.model.likelihood, self.model)
            jitter = float(getattr(run, "cholesky_jitter", 1e-6))
            with torch.no_grad(), gpytorch.settings.cholesky_jitter(jitter):
                self.model.train()
                x, y = self.model.train_inputs[0], self.model.train_targets
                return float(-mll(self.model(x), y).item())
        except Exception:  # noqa: BLE001  (a bad start is itself worth recording)
            return float("nan")

    def register_with_optimizer(self, optimizer, model=None, trainer=None) -> None:
        if hasattr(optimizer, "set_iteration_callback"):
            self.by_iteration = True
            optimizer.set_iteration_callback(self._on_iteration)

    def _record(self, it: int, loss: float) -> None:
        if it % self.every == 0 or it == 1:
            t = time.perf_counter()
            theta = theta_vector(self.model)
            self.iters.append(int(it))
            self.losses.append(float(loss))
            self.thetas.append(theta)
            if self.live is not None:
                self.live.add(it, loss, theta)
            self.iter_s += time.perf_counter() - t

    def _on_iteration(self, n_iter: int, loss: float) -> None:
        self._record(n_iter, loss)

    def on_epoch_end(self, context: dict) -> None:
        if not self.by_iteration:
            self._record(int(context["epoch"]) + 1, float(context["loss"]))

    def on_train_end(self, context: dict) -> None:
        total = time.perf_counter() - self.t0
        t = time.perf_counter()
        if self.live is not None:
            self.live.close(loss=float(self.losses[-1]) if self.losses else None)
        end_s = time.perf_counter() - t
        P = len(self.theta_init)
        _FINISHED[threading.get_ident()] = {
            "iter": np.asarray(self.iters, dtype=np.int32),
            "loss": np.asarray(self.losses, dtype=np.float32),
            "theta": np.asarray(self.thetas, dtype=np.float64).reshape(-1, P),  # saved as float32
            "theta_init": self.theta_init,
            "init_loss": self.init_loss,
            "n_iter": int(self.iters[-1]) if self.iters else 0,
            "n_logged": len(self.iters),  # recorded iterations (every record_every-th)
            "optimizer_time_s": total,  # includes the recording done inside the iterations
            "record_s": self.start_s + self.iter_s + end_s,  # all recording time of this restart
            "fit_s": max(total - self.iter_s, 0.0),  # the optimizer's own time, recording taken out
        }


class RecordingTrainer(GPTrainer):
    """``gpplus.training.GPTrainer`` that also returns each restart's training history.

    Takes the same arguments as GPTrainer, plus ``record_every`` (keep every n-th
    iteration; 1 keeps all). Each result gets ``result["trace"]``.
    """

    def __init__(self, *args, record_every: int = 1, x_names: Optional[Sequence[str]] = None,
                 fold: Optional[int] = None, n_folds: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.record_every = int(record_every)
        self.fold = fold  # which training fold this is (live view and the saved run show it)
        self.callbacks = list(self.callbacks) + [
            TraceRecorder(every=self.record_every, x_names=x_names, num_inits=getattr(self, "num_inits", None),
                          fold=fold, n_folds=n_folds)]
        self.train_time_s: Optional[float] = None

    def train_single_process(self, run_index: int, run_device=None):
        key = threading.get_ident()
        _FINISHED.pop(key, None)
        _RUN_INDEX[key] = int(run_index)
        t0 = time.perf_counter()
        result = super().train_single_process(run_index, run_device=run_device)
        trace = _FINISHED.pop(key, None) or {}
        trace["wall_s"] = time.perf_counter() - t0
        result["trace"] = trace
        return result

    def train(self):
        t0 = time.perf_counter()
        results = super().train()
        self.train_time_s = time.perf_counter() - t0
        return results


def timing_summary(results: list, train_wall_s: Optional[float] = None) -> dict:
    """Optimizer time and recording time, summed over restarts (they may run in parallel).

    With ``train_wall_s`` (the wall clock of ``trainer.train()``, recording included) it also splits that wall
    time: ``train_s`` is the training without the recording (the wall time times the optimizer's share of the
    restarts' own time), ``record_wall_s`` the rest. ``n_logged``: recorded iterations of all restarts.
    """
    tr = [r.get("trace") or {} for r in results]
    fit = sum(float(t.get("fit_s") or 0) for t in tr)
    rec = sum(float(t.get("record_s") or 0) for t in tr)
    out = {"fit_s": fit, "record_s": rec, "record_share": rec / (fit + rec) if fit + rec > 0 else None,
           "n_logged": sum(int(t["n_logged"]) if t.get("n_logged") is not None else
                           (len(t["iter"]) if t.get("iter") is not None else 0) for t in tr)}
    if train_wall_s is not None:
        share = fit / (fit + rec) if fit + rec > 0 else 1.0
        out.update(train_wall_s=float(train_wall_s), train_s=float(train_wall_s) * share,
                   record_wall_s=float(train_wall_s) * (1.0 - share))
    return out


def logging_summary(path) -> dict:
    """What recording cost, for one saved run: ``train_s`` (training without recording, wall clock),
    ``train_wall_s`` (with it), ``record_wall_s``, ``save_s`` (scoring and saving after training), ``log_s``
    (``record_wall_s + save_s``), ``n_logged`` (recorded iterations) and ``gprun_bytes`` (file size)."""
    run = runfile.load_run(path)
    return run.log_info


# ---------------------------------------------------------------------------
# Test metrics
# ---------------------------------------------------------------------------
def test_metrics(mean_s, std_s, y_scaled, mean_o=None, y_orig=None, lower_o=None, upper_o=None) -> dict:
    """Accuracy and calibration on the test rows.

    NLPD, CRPS, coverage and z-scores use scaled y units, where the GP's predictive
    distribution is Gaussian. RMSE / MAE / RRMSE and NIS use original y units when given;
    NIS uses the 95% interval mean ± 1.96 std mapped through the inverse y transform.
    """
    mean_s, std_s, y_s = (np.asarray(a, dtype=float).reshape(-1) for a in (mean_s, std_s, y_scaled))
    sd = np.maximum(std_s, 1e-300)
    z = (y_s - mean_s) / sd
    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    out = {
        "nlpd": float(np.mean(0.5 * np.log(2 * math.pi * sd ** 2) + 0.5 * z ** 2)),
        "crps": float(np.mean(sd * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi)))),
        "coverage95": float(np.mean(np.abs(z) <= 1.959964)),
        "z_mean": float(np.mean(z)),
        "z_std": float(np.std(z)),
        "mean_std": float(np.mean(sd)),
    }
    alpha, zq = 0.05, 1.959964
    if lower_o is not None and upper_o is not None and y_orig is not None:
        yy, lo, hi = (np.asarray(a, dtype=float).reshape(-1) for a in (y_orig, lower_o, upper_o))
    else:
        yy, lo, hi = y_s, mean_s - zq * sd, mean_s + zq * sd
    denom = max(float(np.std(yy)), 1e-12)
    width = hi - lo
    outside = (2 / alpha) * (np.clip(lo - yy, 0, None) + np.clip(yy - hi, 0, None))
    out.update(nis=float(np.mean(width + outside)) / denom, nis_width=float(np.mean(width)) / denom,
               nis_outside=float(np.mean(outside)) / denom)
    if mean_o is not None and y_orig is not None:
        mo, yo = np.asarray(mean_o, dtype=float).reshape(-1), np.asarray(y_orig, dtype=float).reshape(-1)
        err = mo - yo
        rmse = float(np.sqrt(np.mean(err ** 2)))
        out.update(rmse=rmse, mae=float(np.mean(np.abs(err))),
                   rrmse=rmse / float(np.std(yo)) if np.std(yo) > 0 else float("nan"),
                   r2=1 - float(np.sum(err ** 2) / np.sum((yo - yo.mean()) ** 2)) if np.std(yo) > 0 else float("nan"))
    else:
        err = mean_s - y_s
        rmse = float(np.sqrt(np.mean(err ** 2)))
        out.update(rmse=rmse, mae=float(np.mean(np.abs(err))),
                   rrmse=rmse / float(np.std(y_s)) if np.std(y_s) > 0 else float("nan"))
    return out


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def _np(a, dtype=np.float64):
    if a is None:
        return None
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=dtype)


def _version(pkg: str) -> str:
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:  # noqa: BLE001
        return "unknown"


def save_multitask_run(path, trainer: GPTrainer, results: list, *, X_test, Y_test, Y_test_scaled,
                       inverses: Sequence[Callable], outputs: Sequence[str], **kwargs) -> Path:
    """A multi-output run: the ordinary run file (restarts, histories, the selected model) plus every output's
    test predictions (arrays with one column per output) and test metrics (``metrics_per_output``; ``metrics``
    holds their means, so tables and summaries have one number per score)."""
    kwargs.setdefault("per_restart_predictions", False)
    kwargs["test_curve_points"] = 0
    path = save_training_run(path, trainer, results, **kwargs)
    model = trainer.model
    Y_test, Y_s = np.asarray(Y_test, dtype=float), np.asarray(Y_test_scaled, dtype=float)
    update: dict = {"outputs": list(outputs), "multi_output": True}
    arrays: dict = {}
    if X_test is not None and len(Y_s):
        mean, _lo, _hi, std = evaluate_gp_model(model, X_test)
        mean, std = _np(mean.detach()).reshape(len(Y_s), -1), _np(std.detach()).reshape(len(Y_s), -1)
        mean_o = np.column_stack([inverses[j](mean[:, j]) for j in range(mean.shape[1])])
        lo_o = np.column_stack([inverses[j](mean[:, j] - 1.959964 * std[:, j]) for j in range(mean.shape[1])])
        hi_o = np.column_stack([inverses[j](mean[:, j] + 1.959964 * std[:, j]) for j in range(mean.shape[1])])
        per = [test_metrics(mean[:, j], std[:, j], Y_s[:, j], mean_o[:, j], Y_test[:, j], lo_o[:, j], hi_o[:, j])
               for j in range(mean.shape[1])]
        keys = set.intersection(*(set(m) for m in per)) if per else set()
        avg = {k: float(np.mean([m[k] for m in per if m[k] is not None])) for k in keys
               if all(isinstance(m[k], (int, float)) or m[k] is None for m in per)
               and any(m[k] is not None for m in per)}
        update["test"] = {"n": int(len(Y_s)), "metrics": avg, "metrics_per_output": per, "prediction_rows": "selected"}
        arrays = {"y_test": Y_test.astype(np.float32), "y_test_scaled": Y_s.astype(np.float32),
                  "test_mean": mean[None].astype(np.float32), "test_std": std[None].astype(np.float32),
                  "test_mean_original": mean_o[None].astype(np.float32)}
    runfile.add_arrays(path, arrays, update)
    return Path(path)


def save_training_run(
    path,
    trainer: GPTrainer,
    results: list,
    *,
    X_test=None,
    y_test=None,
    y_test_scaled=None,
    to_original_y: Optional[Callable] = None,
    train_idx=None,
    test_idx=None,
    x_names: Optional[Sequence[str]] = None,
    settings: Optional[dict] = None,
    store_data: bool = True,
    per_restart_predictions: bool = True,
    test_curve_points: int = 30,
    name: Optional[str] = None,
    keep_restart_predictions: bool = False,
    environment: Optional[dict] = None,
    script_path=None,
    kernel_flow: Optional[dict] = None,
) -> Path:
    """Save the selected model, every restart's history and test predictions to ``path``.

    With ``per_restart_predictions`` (deployment mode off), every restart is also scored on
    the test set at up to ``test_curve_points`` of its recorded iterations, after training,
    so this never slows training down or changes it: the test RRMSE / NIS vs iteration
    curves. The time it takes is saved as ``test_curve_time_s``.

    Only the selected restart's test predictions are stored (the other restarts keep their
    scores in the restart table). ``keep_restart_predictions=True`` stores every restart's
    predictions too, as format version 1 did: with thousands of test points that is most
    of the file. ``X_test`` is stored only for 1D models (the fit plot needs it); the test
    rows are in the data file at ``test_idx`` either way.

    ``trainer.model`` must already hold the selected (lowest loss) state, as it does
    after ``trainer.train()``. ``y_test`` is in original units, ``y_test_scaled`` in the
    units the model was trained on; ``to_original_y`` maps scaled predictions back.
    """
    t_save0 = time.perf_counter()  # everything below is saving and after-training scoring (save_s)
    model = trainer.model
    cols = hyper_columns(model, x_names=x_names)
    P = len(cols)
    results = sorted(results, key=lambda r: int(r.get("run_index", 0)))
    R = len(results)

    have_test = X_test is not None and y_test_scaled is not None and len(y_test_scaled) > 0
    n_test = len(y_test_scaled) if have_test else 0
    keep_all = have_test and per_restart_predictions
    all_rows = keep_all and keep_restart_predictions  # every restart's predictions in the file
    pred_rows = R if all_rows else 1
    test_mean = np.full((pred_rows, n_test), np.nan, dtype=np.float32)
    test_std = np.full((pred_rows, n_test), np.nan, dtype=np.float32)
    test_mean_o = np.full((pred_rows, n_test), np.nan, dtype=np.float32)

    valid = [r for r in results if r.get("loss") is not None and r.get("state_dict") is not None
             and math.isfinite(float(r["loss"]))]
    selected = results.index(min(valid, key=lambda r: float(r["loss"]))) if valid else None

    theta_init = np.full((R, P), np.nan)
    theta_final = np.full((R, P), np.nan)
    offsets, it_parts, loss_parts, theta_parts = [0], [], [], []
    rows: list[dict] = []
    y_orig = _np(y_test)
    selected_metrics = None

    def predict(m):
        mean, _lo, _hi, std = evaluate_gp_model(m, X_test)
        mean, std = mean.detach(), std.detach()
        if to_original_y is None:
            return _np(mean), _np(std), None, None, None
        return (_np(mean), _np(std), _np(to_original_y(mean)), _np(to_original_y(mean - 1.959964 * std)),
                _np(to_original_y(mean + 1.959964 * std)))

    for r_i, res in enumerate(results):
        tr = res.get("trace") or {}
        row = {"restart": r_i, "run_index": int(res.get("run_index", r_i)), "loss": res.get("loss"),
               "init_loss": tr.get("init_loss"), "n_iter": tr.get("n_iter"), "wall_s": tr.get("wall_s"),
               "fit_s": tr.get("fit_s"), "record_s": tr.get("record_s"),
               "n_logged": tr.get("n_logged", len(tr["iter"]) if tr.get("iter") is not None else None),
               "error": res.get("error")}
        if tr.get("theta_init") is not None and len(tr["theta_init"]) == P:
            theta_init[r_i] = tr["theta_init"]
        if tr.get("theta") is not None and len(tr["iter"]):
            it_parts.append(tr["iter"])
            loss_parts.append(tr["loss"])
            theta_parts.append(tr["theta"])
        offsets.append(offsets[-1] + (len(tr["iter"]) if tr.get("iter") is not None else 0))
        if res.get("state_dict") is not None:
            m = model if r_i == selected else copy.deepcopy(model)
            if r_i != selected:
                m.load_state_dict(res["state_dict"])
            theta_final[r_i] = theta_vector(m)
            if have_test and (keep_all or r_i == selected):
                try:
                    mean_s, std_s, mean_o, lo_o, hi_o = predict(m)
                    if all_rows or r_i == selected:
                        k = r_i if all_rows else 0
                        test_mean[k], test_std[k] = mean_s, std_s
                        if mean_o is not None:
                            test_mean_o[k] = mean_o
                    metrics = test_metrics(mean_s, std_s, y_test_scaled, mean_o, y_orig, lo_o, hi_o)
                    if r_i == selected:
                        selected_metrics = metrics
                    row.update({f"test_{a}": b for a, b in metrics.items()
                                if a in ("rrmse", "nis", "rmse", "nlpd", "crps", "coverage95")})
                except Exception as exc:  # noqa: BLE001
                    row["test_error"] = str(exc)
        row["selected"] = r_i == selected
        rows.append(row)

    # Test score along each restart's path (after training, from the recorded hyperparameters).
    c_off, c_it, c_rrmse, c_nis = [0], [], [], []
    t_curve = time.perf_counter()
    if keep_all and test_curve_points > 0:
        probe = copy.deepcopy(model)
        for r_i, res in enumerate(results):
            tr = res.get("trace") or {}
            pts = []
            if tr.get("theta") is not None and len(tr.get("iter", [])):
                its, th = np.asarray(tr["iter"]), np.asarray(tr["theta"], dtype=np.float64)
                pts = [(0, theta_init[r_i])] if np.all(np.isfinite(theta_init[r_i])) else []
                pts += [(int(its[j]), th[j]) for j in _curve_points(its, max(test_curve_points - 1, 1))]
            for it, th in pts:
                try:
                    set_theta(probe, th)
                    probe.train()  # drops GPyTorch's cached prediction strategy from the last iterate
                    mean_s, std_s, mean_o, lo_o, hi_o = predict(probe)
                    m_ = test_metrics(mean_s, std_s, y_test_scaled, mean_o, y_orig, lo_o, hi_o)
                    c_it.append(it)
                    c_rrmse.append(m_["rrmse"])
                    c_nis.append(m_["nis"])
                except Exception:  # noqa: BLE001  (an unstable iterate: leave a gap)
                    continue
            c_off.append(len(c_it))
    test_curve_time_s = time.perf_counter() - t_curve

    # Kernel flow rho along each restart's path (training data only, so also in deployment mode). Fixed seeded
    # subsets, the same for every restart and iteration (gpplus_gui.kflow); up to test_curve_points per restart.
    kf_off, kf_it, kf_rho = [0], [], []
    t_kf = time.perf_counter()
    if kernel_flow:
        from . import kflow

        kf_subs = kflow.subsets(int(model.train_targets.shape[-1]), **{**kflow.DEFAULTS, **{
            k: v for k, v in kernel_flow.items() if k in kflow.DEFAULTS}})
        kf_jitter = float(getattr(trainer, "cholesky_jitter", 1e-6) or 1e-6)
        kf_probe = copy.deepcopy(model)
        n_pts = max(int(kernel_flow.get("points", test_curve_points or 30)), 2)
        for r_i, res in enumerate(results):
            tr = res.get("trace") or {}
            pts = []
            if tr.get("theta") is not None and len(tr.get("iter", [])):
                its, th = np.asarray(tr["iter"]), np.asarray(tr["theta"], dtype=np.float64)
                pts = [(0, theta_init[r_i])] if np.all(np.isfinite(theta_init[r_i])) else []
                pts += [(int(its[j]), th[j]) for j in _curve_points(its, n_pts - 1)]
            vals = kflow.curve(kf_probe, [th for _, th in pts], set_theta, kf_subs, kf_jitter)
            for (it, _), v in zip(pts, vals):
                if v is not None and math.isfinite(v):
                    kf_it.append(it)
                    kf_rho.append(v)
            kf_off.append(len(kf_it))
            if np.all(np.isfinite(theta_final[r_i])):
                v = kflow.curve(kf_probe, [theta_final[r_i]], set_theta, kf_subs, kf_jitter)[0]
                rows[r_i]["kflow_rho"] = v  # at the restart's final hyperparameters
    kf_time_s = time.perf_counter() - t_kf

    arrays: dict[str, np.ndarray] = {
        "theta_init": theta_init,
        "theta_final": theta_final,
        "trace_offsets": np.asarray(offsets, dtype=np.int32),
        "trace_iter": np.concatenate(it_parts).astype(np.int32) if it_parts else np.zeros(0, np.int32),
        "trace_loss": np.concatenate(loss_parts).astype(np.float32) if loss_parts else np.zeros(0, np.float32),
        "trace_theta": (np.concatenate(theta_parts).astype(np.float32) if theta_parts
                        else np.zeros((0, P), np.float32)),
    }
    # per_restart: every restart was scored. prediction_rows: which restarts' predictions are stored.
    test_info: dict = {"n": n_test, "per_restart": bool(keep_all), "prediction_rows": "all" if all_rows else "selected"}
    if len(c_off) > 1:
        arrays.update(test_curve_offsets=np.asarray(c_off, dtype=np.int32),
                      test_curve_iter=np.asarray(c_it, dtype=np.int32),
                      test_curve_rrmse=np.asarray(c_rrmse, dtype=np.float32),
                      test_curve_nis=np.asarray(c_nis, dtype=np.float32))
        test_info["curve_points"] = int(test_curve_points)
        test_info["test_curve_time_s"] = test_curve_time_s  # after training, not part of it
    if len(kf_off) > 1:
        arrays.update(kflow_curve_offsets=np.asarray(kf_off, dtype=np.int32),
                      kflow_curve_iter=np.asarray(kf_it, dtype=np.int32),
                      kflow_curve_rho=np.asarray(kf_rho, dtype=np.float32))
    if have_test:
        arrays.update(test_mean=test_mean, test_std=test_std, y_test_scaled=_np(y_test_scaled, np.float32))
        if to_original_y is not None:
            arrays["test_mean_original"] = test_mean_o
        if y_orig is not None:
            arrays["y_test"] = y_orig.astype(np.float32)  # for plots: metrics were computed in float64 above
        if selected_metrics is not None:
            test_info["metrics"] = selected_metrics
    if train_idx is not None:
        arrays["train_idx"] = _np(train_idx, np.int32)
    if test_idx is not None:
        arrays["test_idx"] = _np(test_idx, np.int32)
    one_d = model.train_inputs[0].shape[-1] == 1
    if store_data:
        arrays["X_train"] = _np(model.train_inputs[0])  # float64: rebuilds the model exactly
        arrays["y_train"] = _np(model.train_targets)
        if X_test is not None and (one_d or test_idx is None):
            arrays["X_test"] = _np(X_test, np.float32)  # the 1D fit plot; otherwise the data file has it at test_idx
    if to_original_y is not None:
        arrays["y_train_original"] = _np(to_original_y(model.train_targets.detach()))
    if one_d and selected is not None:  # 1D: the fitted curve for plotting
        xs = model.train_inputs[0].detach().reshape(-1)
        if X_test is not None and len(X_test):
            xs = torch.cat([xs, torch.as_tensor(X_test, dtype=xs.dtype).reshape(-1)])
        lo, hi = float(xs.min()), float(xs.max())
        pad = 0.05 * (hi - lo or 1.0)
        grid = torch.linspace(lo - pad, hi + pad, 300, dtype=xs.dtype).reshape(-1, 1)
        try:
            mean, _l, _h, std = evaluate_gp_model(model, grid)
            mean, std = mean.detach(), std.detach()
            back = to_original_y or (lambda t: t)
            arrays.update(grid_x=_np(grid.reshape(-1)), grid_mean=_np(back(mean), np.float32),
                          grid_lower=_np(back(mean - 1.959964 * std), np.float32),
                          grid_upper=_np(back(mean + 1.959964 * std), np.float32))
        except Exception:  # noqa: BLE001
            pass
    for k, v in model.state_dict().items():
        arrays[f"state/{k}"] = _np(v)

    opt = getattr(trainer, "optimizer_class", None)
    manifest = {
        "name": name or Path(path).stem,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "gpplus_version": _version("gpplus"),
        "gui_version": _version("gpplus-gui"),
        "torch_version": torch.__version__,
        "hypers": cols,
        "restarts": rows,
        "selected": selected,
        "test": test_info,
        "fold": getattr(trainer, "fold", None),
        "train_time_s": getattr(trainer, "train_time_s", None),  # wall clock of trainer.train(), recording included
        "timing": timing_summary(results, getattr(trainer, "train_time_s", None)),  # train_s: recording taken out
        "trainer": {
            "optimizer": getattr(opt, "__name__", str(opt)),
            "optimizer_kwargs": getattr(trainer, "optimizer_kwargs", {}),
            "num_inits": getattr(trainer, "num_inits", R),
            "num_epochs": getattr(trainer, "num_epochs", None),
            "seed": getattr(trainer, "seed", None),
            "cholesky_jitter": getattr(trainer, "cholesky_jitter", None),
            "initializer": type(getattr(trainer, "initializer", None)).__name__,
            "record_every": getattr(trainer, "record_every", None),
        },
        "model": {"n_train": int(model.train_targets.shape[0]), "n_inputs": int(model.train_inputs[0].shape[-1]),
                  "summary": str(model)},
        "settings": settings or {},
        "environment": environment,  # gpplus_gui.runenv: times, versions, computer, threads, data fingerprint
        "kernel_flow": ({**kernel_flow, "curve_time_s": kf_time_s} if kernel_flow else None),  # after training
    }
    texts = {}
    if script_path:
        try:
            texts["script.py"] = Path(script_path).read_text(encoding="utf-8")  # the exact script that ran
        except OSError:
            pass
    out = runfile.save_run(path, manifest, arrays, texts=texts)
    # The cost of keeping this history, measured once the file exists (a small member added afterwards).
    # save_s splits into test_curve_s (test scores along each path), kflow_s (kernel flow rho along each path) and
    # the rest (final predictions, packing and writing the file).
    runfile.add_json(out, "logging.json", {"save_s": time.perf_counter() - t_save0,
                                           "test_curve_s": test_curve_time_s, "kflow_s": kf_time_s,
                                           "gprun_bytes": Path(out).stat().st_size})
    return out


# ---------------------------------------------------------------------------
# Test scores while training (live view only)
# ---------------------------------------------------------------------------
LIVE_SCORE_EVERY_S = 1.0  # at most one scoring pass per second (longer if a pass is slow)


def _score_theta(probe, theta, X_test, y_test_scaled, y_orig, to_original_y) -> dict:
    """Test metrics of ``probe`` with its hyperparameters set to ``theta``."""
    set_theta(probe, theta)
    probe.train()  # drops GPyTorch's cached prediction strategy from the last iterate
    mean, _lo, _hi, std = evaluate_gp_model(probe, X_test)
    mean, std = mean.detach(), std.detach()
    if to_original_y is None:
        return test_metrics(_np(mean), _np(std), y_test_scaled)
    return test_metrics(_np(mean), _np(std), y_test_scaled, _np(to_original_y(mean)), y_orig,
                        _np(to_original_y(mean - 1.959964 * std)), _np(to_original_y(mean + 1.959964 * std)))


class _LiveScorer(threading.Thread):
    """Reads the hyperparameters the restarts write to the live folder and scores them on the test rows.

    Runs in the script's main process, which only waits while the workers train: the workers
    never see the test data and their code is unchanged. Each pass scores the newest
    iterate of every restart (plus the starting point once and the final iterate), so the
    live curve has about one point per second per restart. Results go to ``s<run_index>.jsonl``
    beside each ``r<run_index>.jsonl``: a header, then ``[iteration, rrmse, nis]`` rows.
    """

    def __init__(self, folder: Path, model, X_test, y_test_scaled, y_test, to_original_y, score_test: bool = True,
                 kernel_flow: Optional[dict] = None):
        super().__init__(daemon=True, name="gpplus-live-test-scores")
        self.folder = Path(folder)
        self.probe = copy.deepcopy(model)
        self.args = (X_test, _np(y_test_scaled), _np(y_test), to_original_y)
        self.score_test = score_test  # off in deployment mode: then only the kernel flow (training data) is scored
        self.kf_subs = None
        if kernel_flow:
            from . import kflow

            self.kf_subs = kflow.subsets(int(model.train_targets.shape[-1]), **{**kflow.DEFAULTS, **{
                k: v for k, v in kernel_flow.items() if k in kflow.DEFAULTS}})
            self.kf_jitter = float(kernel_flow.get("jitter", 1e-6))
        self.stop_event = threading.Event()
        self.busy_s = 0.0  # time spent scoring (for the printout; not training time)
        self.n_scored = 0
        # Rows already in the files belong to an earlier fold: start reading after them.
        self.state: dict[str, dict] = {p.name: self._new(p.stat().st_size) for p in self.folder.glob("r*.jsonl")}

    @staticmethod
    def _new(offset: int = 0) -> dict:
        return {"offset": offset, "partial": "", "header": None, "last": None, "scored": set(), "done": False,
                "out_header": False}

    def run(self) -> None:
        while not self.stop_event.is_set():
            t = time.perf_counter()
            self._pass()
            took = time.perf_counter() - t
            self.stop_event.wait(max(LIVE_SCORE_EVERY_S, 3 * took))  # scoring stays a small share of the CPU
        self._pass()  # the final iterates

    def _pass(self) -> None:
        t = time.perf_counter()
        for p in sorted(self.folder.glob("r*.jsonl")):
            st = self.state.setdefault(p.name, self._new())
            try:
                with open(p, "r", encoding="utf-8") as f:
                    f.seek(st["offset"])
                    chunk = f.read()
                    st["offset"] = f.tell()
            except OSError:
                continue
            lines = (st["partial"] + chunk).split("\n")
            st["partial"] = lines.pop()
            for line in lines:
                try:
                    obj = json.loads(line) if line.strip() else None
                except ValueError:
                    continue
                if isinstance(obj, list):
                    st["last"] = (int(obj[0]), obj[2])
                elif isinstance(obj, dict) and obj.get("done"):
                    st["done"] = True
                elif isinstance(obj, dict):  # header: this restart (re)starts
                    st.update(header=obj, last=None, scored=set(), done=False, out_header=False)
            if st["header"] is None:
                continue
            todo = []
            if 0 not in st["scored"] and st["header"].get("theta_init") is not None:
                todo.append((0, st["header"]["theta_init"]))
            if st["last"] is not None and st["last"][0] not in st["scored"]:
                todo.append(st["last"])
            rows = []
            for it, theta in todo:
                st["scored"].add(it)
                row = [it, None, None, None]
                th = np.asarray(theta, dtype=np.float64)
                if self.score_test:
                    try:
                        m = _score_theta(self.probe, th, *self.args)
                        row[1], row[2] = m["rrmse"], m["nis"]
                    except Exception:  # noqa: BLE001  (an unstable iterate: leave a gap)
                        pass
                if self.kf_subs is not None:
                    from . import kflow

                    row[3] = kflow.curve(self.probe, [th], set_theta, self.kf_subs, self.kf_jitter)[0]
                if any(v is not None for v in row[1:]):
                    rows.append(row)
            if rows:
                self._write(p, st, rows)
        self.busy_s += time.perf_counter() - t

    def _write(self, p: Path, st: dict, rows: list) -> None:
        lines = []
        if not st["out_header"]:
            h = st["header"]
            lines.append(json.dumps({"run_index": h.get("run_index"), "fold": h.get("fold")}))
            st["out_header"] = True
        lines += [json.dumps([int(it), _finite(a), _finite(b), _finite(c)]) for it, a, b, c in rows]
        self.n_scored += len(rows)
        try:
            with open(self.folder / ("s" + p.name[1:]), "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError:
            pass


def _finite(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


class live_test_scores:
    """Score the restarts on the test rows while they train, for the GUI's live view.

    Usage (generated scripts)::

        with live_test_scores(model, X_test, y_test_scaled, y_test, to_original_y, enabled=not DEPLOYMENT_MODE):
            results = trainer.train()

    Does nothing unless the GUI is watching (``GPPLUS_GUI_LIVE`` is set), ``enabled`` is true and
    there are test rows. Training itself never touches the test data: the scoring happens in
    this process, from the hyperparameters the workers already write for the live view.
    """

    def __init__(self, model, X_test, y_test_scaled, y_test=None, to_original_y=None, enabled: bool = True,
                 kernel_flow: Optional[dict] = None):
        self.scorer: Optional[_LiveScorer] = None
        folder = livetrace.live_dir()
        test = enabled and X_test is not None and y_test_scaled is not None and len(y_test_scaled) > 0
        if folder is not None and (test or kernel_flow):  # the kernel flow needs no test data (deployment too)
            try:
                folder.mkdir(parents=True, exist_ok=True)
                self.scorer = _LiveScorer(folder, model, X_test, y_test_scaled, y_test, to_original_y,
                                          score_test=test, kernel_flow=kernel_flow)
            except Exception:  # noqa: BLE001  (watching is optional)
                self.scorer = None

    def __enter__(self):
        if self.scorer is not None:
            self.scorer.start()
        return self

    def __exit__(self, *exc) -> None:
        if self.scorer is not None:
            self.scorer.stop_event.set()
            self.scorer.join()
            print(f"Live test scores: {self.scorer.n_scored} points in {self.scorer.busy_s:.2f} s "
                  "(in the main process, alongside training; for the live view only)")
