"""Predict with a trained run on a new data file.

The model is rebuilt from the Builder's setup and the run's saved parameters (``state_dict``) on the run's own
training rows, so the predictions are exactly the trained model's. New rows get the same preprocessing as the
training rows (each input transform fitted on the training rows, one-hot levels in the training order), and the
predictions come back in original y units: mean, standard deviation (with noise) and the 95% interval.

Checks, each with a clear message: the new file has every input column; categorical / source levels were seen
in training; the run was made with the Builder's current data and preprocessing (its saved training inputs match).
If the new file also has the output column, the test scores are computed too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .preprocess import transform_column


@dataclass
class Prediction:
    table: pd.DataFrame  # the used input columns + y_pred_mean, y_pred_std, y_pred_lower95, y_pred_upper95 (+ y)
    n_dropped: int = 0  # rows with missing inputs, left out
    scores: dict = field(default_factory=dict)  # rrmse, coverage95, ... when the file has the output


def encode(new: pd.DataFrame, spec, design, prepared) -> tuple[np.ndarray, pd.DataFrame, int]:
    """The model inputs for ``new`` (same columns and transforms as training), the rows kept, rows dropped."""
    need = spec.continuous + spec.categorical + spec.sources
    missing = [c for c in need if c not in new.columns]
    if missing:
        raise ValueError(f"The new file is missing input column(s): {', '.join(missing)}. It needs "
                         f"{', '.join(need)}.")
    sub = new.copy()
    for c in spec.continuous:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    before = len(sub)
    sub = sub.dropna(subset=need)
    if sub.empty:
        raise ValueError("No rows with every input filled in.")
    blocks = []
    if spec.continuous:
        Xc = sub[spec.continuous].to_numpy(dtype=float)
        for j, name in zip(design.cont_cols, spec.continuous):
            kind, params, _state = prepared.scaler.x_kinds[j]
            train_col = design.X[prepared.train_idx, j]
            _, Xc[:, spec.continuous.index(name)], _ = transform_column(kind, params, train_col,
                                                                        Xc[:, spec.continuous.index(name)])
        blocks.append(Xc)
    for c in spec.categorical + spec.sources:
        values = sub[c].astype(str)
        known = design.levels[c]
        unseen = sorted(set(values) - set(known))
        if unseen:
            raise ValueError(f"Column {c!r} has level(s) the model never saw in training: {', '.join(unseen)}. "
                             f"Known levels: {', '.join(known)}.")
        blocks.append((values.to_numpy()[:, None] == np.array(known)[None, :]).astype(float))
    X = np.hstack(blocks) if blocks else np.empty((len(sub), 0))
    return X, sub, before - len(sub)


def rebuild(run, spec, design, prepared):
    """The trained model: the Builder's setup with the run's parameters, on the run's training rows."""
    import torch

    from . import adapter

    run = getattr(run, "_parent", run)  # one output of a multi-output run: rebuild the whole model
    multi = getattr(run, "is_multi_output", False)
    if multi and not spec.is_multi_output:
        raise ValueError("This is a multi-output run: turn on Several outputs with the same output columns first "
                         "(or open the run's project or experiment).")
    X_train, y_train = prepared.X_train, (prepared.Y_train if multi else prepared.y_train)
    if "X_train" in run:
        saved = np.asarray(run["X_train"], dtype=float)
        if saved.shape != X_train.shape or not np.allclose(saved, X_train, rtol=1e-6, atol=1e-9):
            raise ValueError("This run was made with other data or preprocessing than the Builder has now. Open "
                             "the run's project or experiment first, then predict.")
        X_train = saved
        if "y_train" in run:
            y_train = np.asarray(run["y_train"], dtype=float)
    model = (adapter.build_multitask_model(spec, design, X_train, y_train) if multi
             else adapter.build_model(spec, design, X_train, y_train))
    state = {k: torch.as_tensor(np.asarray(v)) for k, v in run.state_dict().items()}
    if not state:
        raise ValueError("This run file has no trained parameters (state_dict).")
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if "constraint" not in k]
    if bad:
        raise ValueError("The Builder's model does not match the run (missing: " + ", ".join(bad[:4]) + "). Open "
                         "the run's project or experiment first.")
    return model


def predict_file(new: pd.DataFrame, run, spec, design, prepared) -> Prediction:
    from . import adapter

    X, kept, dropped = encode(new, spec, design, prepared)
    model = rebuild(run, spec, design, prepared)
    if getattr(getattr(run, "_parent", run), "is_multi_output", False):
        return _predict_multi(model, X, kept, dropped, spec, prepared)
    mean_s, std_s = adapter.predict(model, X)
    inv = prepared.scaler.inverse_y
    mean = inv(mean_s)
    lo, hi = inv(mean_s - 1.96 * std_s), inv(mean_s + 1.96 * std_s)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    out = kept[spec.continuous + spec.categorical + spec.sources].copy()
    out["y_pred_mean"] = mean
    out["y_pred_std"] = (hi - lo) / (2 * 1.96)  # exact for linear output transforms
    out["y_pred_lower95"], out["y_pred_upper95"] = lo, hi
    scores: dict = {}
    if spec.output in kept.columns:
        y = pd.to_numeric(kept[spec.output], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(y)
        if ok.sum() >= 2:
            out[spec.output] = y
            err = mean[ok] - y[ok]
            sd = float(np.std(y[ok]))
            scores = {"rmse": float(np.sqrt(np.mean(err ** 2))),
                      "rrmse": float(np.sqrt(np.mean(err ** 2)) / sd) if sd > 0 else None,
                      "coverage95": float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))), "n": int(ok.sum())}
    return Prediction(out.reset_index(drop=True), dropped, scores)


def _predict_multi(model, X, kept, dropped, spec, prepared) -> Prediction:
    """Every output of a multi-output model: <name>_pred_mean / _std / _lower95 / _upper95 columns, and the scores
    of each output the file also has (keyed "<score>[<name>]"; the plain keys are the outputs' means)."""
    import torch

    from . import adapter
    from .preprocess import inverse_output

    model.eval()
    with torch.no_grad():
        post = model.likelihood(model(torch.as_tensor(X, dtype=adapter.DTYPE)))
        mean_s = post.mean.cpu().numpy().reshape(len(X), -1)
        std_s = post.variance.clamp_min(0).sqrt().cpu().numpy().reshape(len(X), -1)
    out = kept[spec.continuous].copy()
    scores: dict = {}
    for j, name in enumerate(spec.outputs):
        mean = inverse_output(prepared, j, mean_s[:, j])
        lo, hi = inverse_output(prepared, j, mean_s[:, j] - 1.96 * std_s[:, j]), \
            inverse_output(prepared, j, mean_s[:, j] + 1.96 * std_s[:, j])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        out[f"{name}_pred_mean"], out[f"{name}_pred_std"] = mean, (hi - lo) / (2 * 1.96)
        out[f"{name}_pred_lower95"], out[f"{name}_pred_upper95"] = lo, hi
        if name in kept.columns:
            y = pd.to_numeric(kept[name], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(y)
            if ok.sum() >= 2:
                out[name] = y
                err, sd = mean[ok] - y[ok], float(np.std(y[ok]))
                scores[f"rmse[{name}]"] = float(np.sqrt(np.mean(err ** 2)))
                scores[f"rrmse[{name}]"] = float(np.sqrt(np.mean(err ** 2)) / sd) if sd > 0 else None
                scores[f"coverage95[{name}]"] = float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])))
                scores["n"] = int(ok.sum())
    for key in ("rmse", "rrmse", "coverage95"):
        vals = [v for k, v in scores.items() if k.startswith(key + "[") and v is not None]
        if vals:
            scores[key] = float(np.mean(vals))
    return Prediction(out.reset_index(drop=True), dropped, scores)
