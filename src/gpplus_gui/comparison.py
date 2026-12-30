"""The guided comparison study: one base GP setup, varied along a few axes, plus baseline models.

``grid`` takes the Builder's kernel / hyperparameter / trainer setup and the values to try for each axis
(kernels, restarts, optimizers, losses) and returns one :class:`gpplus_gui.study.StudyModel` per combination,
named after what differs from the base ("matern 2.5 · 64 restarts"). ``baselines`` adds the chosen comparison
models (TabPFN, scikit-learn GP, random forest, mean). The Studies page then runs every model on every dataset
with the same splits and scores.

Already-trained models are compared without refitting in the table designer (Experiments > Compare in a table):
a study refits every model on its own splits, so a model trained on other rows would not be scored fairly.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, replace

from .study import StudyModel

KERNEL_CHOICES = {  # label -> KernelSpec changes
    "RBF": {"kind": "gaussian"},
    "Matern 1/2": {"kind": "matern", "nu": 0.5},
    "Matern 3/2": {"kind": "matern", "nu": 1.5},
    "Matern 5/2": {"kind": "matern", "nu": 2.5},
    "Rational quadratic": {"kind": "rational_quadratic"},
    "Power exponential": {"kind": "power_exponential"},
    "Additive RBF": {"kind": "additive_gaussian"},
}
OPTIMIZER_CHOICES = {"L-BFGS": "lbfgs", "Adam": "adam"}
LOSS_CHOICES = {"MLE": "mle", "MAP": "map", "LOO-CV": "loo"}


def grid(kernel, hyper, train, kernels: list[str] = (), restarts: list[int] = (), optimizers: list[str] = (),
         losses: list[str] = (), prefix: str = "") -> list[StudyModel]:
    """Every combination of the chosen values (an empty axis keeps the base value)."""
    k_axis = [(lab, KERNEL_CHOICES[lab]) for lab in kernels if lab in KERNEL_CHOICES] or [(None, {})]
    r_axis = [int(r) for r in restarts if int(r) > 0] or [None]
    o_axis = [(lab, OPTIMIZER_CHOICES[lab]) for lab in optimizers if lab in OPTIMIZER_CHOICES] or [(None, None)]
    l_axis = [(lab, LOSS_CHOICES[lab]) for lab in losses if lab in LOSS_CHOICES] or [(None, None)]
    out = []
    for (klab, kch), r, (olab, opt), (llab, loss) in itertools.product(k_axis, r_axis, o_axis, l_axis):
        k = replace(kernel, custom=False, **kch) if kch else kernel
        t = train
        if r is not None:
            t = replace(t, num_inits=r)
        if opt is not None:
            t = replace(t, optimizer=opt)
        if loss is not None:
            t = replace(t, objective=loss)
        parts = [p for p in (klab, f"{r} restarts" if r is not None and len(r_axis) > 1 else None,
                             olab if len(o_axis) > 1 else None, llab if len(l_axis) > 1 else None) if p]
        name = prefix + (" · ".join(parts) if parts else "base")
        out.append(StudyModel(name=name, kind="gpplus",
                              spec={"kernel": asdict(k), "hyper": asdict(hyper), "train": asdict(t)}))
    return out


def baselines(keys: list[str]) -> list[StudyModel]:
    from .external_models import EXTERNAL_MODELS

    return [StudyModel(name=k, kind="external", model=k) for k in keys if k in EXTERNAL_MODELS]


def problem_grid(folder, problems: list[str], sizes: list[int], noises: list[float], seeds: int = 1,
                 n_test: int = 500, dims: int = 4) -> list:
    """Generated test problems as study datasets: one GUI project per problem x training size x noise x seed.

    Each project holds its data file (train rows + a fixed test set, labelled in a split column), so every
    model in the study is scored on the same test rows. This is a benchmark that needs no outside repository.
    """
    from pathlib import Path

    from . import synthetic
    from .state import AppState
    from .study import StudyDataset, _safe

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for prob in problems:
        if prob not in synthetic.PROBLEMS:
            continue
        for n in sizes:
            for noise in noises:
                for seed in range(int(seeds)):
                    g = synthetic.GenSpec(problem=prob, dims=dims, n_train=int(n), n_test=int(n_test),
                                          train_noise=float(noise), seed=42 + seed)
                    path = folder / f"{g.file_stem()}.csv"
                    synthetic.generate(g).to_csv(path, index=False)
                    s = AppState(project_dir=folder)
                    s.load_file(str(path))
                    s.spec.data.generator = g.to_dict()
                    name = f"{prob} n{n}" + (f" noise{noise:g}" if noise else "") + (f" s{seed + 1}" if seeds > 1 else "")
                    s.spec.name = _safe(name)
                    proj = s.spec.save(folder / f"{_safe(name)}.gpplus.json")
                    out.append(StudyDataset(name=name, project=str(proj)))
    return out
