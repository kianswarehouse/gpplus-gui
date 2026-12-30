"""The model spec: one plain description of every choice made in the builder.

Every screen of the builder reads and edits a ``ModelSpec``. The code exporter turns
it into a GPplus script, and the trainer (later) builds the same model from it, so
what you export always matches what the GUI shows.

The spec holds no data and no torch objects, only names and settings, so it can be
saved as JSON (a ``.gpplus.json`` project file) and reopened later.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional

SPEC_VERSION = 1

Role = Literal["continuous", "categorical", "source", "output", "split", "ignore"]
ROLES: tuple[str, ...] = ("continuous", "categorical", "source", "output", "split", "ignore")
ROLE_LABELS = {
    "continuous": "Input (continuous)",
    "categorical": "Input (categorical)",
    "source": "Fidelity / source",
    "output": "Output (y)",
    "split": "Train/test label",
    "ignore": "Not used",
}

from .capabilities import KERNEL_FLOWS as _KF
from .transforms import TRANSFORMS

X_SCALINGS = {k: v["label"] for k, v in TRANSFORMS.items()}
Y_SCALINGS = {k: v["label"] for k, v in TRANSFORMS.items() if v["output"]}
_OLD_NAMES = {"log_standardize": "log"}
KERNELS = {
    "gaussian": "Gaussian (RBF)",
    "power_exponential": "Power exponential",
    "periodic": "Periodic",
    "cosine": "Cosine",
    "matern": "Matern",
    "additive_gaussian": "Additive Gaussian (one RBF per input, averaged)",
    "rational_quadratic": "Rational quadratic",
    "linear": "Linear",
    "polynomial": "Polynomial",
    "constant": "Constant",
}
MEANS = {"constant": "Constant", "zero": "Zero"}
LIKELIHOODS = {"log_gaussian": "Gaussian noise (log10 parameterized)", "gaussian": "Gaussian noise (GPyTorch default)"}
OPTIMIZERS = {"lbfgs": "L-BFGS (scipy)", "adam": "Adam"}
# The training objective (Trainer setup > Loss). The trainer minimizes minus it, divided by the number of
# training points, the way gpytorch's marginal log likelihoods do.
OBJECTIVES = {
    "mle": "MLE: maximum marginal likelihood",
    "map": "MAP: marginal likelihood + log priors",
    "loo": "LOO-CV (log pseudo-likelihood)",
    "kflow": "Kernel flow (ρ) *",  # * experimental (kflow.EXPERIMENTAL_NOTE)
    "kflow_mle": "Kernel flow + MLE (MLE + λ·ρ) *",
}
if not _KF:  # Kernel Flows hidden in this build (capabilities.KERNEL_FLOWS)
    OBJECTIVES = {k: v for k, v in OBJECTIVES.items() if not k.startswith("kflow")}
OBJECTIVE_SHORT = {"mle": "MLE", "map": "MAP", "loo": "LOO-CV", "kflow": "KF ρ*", "kflow_mle": "MLE+λρ*"}
DEVICES = {"cpu": "CPU", "cuda": "GPU (CUDA)"}
DTYPES = {"float64": "float64 (double)", "float32": "float32 (single)"}
BACKENDS = {"loky": "loky (separate worker processes)", "threading": "threading (threads in one process)"}


def auto_workers(num_inits: int, cores: Optional[int] = None) -> int:
    """Parallel restarts by default: min(16, restarts, CPU cores - 2), at least 1."""
    import os

    cores = cores if cores is not None else (os.cpu_count() or 1)
    return max(1, min(16, int(num_inits), cores - 2))


def workers_formula(num_inits: int, cores: Optional[int] = None) -> str:
    """'min(16, 8 restarts, 16 - 2 cores) = 8'."""
    import os

    cores = cores if cores is not None else (os.cpu_count() or 1)
    return f"min(16, {int(num_inits)} restarts, {cores} - 2 cores) = {auto_workers(num_inits, cores)}"


def default_workers() -> int:
    """Parallel restarts by default: min(16, CPU cores - 2), at least 1."""
    import os

    return max(1, min(16, (os.cpu_count() or 1) - 2))


@dataclass
class DataSpec:
    """Where the data comes from."""

    path: Optional[str] = None  # CSV, Excel, .npy or .npz file; None when arrays came from Python
    sheet: Optional[str] = None  # Excel sheet name
    header_row: int = 0  # CSV/Excel row holding the column names
    generator: Optional[dict] = None  # settings of synthetic.GenSpec when the data was generated
    folds: Optional[dict] = None  # settings of folds.FoldSpec: a test set + training folds added to the table


@dataclass
class VariableSpec:
    name: str
    role: Role = "continuous"


@dataclass
class PreprocessSpec:
    x_scaling: str = "minmax"  # default transform for every continuous input
    y_scaling: str = "standardize"  # default transform for the output
    overrides: dict = field(default_factory=dict)  # variable -> {"kind": ..., "params": {...}}
    test_fraction: float = 0.2
    shuffle: bool = True
    seed: int = 42
    n_folds: int = 0  # training folds found in the data's train/test label column (0 = none)
    train_fold: int = 1  # the fold the GUI previews and trains on
    run_all_folds: bool = True  # the script trains one model per fold

    def __post_init__(self):
        self.x_scaling = _OLD_NAMES.get(self.x_scaling, self.x_scaling)
        self.y_scaling = _OLD_NAMES.get(self.y_scaling, self.y_scaling)

    def transform_for(self, name: str, is_output: bool = False) -> tuple[str, dict]:
        """The transform used for one variable: its override, else the side's default."""
        if name in self.overrides:
            o = self.overrides[name]
            return o["kind"], dict(o.get("params", {}))
        kind = self.y_scaling if is_output else self.x_scaling
        params = {k: v[0] for k, v in TRANSFORMS[kind]["params"].items()}
        return kind, params


@dataclass
class KernelSpec:
    kind: str = "gaussian"  # kernel used on the continuous inputs
    ard: bool = True  # one lengthscale per input
    power: float = 1.5  # only for the power exponential kernel, between 1 and 2
    nu: float = 2.5  # only for the Matern kernel: 0.5, 1.5 or 2.5
    degree: int = 2  # only for the polynomial kernel
    space: str = "log10"  # how GP+ stores the kernel's hyperparameters: "log10" (GP+) or "linear" (GPyTorch style)
    output_scale: bool = True  # wrap the kernel in LogScaleKernel
    z_dim: int = 2  # latent size for categorical / source encoders (MVMF)
    mean: str = "constant"
    likelihood: str = "log_gaussian"
    custom: bool = False  # use the kernel composer's expression instead of ``kind``
    # Several outputs (multi-output / multitask GP, GP+'s MTGPR): K = B ⊗ Kx, with B = W Wᵀ + diag(v) between the
    # outputs; ``task_rank`` is the number of columns of W (1: outputs share one latent function, higher: freer).
    multitask: bool = False
    task_rank: int = 1
    expr: list = field(default_factory=list)  # composer tokens, see kernel_expr.py

    def tokens(self) -> list[dict]:
        """The kernel on the continuous inputs as an expression (one token when not composed)."""
        from .kernel_expr import clean, simple_tokens

        return clean(self.expr) if self.custom else simple_tokens(self.kind, self.ard, self.power, self.output_scale,
                                                                       self.nu, self.space, self.degree)


@dataclass
class TrainSpec:
    """Trainer setup. Defaults match GP+ (GPTrainer, LBFGSScipy, torch.optim.Adam) except where noted."""

    optimizer: str = "lbfgs"
    num_inits: int = 16
    num_epochs: int = 1000  # Adam only
    learning_rate: float = 0.01  # Adam only (torch's own default is 0.001)
    seed: int = 42
    device: str = "cpu"  # "cpu" or "cuda" (GP+ falls back to the CPU when no GPU is found)
    dtype: str = "float64"  # tensor type of the data and the model: "float64" or "float32"
    parallel: bool = True  # restarts side by side; off: one after another in the main process
    n_workers: int = 0  # parallel restarts at once; 0 = auto: min(16, restarts, CPU cores - 2) (see workers())
    backend: str = "loky"  # joblib backend: "loky" (worker processes) or "threading" (threads)
    cholesky_jitter: float = 1e-6  # added to the kernel diagonal during training
    # L-BFGS (gpplus.training.optimizers.LBFGSScipy): one call of scipy's L-BFGS-B per restart
    lbfgs_max_iter: int = 2000
    lbfgs_max_eval: int = 5000
    lbfgs_tolerance_grad: float = 1e-5  # stop when the largest gradient entry is below this
    lbfgs_tolerance_change: float = 1e-9  # stop when the relative loss change is below this
    lbfgs_history_size: int = 10
    # Adam (torch.optim.Adam) and GP+'s early-stop conditions, checked once per epoch
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_weight_decay: float = 0.0
    adam_amsgrad: bool = False
    patience: int = 20  # stop after this many epochs without a new best loss (0 = never)
    min_loss_change: float = 1e-7  # stop when |loss change| between epochs is below this (0 = never)
    min_epochs: int = 0  # the stop conditions are ignored before this epoch
    record: bool = True  # save a .gprun file with the training history (needs gpplus_gui where the script runs)
    record_every: int = 1  # keep every n-th optimizer iteration (full recording; light keeps at least every 5th)
    # How much of the training is recorded: "full" (every kept iteration + test scores along every restart),
    # "light" (every 5th iteration, no test curves: logging costs a fraction of full) or "off" (no .gprun).
    # ``record`` follows it (record = recording != "off"); old projects without it load as full / off.
    recording: str = "light"
    deployment_mode: bool = False  # only the selected restart ever sees the test data
    warmup: bool = True  # a tiny untimed fit first, so "Training took" leaves out one-time startup costs
    def workers(self) -> int:
        """The restarts that run at once: 1 when not parallel, the auto rule when n_workers is 0."""
        if not self.parallel:
            return 1
        return int(self.n_workers) if int(self.n_workers) > 0 else auto_workers(self.num_inits)

    objective: str = "mle"  # OBJECTIVES: "mle" (GP+'s default, priors left out), "map" (priors in), "loo", "kflow(_mle)"
    # Kernel flow (gpplus_gui.kflow): the live / saved rho metric and the "kflow" objectives share these subsets
    kflow_metric: bool = _KF  # trace rho along each restart (training data only; shown in the deployment view too)
    kflow_k: int = 5  # fixed random subsets rho is averaged over (drawn once per run from kflow_seed)
    kflow_fraction: float = 0.5  # share of the training points in each subset
    kflow_seed: int = 0
    kflow_lambda: float = 1.0  # weight of rho in "Kernel flow + MLE"
    # Newer GP+ (kian/trainer-update or later): where the restarts start, and averaging them for the prediction
    starts: str = "default"  # "default": GP+'s starts (Sobol over the init distributions); "narrow_wide"
    average_restarts: bool = False  # predict with GPEnsemble: the restarts weighted by exp(power * log posterior gap)
    average_power: float = 0.2  # 1 = plain evidence weights; smaller = flatter
    average_cutoff: float = 12.0  # only fits within this many log units of the best


@dataclass
class HyperSpec:
    """Initializations, priors and constraints of the hyperparameters, by kind (see hyper.py).

    Empty means GP+'s DefaultParameterInitializer, no priors and GP+'s own constraints. Only the
    kinds that differ from GP+'s defaults are kept, so the exported script stays short (and
    project files saved before constraints existed load with the defaults).
    """

    init: dict = field(default_factory=dict)  # kind -> {"method": ..., parameters}, e.g. raw_noise
    priors: dict = field(default_factory=dict)  # kind -> {"kind": "normal", "loc": .., "scale": ..}
    constraints: dict = field(default_factory=dict)  # kind -> {"type": "interval", "lower", "upper", "margin"}


@dataclass
class ModelSpec:
    name: str = "my_gp"
    data: DataSpec = field(default_factory=DataSpec)
    variables: list[VariableSpec] = field(default_factory=list)
    preprocess: PreprocessSpec = field(default_factory=PreprocessSpec)
    kernel: KernelSpec = field(default_factory=KernelSpec)
    train: TrainSpec = field(default_factory=TrainSpec)
    hyper: HyperSpec = field(default_factory=HyperSpec)
    version: int = SPEC_VERSION

    # ---- convenience views -------------------------------------------------
    def names_with_role(self, role: str) -> list[str]:
        return [v.name for v in self.variables if v.role == role]

    @property
    def continuous(self) -> list[str]:
        return self.names_with_role("continuous")

    @property
    def categorical(self) -> list[str]:
        return self.names_with_role("categorical")

    @property
    def sources(self) -> list[str]:
        return self.names_with_role("source")

    @property
    def output(self) -> Optional[str]:
        outs = self.names_with_role("output")
        return outs[0] if outs else None

    @property
    def outputs(self) -> list[str]:
        """Every output column (several only for a multi-output model; else at most one)."""
        outs = self.names_with_role("output")
        return outs if self.kernel.multitask else outs[:1]

    @property
    def is_multi_output(self) -> bool:
        return self.kernel.multitask and len(self.names_with_role("output")) > 1

    @property
    def split_column(self) -> Optional[str]:
        """A column whose values say which rows are test rows ("test") instead of a random split."""
        cols = self.names_with_role("split")
        return cols[0] if cols else None

    @property
    def uses_priors(self) -> bool:
        """Whether the training loss includes hyperparameter priors: every objective but MLE (MAP, LOO-CV and
        the kernel flow losses add their log density)."""
        return self.train.objective != "mle"

    @property
    def active_priors(self) -> dict:
        """The priors that enter the loss: none under MLE (they are kept, just left out), all otherwise."""
        return self.hyper.priors if self.uses_priors else {}

    @property
    def uses_mvmf(self) -> bool:
        """MVMF is needed as soon as any categorical or source variable is used."""
        return bool(self.categorical or self.sources)

    def role_of(self, name: str) -> Optional[str]:
        for v in self.variables:
            if v.name == name:
                return v.role
        return None

    def set_role(self, name: str, role: str) -> None:
        if role not in ROLES:
            raise ValueError(f"Unknown role {role!r}")
        if role == "split" or (role == "output" and not self.kernel.multitask):  # one of each: the old one goes unused
            for v in self.variables:
                if v.role == role and v.name != name:
                    v.role = "ignore"
        for v in self.variables:
            if v.name == name:
                v.role = role
                return
        raise KeyError(name)

    def problems(self, preview: bool = False) -> list[str]:
        """Plain-language reasons the spec cannot be built yet (empty list = ready).

        ``preview=True`` lets through a kernel that uses - or /: the Covariance tab can still show it.
        """
        out = []
        if not self.variables:
            out.append("Load a dataset first.")
            return out
        if self.output is None:
            out.append("Pick one column as the output (y).")
        if not (self.continuous or self.categorical or self.sources):
            out.append("Pick at least one input variable.")
        if self.kernel.multitask:
            if len(self.names_with_role("output")) < 2:
                out.append("Multi-output needs at least two output columns (set their role to Output).")
            if self.categorical or self.sources:
                out.append("Multi-output models take continuous inputs only for now (set categorical / source "
                           "columns to Not used).")
            unsupported = [what for what, used in (
                ("a mean other than constant", self.kernel.mean != "constant"),
                ("starting values (Hyperparameters > Starting values)", bool(self.hyper.init)),
                ("constraints", bool(self.hyper.constraints)),
                ("priors / MAP", bool(self.active_priors) or self.train.objective != "mle"),
                ("several training folds", bool(self.data.folds) or (self.preprocess.n_folds > 1 and self.preprocess.run_all_folds))) if used]
            if unsupported:
                out.append("The multi-output model does not use these settings yet: " + ", ".join(unsupported)
                           + ". Reset them, or turn off Several outputs.")
            if not 1 <= int(self.kernel.task_rank) <= max(1, len(self.names_with_role("output"))):
                out.append("The output correlation rank must be between 1 and the number of outputs.")
        if self.sources and len(self.sources) > 1:
            out.append("Use at most one fidelity / source column.")
        for name, o in self.preprocess.overrides.items():
            if name == self.output and not TRANSFORMS[o["kind"]]["output"]:
                out.append(f"{TRANSFORMS[o['kind']]['label']} cannot be used on the output.")
        if self.split_column is None and not 0.0 <= self.preprocess.test_fraction < 0.9:
            out.append("Test fraction must be between 0 and 0.9.")
        if self.kernel.custom and self.continuous:
            from .kernel_expr import problems as expr_problems

            for p in expr_problems(self.kernel.tokens(), self.continuous):
                if preview and "cannot train" in p:
                    continue
                out.append(p)
        elif self.kernel.kind == "power_exponential" and not 1.0 <= self.kernel.power <= 2.0:
            out.append("Power must be between 1 and 2.")
        if not _KF and self.train.objective.startswith("kflow"):
            out.append("Kernel flow losses are experimental and only in the development build (dev branch).")
        from .capabilities import problems as gpplus_problems  # features the installed GP+ lacks
        from .hyper import problems as hyper_problems

        out += gpplus_problems(self)
        out += hyper_problems(self.hyper, self.kernel.likelihood)
        t = self.train
        if t.optimizer == "lbfgs" and not (t.lbfgs_max_iter >= 1 and t.lbfgs_max_eval >= 1 and t.lbfgs_history_size >= 1):
            out.append("L-BFGS needs at least 1 iteration, 1 evaluation and a history of 1.")
        if t.optimizer == "adam" and not (t.num_epochs >= 1 and t.learning_rate > 0):
            out.append("Adam needs at least 1 epoch and a learning rate above 0.")
        if t.optimizer == "adam" and not (0 <= t.adam_beta1 < 1 and 0 <= t.adam_beta2 < 1):
            out.append("Adam's betas must be in [0, 1).")
        return out

    # ---- JSON ----------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSpec":
        d = dict(d)
        version = d.pop("version", SPEC_VERSION)
        if version > SPEC_VERSION:
            raise ValueError(f"Project file is version {version}; this GUI reads up to {SPEC_VERSION}.")
        train = dict(d.get("train", {}))
        if train.get("n_workers") == default_workers():  # saved with the old default, min(16, cores - 2): now auto
            train["n_workers"] = 0
        if "recording" not in train:  # saved before the Recording choice: keep what it did then
            train["recording"] = "full" if train.get("record", True) else "off"
        train["record"] = train.get("recording") != "off"
        if "objective" not in train and (d.get("hyper") or {}).get("priors"):
            train["objective"] = "map"  # saved before the Loss step: its priors were always in the loss
        d["train"] = train
        return cls(
            name=d.get("name", "my_gp"),
            data=DataSpec(**d.get("data", {})),
            variables=[VariableSpec(**v) for v in d.get("variables", [])],
            preprocess=PreprocessSpec(**d.get("preprocess", {})),
            kernel=KernelSpec(**d.get("kernel", {})),
            train=TrainSpec(**d.get("train", {})),
            hyper=HyperSpec(**d.get("hyper", {})),
            version=SPEC_VERSION,
        )

    @classmethod
    def from_json(cls, text: str) -> "ModelSpec":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ModelSpec":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
