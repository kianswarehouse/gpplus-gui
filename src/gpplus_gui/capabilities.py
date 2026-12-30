"""What the installed GP+ can do, found by looking at it (imports and signatures), not by version numbers.

GP+ ``main`` (up to 2026-12) has the Gaussian and power exponential kernels with log10 hyperparameters. The
``kian/kernel-update`` branch adds more kernels (periodic, cosine, Matern, linear, ...), log10 or linear storage
per hyperparameter, the backend option and JSON model files. The GUI uses these checks to disable what the
installed GP+ lacks, with :data:`NEWER_GP` as the reason, instead of failing when a model is built.
"""

from __future__ import annotations

import inspect
from functools import lru_cache

from . import kernel_expr as E

# Kernel Flows (the kflow losses and the rho metric/curve) are experimental: shown on the dev branch only.
# main sets this to False; the code stays, so run files with rho curves still open (the curves are not shown).
KERNEL_FLOWS = False

NEWER_GP = "Needs a newer GP+ (kian/kernel-update or later)"
NEWER_TRAINER = "Needs a newer GP+ (kian/trainer-update or later)"
NEEDS_NEWER_GP = "needs a newer GP+ (kian/kernel-update or later)"  # the same, inside a sentence


@lru_cache(maxsize=1)
def _kernels():
    try:
        import gpplus.kernels

        return gpplus.kernels
    except Exception:  # noqa: BLE001  (GP+ missing or broken: nothing is available)
        return None


def kernel_available(kind: str) -> bool:
    """Whether the installed GP+ has the kernel class behind GUI kernel ``kind``."""
    mod = _kernels()
    meta = E.LEAF_KINDS.get(kind)
    return bool(mod is not None and meta and hasattr(mod, meta["cls"]))


@lru_cache(maxsize=1)
def spaces_available() -> bool:
    """Whether GP+ kernels take ``space="linear"`` (older GP+ accepts the argument but ignores it)."""
    mod = _kernels()
    base = getattr(mod, "UnconstrainedKernel", None) if mod is not None else None
    if base is None:
        return False
    try:
        return "space" in inspect.signature(base.__init__).parameters
    except (TypeError, ValueError):
        return False


def leaves(spec) -> list[dict]:
    """The kernel leaves of a model spec (composer tokens, or the single kernel kind)."""
    k = spec.kernel
    toks = k.tokens() if hasattr(k, "tokens") else []
    out = [t for t in toks if t.get("t") == "k"]
    return out or [{"kind": k.kind, "space": getattr(k, "space", "log10")}]


def problems(spec) -> list[str]:
    """Why the installed GP+ cannot build ``spec`` (empty when it can)."""
    out = []
    for kind in dict.fromkeys(t["kind"] for t in leaves(spec)):
        if not kernel_available(kind):
            out.append(f"{E.LEAF_KINDS.get(kind, {}).get('label', kind)} kernel: {NEWER_GP}.")
    if not spaces_available() and any(t.get("space", "log10") == "linear" for t in leaves(spec)):
        out.append(f"Hyperparameters stored as linear values: {NEWER_GP}.")
    tr = getattr(spec, "train", None)
    if tr is not None and getattr(tr, "starts", "default") == "narrow_wide" and not has("narrow_wide"):
        out.append(f"Narrow / wide starts: {NEWER_TRAINER}.")
    if tr is not None and getattr(tr, "average_restarts", False) and not has("ensemble"):
        out.append(f"Restart averaging: {NEWER_TRAINER}.")
    return out


@lru_cache(maxsize=1)
def _training():
    try:
        import gpplus.training

        return gpplus.training
    except Exception:  # noqa: BLE001
        return None


def has(feature: str) -> bool:
    """Other optional GP+ features: ``backend``, ``model_saving``, ``ensemble``, ``narrow_wide``."""
    tr = _training()
    if feature == "backend":
        try:
            return tr is not None and "backend" in inspect.signature(tr.GPTrainer.__init__).parameters
        except (TypeError, ValueError, AttributeError):
            return False
    if feature == "model_saving":
        try:
            import gpplus

            return hasattr(gpplus, "save_model")
        except Exception:  # noqa: BLE001
            return False
    if feature == "ensemble":
        return tr is not None and hasattr(tr, "GPEnsemble") and hasattr(tr, "fit_gp_ensemble")
    if feature == "narrow_wide":
        return tr is not None and hasattr(tr, "NarrowWideParameterInitializer")
    raise KeyError(feature)


FEATURES = {"backend": "Parallel backend option", "model_saving": "JSON model files (gpplus.save_model)",
            "ensemble": "Restart averaging (GPEnsemble)", "narrow_wide": "Narrow / wide starts"}


# How to get the newer GP+ (one place: change it once the GP+ pull requests are merged into main).
UPGRADE_HELP = ("Install GP+ from the kian/trainer-update branch (it includes kian/kernel-update):\n"
                "pip install git+https://github.com/Bostanabad-Research-Group/GP-Plus@kian/trainer-update\n"
                "or, in a clone: git checkout kian/trainer-update && pip install -e .  Then restart the GUI.")


def missing() -> list[str]:
    """What the installed GP+ lacks, in words (empty when it has everything the GUI can use)."""
    out = [f"{E.LEAF_KINDS[k]['label']} kernel" for k in E.LEAF_KINDS if not kernel_available(k)]
    if not spaces_available():
        out.append("Hyperparameters stored as linear values")
    out += [FEATURES[k] for k in ("narrow_wide", "ensemble") if not has(k)]
    return out


def summary() -> dict:
    """Short description for the About / Help panel."""
    return {"kernels": [k for k in E.LEAF_KINDS if kernel_available(k)],
            "missing_kernels": [k for k in E.LEAF_KINDS if not kernel_available(k)],
            "linear_space": spaces_available(),
            "features": {k: has(k) for k in FEATURES}}
