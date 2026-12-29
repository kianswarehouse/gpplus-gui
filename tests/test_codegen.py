import json
import subprocess
import sys

import pytest

from gpplus_gui.codegen import generate_notebook, generate_script


@pytest.mark.parametrize("variant", ["mixed", "continuous_adam_log"])
def test_generated_script_runs(mixed_spec, tmp_path, variant):
    if variant != "mixed":
        mixed_spec.set_role("mat", "ignore")
        mixed_spec.set_role("src", "ignore")
        mixed_spec.train.optimizer = "adam"
        mixed_spec.train.num_epochs = 50
        mixed_spec.preprocess.y_scaling = "log"
        mixed_spec.preprocess.overrides["a"] = {"kind": "beta", "params": {"a": 0.5, "b": 2.0}}
        mixed_spec.preprocess.overrides["b"] = {"kind": "yeo_johnson", "params": {"lam": 0.3}}
        mixed_spec.kernel.kind = "power_exponential"
    script = tmp_path / "model.py"
    text = generate_script(mixed_spec)
    compile(text, "model.py", "exec")
    script.write_text(text, encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test RRMSE" in out.stdout
    warm, timed = out.stdout.find("Warm-up took"), out.stdout.find("Training took")
    assert 0 <= warm < timed  # the untimed warm-up fit runs before the timed one


def test_script_without_warmup(mixed_spec):
    mixed_spec.train.warmup = False
    text = generate_script(mixed_spec)
    compile(text, "model.py", "exec")
    assert "warm_up" not in text and "WARMUP" not in text


def test_script_matches_gui_preprocessing(mixed_df, mixed_spec, tmp_path):
    """The script's split and scaling must equal preprocess.prepare()."""
    import numpy as np

    from gpplus_gui.data import build_design
    from gpplus_gui.preprocess import prepare

    mixed_spec.preprocess.overrides["b"] = {"kind": "log", "params": {"shift": 2.0}}
    text = generate_script(mixed_spec)
    probe = text.split("    # 6. Build the GP")[0].rsplit("    # ----", 1)[0]
    probe += "    np.save('xtr.npy', X_train.numpy()); np.save('ytr.npy', y_train_scaled.numpy())\n\nmain()\n"
    (tmp_path / "probe.py").write_text(probe, encoding="utf-8")
    subprocess.run([sys.executable, "probe.py"], cwd=tmp_path, check=True, capture_output=True)
    p = prepare(build_design(mixed_df, mixed_spec), mixed_spec.preprocess, mixed_spec.continuous, mixed_spec.output)
    assert np.allclose(np.load(tmp_path / "xtr.npy"), p.X_train)
    assert np.allclose(np.load(tmp_path / "ytr.npy"), p.y_train)


def test_notebook_is_valid(mixed_spec):
    nb = json.loads(generate_notebook(mixed_spec))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 6
    compile("".join("".join(c["source"]) + "\n" for c in nb["cells"]), "nb", "exec")


def test_app_imports():
    import gpplus_gui.app  # noqa: F401


@pytest.mark.parametrize("level,expect", [("silent", False), ("debug", True)])
def test_verbosity_reaches_script(mixed_spec, tmp_path, level, expect):
    """GPPLUS_VERBOSITY (the console's Verbose menu) controls GPplus's own messages in the script."""
    import os

    mixed_spec.train.num_inits = 2
    (tmp_path / "model.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    env = dict(os.environ, GPPLUS_VERBOSITY=level)
    out = subprocess.run([sys.executable, "model.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                         env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    if not expect:
        assert "- WARNING:" not in out.stdout and "gpplus WARNING" not in out.stdout
    else:
        assert "DEBUG" in out.stdout or "INFO" in out.stdout
