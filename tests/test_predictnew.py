import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gpplus_gui.codegen import generate_script
from gpplus_gui.predictnew import predict_file
from gpplus_gui.runfile import load_run
from gpplus_gui.state import AppState


def test_predictions_match_the_trained_model(mixed_spec, mixed_df, tmp_path):
    mixed_spec.train.num_inits = 2
    (tmp_path / "m.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    out = subprocess.run([sys.executable, "m.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    run = load_run(tmp_path / f"{mixed_spec.name}.gprun")
    s = AppState(project_dir=tmp_path)
    s.df, s.spec = mixed_df, mixed_spec
    design, prep = s.design(), s.prepared()
    rows = mixed_df.dropna().iloc[np.asarray(run["test_idx"])]
    pred = predict_file(rows, run, mixed_spec, design, prep)
    assert np.allclose(pred.table["y_pred_mean"], run.prediction("test_mean_original"), rtol=1e-4, atol=1e-6)
    assert (pred.table["y_pred_lower95"] <= pred.table["y_pred_mean"]).all()
    assert pred.scores and pred.scores["n"] == len(rows)
    # checks with clear messages
    with pytest.raises(ValueError, match="missing input column"):
        predict_file(rows.drop(columns=[mixed_spec.continuous[0]]), run, mixed_spec, design, prep)
    if mixed_spec.categorical or mixed_spec.sources:
        c = (mixed_spec.categorical + mixed_spec.sources)[0]
        bad = rows.copy()
        bad[c] = "never_seen"
        with pytest.raises(ValueError, match="never saw"):
            predict_file(bad, run, mixed_spec, design, prep)
    # without the output column: predictions only
    pred2 = predict_file(rows.drop(columns=[mixed_spec.output]), run, mixed_spec, design, prep)
    assert not pred2.scores and len(pred2.table) == len(rows)
