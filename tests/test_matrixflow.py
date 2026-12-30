import numpy as np

from gpplus_gui import matrixflow as MF


def _rbf(A, B, ls=0.5, s2=2.0):
    d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return s2 * np.exp(-0.5 * d / ls ** 2)


def test_prediction_matches_the_gp_formulas():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (30, 3))
    y = np.sin(X).sum(1)
    xs = rng.uniform(-1, 1, 3)
    noise, c = 1e-2, float(y.mean())
    svg, y_hat, var = MF.predict_svg(X, y, xs, _rbf, noise, c)
    Kn = _rbf(X, X) + noise * np.eye(30)
    ks = _rbf(xs[None], X)
    assert np.isclose(y_hat, c + (ks @ np.linalg.solve(Kn, y - c)).item())
    assert np.isclose(var, _rbf(xs[None], xs[None]).item() - (ks @ np.linalg.solve(Kn, ks.T)).item())
    assert "1 × 30" in svg and "1 × 3" in svg and svg.startswith("<svg")


def test_build_picture_labels_real_sizes_and_shrinks_big_matrices():
    from types import SimpleNamespace as H

    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 5))
    K = _rbf(X, X, ls=2.0)
    hypers = [H(param="base_kernel.raw_lengthscale", index=i, label=f"ω {i}", value=0.1 * i) for i in range(5)] + \
             [H(param="raw_outputscale", index=0, label="Output scale (log10)", value=0.0)]
    svg = MF.build_svg(X, hypers, K, 1e-2, 0.0)
    for size in ("120 × 5", "120 × 120", "120 × 1", "1 × 5", "1 × 1"):
        assert size in svg
    assert MF._shrink(K).shape == (MF.MAX_CELLS, MF.MAX_CELLS)
    assert [b.name for b in MF.hyper_blocks(hypers)] == ["ω", "σ²"]


class _FakeRun:
    def __init__(self, arrays):
        self.a = arrays

    def __contains__(self, k):
        return k in self.a

    def __getitem__(self, k):
        return self.a[k]

    def prediction(self, k):
        return self.a[k]


def test_parity_interval_in_original_units_linear_and_log():
    from gpplus_gui.trainviz import _interval_original

    rng = np.random.default_rng(2)
    ys = rng.normal(size=20)
    ms, sd = ys + 0.1 * rng.normal(size=20), np.full(20, 0.2)
    ok = np.ones(20, bool)
    lin = _FakeRun({"test_mean": ms, "test_std": sd, "test_mean_original": 5 + 3 * ms, "y_test": 5 + 3 * ys,
                    "y_test_scaled": ys})
    lo, up = _interval_original(lin, ok)
    assert np.allclose(up - lo, 3 * 2 * 1.96 * 0.2)
    log = _FakeRun({"test_mean": ms, "test_std": sd, "test_mean_original": np.exp(ms), "y_test": np.exp(ys),
                    "y_test_scaled": ys})
    lo, up = _interval_original(log, ok)
    assert np.all(lo < np.exp(ms)) and np.all(up > np.exp(ms))
    assert _interval_original(_FakeRun({"test_mean": ms}), ok) is None


def test_light_recording_script_and_notes():
    from gpplus_gui import codegen, trainlayout
    from gpplus_gui.spec import ModelSpec, VariableSpec

    spec = ModelSpec(variables=[VariableSpec("x", "continuous"), VariableSpec("y", "output")])
    spec.data.path = "d.csv"
    light = codegen.generate_script(spec)
    assert "RECORDING = 'light'" in light and "RECORD_EVERY = 5" in light and "TEST_CURVES = False" in light
    assert "test_curve_points=30 if TEST_CURVES else 0" in light
    spec.train.recording = "full"
    assert "TEST_CURVES = True" in codegen.generate_script(spec)
    assert "kflow" in trainlayout.DEFAULT_HIDDEN


def test_summary_boxes_are_grouped():
    from gpplus_gui.trainviz import box_group

    assert box_group("Test RRMSE") == "Test scores" and box_group("95% interval coverage") == "Test scores"
    assert box_group("Logging time (record + save)") == "Cost of recording" and box_group("Run file") == "Cost of recording"
    assert box_group("Train time") == "Training" and box_group("Selected restart") == "Training"


def test_long_histories_are_thinned_for_drawing():
    from gpplus_gui.trainviz import PLOT_POINTS, _thin

    assert _thin(10) == slice(None)
    idx = _thin(10_000)
    assert len(idx) <= PLOT_POINTS + 1 and idx[0] == 0 and idx[-1] == 9_999


def test_both_pictures_use_the_same_rows_and_say_so():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(208, 3))
    svg_b = MF.build_svg(X, [], _rbf(X, X), 1e-2, 0.0, n_total=208)
    svg_p, _, _ = MF.predict_svg(X, np.zeros(208), X[0], _rbf, 1e-2, 0.0, n_total=208)
    assert "208 × 3" in svg_b and "208 × 208" in svg_b and "1 × 208" in svg_p and "rows used" not in svg_b
    Xs = X[:100]
    svg_b2 = MF.build_svg(Xs, [], _rbf(Xs, Xs), 1e-2, 0.0, n_total=208)
    assert "100 of 208 rows used" in svg_b2
