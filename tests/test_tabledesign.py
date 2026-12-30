from types import SimpleNamespace

from gpplus_gui import tabledesign as T


def _run(rrmse, nis, r2):
    return SimpleNamespace(test_metrics={"rrmse": rrmse, "nis": nis, "r2": r2, "coverage95": 0.9},
                           selected=None, restarts=[])


ROWS = [("RBF", _run(0.10, 0.5, 0.90), None), ("Matern", _run(0.05, 0.7, 0.95), None)]


def test_columns_order_decimals_and_best():
    d = T.TableDesign(columns=["r2", "rrmse", "nis"], decimals={"rrmse": 2}, row_title="Model")
    head, body, marks, n = T.table(ROWS, d)
    assert head == ["Model", "Test R²", "Test RRMSE", "Test NIS"] and n == 2
    assert body[0][2] == "0.10" and body[1][2] == "0.05"
    assert marks[1][1] and marks[1][2] and marks[0][3]  # higher R², lower RRMSE, lower NIS
    assert not marks[0][1]


def test_csv_markdown_latex_and_transpose():
    d = T.TableDesign(columns=["rrmse", "nis"], aggs={"rrmse": {"mean": True}}, caption="Wing 50% split",
                      label="tab:wing", size="footnotesize", fit_width=True)
    csv = T.render(ROWS, d, "csv")
    assert csv.splitlines()[0] == "Run,Test RRMSE,Test NIS" and len(csv.splitlines()) == 4
    md = T.render(ROWS, d, "md")
    assert "**0.0500**" in md
    tex = T.render(ROWS, d, "tex")
    for part in (r"\toprule", r"\midrule", r"\bottomrule", r"\caption{Wing 50\% split}", r"\label{tab:wing}",
                 r"\footnotesize", r"\resizebox{\linewidth}{!}{%", r"\textbf{0.0500}"):
        assert part in tex
    assert tex.count(r"\midrule") == 2  # one under the header, one above the mean row
    head, body, _, _ = T.table(ROWS, T.TableDesign(columns=["rrmse", "nis"], transpose=True))
    assert head == ["", "RBF", "Matern"] and [r[0] for r in body] == ["Test RRMSE", "Test NIS"]


def test_designs_are_saved_by_name(tmp_path):
    store = tmp_path / "designs.json"
    T.save_design(T.TableDesign(name="paper", columns=["nis", "rrmse", "nope"]), store)
    got = T.load_designs(store)
    assert list(got) == ["paper"] and got["paper"].columns == ["nis", "rrmse"]
    T.delete_design("paper", store)
    assert T.load_designs(store) == {}


def test_study_rows_and_pivot():
    summary = [{"dataset": "wing", "model": "rbf", "RRMSE_median": 0.02, "NIS_median": 0.3, "fits": 5},
               {"dataset": "wing", "model": "tabpfn", "RRMSE_median": 0.05, "NIS_median": 0.2, "fits": 5},
               {"dataset": "borehole", "model": "rbf", "RRMSE_median": 0.01, "NIS_median": 0.1, "fits": 5}]
    rows = T.study_rows(summary)
    d = T.TableDesign(columns=["NIS_median", "RRMSE_median"], row_title="Dataset · model")
    head, body, marks, n = T.table(rows, d, T.STUDY_COLUMNS)
    assert head == ["Dataset · model", "NIS (median)", "RRMSE (median)"] and body[0][0] == "wing · rbf" and n == 3
    assert marks[2][1] and marks[2][2]  # borehole · rbf is best in both
    p = T.TableDesign(pivot="RRMSE_median", row_title="Dataset", decimals={"RRMSE_median": 3})
    head, body, marks, _ = T.table(rows, p, T.STUDY_COLUMNS)
    assert head == ["Dataset", "rbf", "tabpfn"]
    assert body == [["wing", "0.020", "0.050"], ["borehole", "0.010", "-"]]
    assert marks[0] == [False, True, False]  # best model per dataset
    assert r"\begin{tabular}{lrr}" in T.render(rows, p, "tex", T.STUDY_COLUMNS)
