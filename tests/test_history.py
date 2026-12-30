from gpplus_gui.history import History
from gpplus_gui.spec import ModelSpec, VariableSpec


def test_undo_redo_restores_in_place():
    spec = ModelSpec(variables=[VariableSpec("x", "continuous"), VariableSpec("y", "output")])
    kernel, train, variables = spec.kernel, spec.train, spec.variables
    h = History(merge_s=0)
    h.record(spec, now=0)
    spec.kernel.kind = "matern"
    h.record(spec, now=10)
    spec.train.num_inits = 4
    spec.variables[0].role = "categorical"
    h.record(spec, now=20)
    assert h.undo(spec) and spec.train.num_inits == 16 and spec.variables[0].role == "continuous"
    assert spec.kernel is kernel and spec.train is train and spec.variables is variables  # widgets stay bound
    assert h.undo(spec) and spec.kernel.kind == "gaussian"
    assert not h.undo(spec)
    assert h.redo(spec) and spec.kernel.kind == "matern"
    spec.kernel.ard = False
    h.record(spec, now=30)
    assert not h.can_redo()  # a new edit drops the redo steps


def test_quick_edits_merge_into_one_step():
    spec = ModelSpec()
    h = History(merge_s=1.0)
    h.record(spec, now=0)
    spec.train.num_inits = 1
    h.record(spec, now=5)
    spec.train.num_inits = 12
    h.record(spec, now=5.3)
    spec.train.num_inits = 123
    h.record(spec, now=5.6)
    assert len(h.past) == 2
    assert h.undo(spec) and spec.train.num_inits == 16
