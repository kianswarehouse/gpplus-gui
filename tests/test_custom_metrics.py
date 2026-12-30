import sys
from types import SimpleNamespace

import numpy as np

from gpplus_gui import metrics as M


def test_parse_and_register(tmp_path, monkeypatch):
    (tmp_path / "my_metrics_mod.py").write_text(
        "import numpy as np\ndef mae(y, m, s):\n    return float(np.mean(np.abs(m - y)))\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    text = "# comment\nMAE mine = my_metrics_mod:mae lower\nbad line\nBroken = nowhere_mod:f\n"
    assert M.parse_user_metrics(text) == [("MAE mine", "my_metrics_mod:mae", "lower"),
                                          ("Broken", "nowhere_mod:f", None)]
    problems = M.register_user_metrics(text)
    assert len(problems) == 1 and "Broken" in problems[0]
    m = M.BY_KEY["user:MAE mine"]
    assert m.group == "Custom" and m.better == "lower"

    class Run(SimpleNamespace):
        def __contains__(self, k):
            return k in self.a

        def __getitem__(self, k):
            return self.a[k]

        def prediction(self, k):
            return self.a[k]

    y = np.array([1.0, 2.0, 3.0])
    run = Run(a={"y_test": y, "test_mean_original": y + 0.5})
    assert m.fn(run) == 0.5
    M.register_user_metrics("")  # removed again
    assert "user:MAE mine" not in M.BY_KEY
    sys.modules.pop("my_metrics_mod", None)
