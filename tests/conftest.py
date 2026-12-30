import numpy as np
import pandas as pd
import pytest

from gpplus_gui.data import default_variables
from gpplus_gui.spec import ModelSpec


@pytest.fixture
def mixed_df():
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({
        "a": rng.uniform(0, 10, n),
        "b": rng.uniform(100, 200, n),
        "mat": rng.choice(["steel", "al", "ti"], n),
        "src": rng.choice(["hi", "lo"], n),
    })
    df["y"] = np.sin(df.a) + df.b / 100 + (df.mat == "al") * 0.5 + (df.src == "lo") * 0.2
    return df


@pytest.fixture
def mixed_spec(mixed_df, tmp_path):
    path = tmp_path / "data.csv"
    mixed_df.to_csv(path, index=False)
    spec = ModelSpec(name="test_model", variables=default_variables(mixed_df))
    spec.data.path = str(path)
    spec.set_role("src", "source")
    spec.train.num_inits = 1
    spec.train.recording = "full"  # these tests check the full history (test curves); light has its own tests
    return spec
