import numpy as np
import pytest

from src.pipeline import DB
from src.model import DROP, RATIOS, load, preprocessor, recall_at_top


@pytest.mark.skipif(not DB.exists(), reason="database is built from the CSV, which is not in the repo")
def test_null_ratios_are_imputed_with_flag():
    df = load()
    X = df.drop(columns=DROP)
    assert X[RATIOS].isna().any(axis=1).sum() == (df.years_at_company == 0).sum() > 0
    out = preprocessor(X).fit_transform(X)
    assert not np.isnan(out).any()


def test_recall_at_top():
    y = np.array([1, 0, 0, 1, 0]); p = np.array([.9, .1, .2, .8, .3])
    assert recall_at_top(y, p, 0.4) == 1.0


def test_group_metrics_global_cutoff():
    import pandas as pd
    from src.model import group_metrics
    df = pd.DataFrame({"attrition": [1, 1, 0, 0, 0, 0, 1, 0, 0, 0], "g": list("aabbbbaabb")})
    p = np.array([.9, .8, .7, .1, .1, .1, .6, .2, .1, .1])
    m = group_metrics(df, p, "g", frac=0.3)  # flags the top 3: indices 0, 1, 2
    assert m.loc["a", "recall"] == 2 / 3 and m.loc["b", "fpr"] == 1 / 6 and m.n.sum() == 10
