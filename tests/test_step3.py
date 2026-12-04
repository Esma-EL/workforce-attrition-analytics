import numpy as np

from src.model import DROP, RATIOS, load, preprocessor, recall_at_top


def test_null_ratios_are_imputed_with_flag():
    df = load()
    X = df.drop(columns=DROP)
    assert X[RATIOS].isna().any(axis=1).sum() == (df.years_at_company == 0).sum() > 0
    out = preprocessor(X).fit_transform(X)
    assert not np.isnan(out).any()


def test_recall_at_top():
    y = np.array([1, 0, 0, 1, 0]); p = np.array([.9, .1, .2, .8, .3])
    assert recall_at_top(y, p, 0.4) == 1.0
