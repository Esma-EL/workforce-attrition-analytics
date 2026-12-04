import numpy as np
import pandas as pd

from src.stats_tests import income_vs_attrition, newcombe_diff_ci, overtime_vs_attrition


def test_newcombe_known_value():
    # Newcombe (1998) example: 56/70 vs 48/80 -> (0.0524, 0.3339)
    lo, hi = newcombe_diff_ci(56, 70, 48, 80)
    assert round(lo, 4) == 0.0524 and round(hi, 4) == 0.3339


def test_overtime_and_income_on_synthetic_data():
    rng = np.random.default_rng(0)
    n = 2000
    ot = rng.random(n) < 0.3
    att = (rng.random(n) < np.where(ot, 0.3, 0.1)).astype(int)
    inc = rng.lognormal(8.5, 0.5, n) * np.where(att == 1, 0.7, 1.0)
    df = pd.DataFrame(dict(overtime=ot, attrition=att, monthly_income=inc))
    r = overtime_vs_attrition(df)
    assert r["p"] < 0.001 and r["diff_ci"][0] < r["diff"] < r["diff_ci"][1] and r["odds_ratio"] > 1
    i = income_vs_attrition(df)
    assert i["p"] < 0.001 and i["cl"] < 0.5 and i["median_diff_ci"][1] < 0
