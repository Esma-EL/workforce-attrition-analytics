"""Step 2: overtime vs attrition (chi-square) and income of leavers vs stayers (Mann-Whitney)."""
import numpy as np
from scipy import stats

from src.pipeline import DB

SEED = 42


def newcombe_diff_ci(x1, n1, x2, n2, conf=0.95):
    """Newcombe hybrid-score CI for p1 - p2 (two Wilson intervals combined)."""
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = stats.binomtest(x1, n1).proportion_ci(conf, method="wilson")
    l2, u2 = stats.binomtest(x2, n2).proportion_ci(conf, method="wilson")
    d = p1 - p2
    return d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def overtime_vs_attrition(df):
    table = np.array([[((df.overtime == o) & (df.attrition == a)).sum() for a in (1, 0)] for o in (True, False)])
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    n = table.sum()
    (a, b), (c, d) = table
    (x1, n1), (x2, n2) = (a, a + b), (c, c + d)
    return dict(
        table=table, min_expected=expected.min(), chi2=chi2, p=p, dof=dof,
        rate_ot=x1 / n1, rate_no_ot=x2 / n2, diff=x1 / n1 - x2 / n2,
        diff_ci=newcombe_diff_ci(x1, n1, x2, n2),
        phi=np.sqrt(chi2 / n), odds_ratio=(a * d) / (b * c),
    )


def income_vs_attrition(df):
    leave = df.loc[df.attrition == 1, "monthly_income"].to_numpy()
    stay = df.loc[df.attrition == 0, "monthly_income"].to_numpy()
    u, p = stats.mannwhitneyu(leave, stay, alternative="two-sided")
    cl = u / (len(leave) * len(stay))  # P(leaver income > stayer income) + 0.5 * P(tie)
    boot = stats.bootstrap(
        (leave, stay), lambda x, y, axis: np.median(x, axis=axis) - np.median(y, axis=axis),
        n_resamples=10_000, confidence_level=0.95, method="BCa", random_state=SEED,
    )
    return dict(
        n_leave=len(leave), n_stay=len(stay), median_leave=np.median(leave), median_stay=np.median(stay),
        u=u, p=p, cl=cl, rank_biserial=2 * cl - 1,
        median_diff=np.median(leave) - np.median(stay),
        median_diff_ci=(boot.confidence_interval.low, boot.confidence_interval.high),
    )


if __name__ == "__main__":
    import duckdb

    df = duckdb.connect(str(DB), read_only=True).execute(
        "SELECT overtime, attrition, monthly_income FROM employees").df()
    for name, res in (("overtime vs attrition", overtime_vs_attrition(df)),
                      ("income, leavers vs stayers", income_vs_attrition(df))):
        print(f"\n== {name}")
        for k, v in res.items():
            print(f"{k:>14}: {v}")
