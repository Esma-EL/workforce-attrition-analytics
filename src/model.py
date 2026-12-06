"""Step 3: logistic regression vs gradient boosting (stratified 5-fold CV), then overtime/income adjusted for level and tenure."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.pipeline import DB

SEED = 42
TOP_FRAC = 0.20  # recall is measured when the top 20% highest-risk employees are flagged
RATIOS = ["promo_gap_ratio", "manager_tenure_ratio"]  # NULL exactly when years_at_company = 0
DROP = ["employee_id", "attrition", "age_band", "tenure_band", "income_vs_level"]


def load():
    import duckdb
    df = duckdb.connect(str(DB), read_only=True).execute("SELECT * FROM features").df()
    df["overtime"] = df["overtime"].astype(int)
    return df


def preprocessor(X):
    cat = X.select_dtypes("object").columns.tolist()
    num = [c for c in X.columns if c not in cat and c not in RATIOS]
    # first-year staff: ratio undefined -> 0 (no time elapsed, so no gap) plus a missing flag
    ratios = make_pipeline(SimpleImputer(strategy="constant", fill_value=0, add_indicator=True))
    return ColumnTransformer(
        [("num", StandardScaler(), num), ("ratio", ratios, RATIOS),
         ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])


def models(X):
    lr = LogisticRegression(C=1.0, max_iter=2000)
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=SEED)
    return {"logistic": lr, "gradient_boosting": gb}


def recall_at_top(y, p, frac=TOP_FRAC):
    k = int(round(frac * len(y)))
    return y[np.argsort(-p)[:k]].sum() / y.sum()


def cross_validate(X, y, clf, prep):
    rows = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = Pipeline([("prep", prep), ("clf", clf)]).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        rows.append(dict(pr_auc=average_precision_score(y[te], p), recall_top20=recall_at_top(y[te], p),
                         brier=brier_score_loss(y[te], p)))
    return pd.DataFrame(rows)


def compare_models(df):
    X, y = df.drop(columns=DROP), df["attrition"].to_numpy()
    out = {n: cross_validate(X, y, clf, preprocessor(X)) for n, clf in models(X).items()}
    p = y.mean()
    out["baseline (prevalence)"] = pd.DataFrame([dict(pr_auc=p, recall_top20=TOP_FRAC, brier=p * (1 - p))])
    return out


def adjusted_effects(df):
    """Logit: attrition ~ level + tenure, then + overtime + income. Returns fits and LR tests."""
    d = df.assign(income_k=df.monthly_income / 1000)
    base = smf.logit("attrition ~ C(job_level) + years_at_company", d).fit(disp=0)
    full = smf.logit("attrition ~ C(job_level) + years_at_company + overtime + income_k", d).fit(disp=0)
    no_ot = smf.logit("attrition ~ C(job_level) + years_at_company + income_k", d).fit(disp=0)
    no_inc = smf.logit("attrition ~ C(job_level) + years_at_company + overtime", d).fit(disp=0)
    lr = lambda small, big, k: stats.chi2.sf(2 * (big.llf - small.llf), k)
    ci = np.exp(full.conf_int())
    odds = pd.DataFrame({"OR": np.exp(full.params), "lo": ci[0], "hi": ci[1], "p": full.pvalues})
    return dict(odds=odds, p_overtime=lr(no_ot, full, 1), p_income=lr(no_inc, full, 1),
                p_both=lr(base, full, 2), income_level_corr=df.monthly_income.corr(df.job_level))


def incremental_cv(df):
    """Out-of-fold PR-AUC / Brier of level+tenure vs level+tenure+overtime+income (logistic)."""
    y = df["attrition"].to_numpy()
    res = {}
    for name, cols in {"level+tenure": ["job_level", "years_at_company"],
                       "+ overtime + income": ["job_level", "years_at_company", "overtime", "monthly_income"]}.items():
        X = df[cols].assign(job_level=df.job_level.astype(str))
        prep = ColumnTransformer([("c", OneHotEncoder(), ["job_level"])], remainder=StandardScaler())
        res[name] = cross_validate(X, y, LogisticRegression(max_iter=2000), prep)
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    df = load()
    print(f"n={len(df)}, prevalence={df.attrition.mean():.3f}, NULL ratios={df[RATIOS].isna().any(axis=1).sum()}")
    summarize = lambda r: pd.concat({k: v.agg(["mean", "std"]).T for k, v in r.items()}).round(3)
    print("\n== 5-fold CV (mean, std across folds)\n", summarize(compare_models(df)))
    eff = adjusted_effects(df)
    print("\n== adjusted logit (income per $1000, job level categorical)\n", eff["odds"].round(3))
    print({k: round(v, 4) for k, v in eff.items() if k != "odds"})
    print("\n== incremental CV (logistic)\n", summarize(incremental_cv(df)))


def oof_predictions(df):
    """Out-of-fold probabilities for every model (each row predicted by a model that never saw it)."""
    X, y = df.drop(columns=DROP), df["attrition"].to_numpy()
    out = {}
    for name, clf in models(X).items():
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            m = Pipeline([("prep", preprocessor(X)), ("clf", clf)]).fit(X.iloc[tr], y[tr])
            p[te] = m.predict_proba(X.iloc[te])[:, 1]
        out[name] = p
    return y, out


def reliability(df, path="figures/reliability.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    from sklearn.calibration import calibration_curve

    y, preds = oof_predictions(df)
    no_skill = y.mean() * (1 - y.mean())
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for name, p in preds.items():
        frac, mean_p = calibration_curve(y, p, n_bins=8, strategy="quantile")  # quantile: equal counts per bin
        ax.plot(mean_p, frac, "o-", label=f"{name} (Brier {brier_score_loss(y, p):.4f})")
    ax.set(xlabel="mean predicted probability", ylabel="observed attrition rate", xlim=(0, 1), ylim=(0, 1),
           title=f"Reliability, out-of-fold (no-skill Brier {no_skill:.4f})")
    ax.legend(loc="upper left")
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return y, preds, no_skill


def group_metrics(df, p, by, frac=TOP_FRAC):
    """Recall and FPR per group at one global cutoff (flag top `frac` overall), with Wilson 95% CIs."""
    flag = p >= np.sort(p)[::-1][int(round(frac * len(p))) - 1]
    d = df.assign(flag=flag)
    rate = lambda hit, n: (hit / n, *stats.binomtest(int(hit), int(n)).proportion_ci(0.95, method="wilson")) if n else (np.nan,) * 3
    rows = []
    for g, s in d.groupby(by):
        pos, neg = s[s.attrition == 1], s[s.attrition == 0]
        r, f = rate(pos.flag.sum(), len(pos)), rate(neg.flag.sum(), len(neg))
        rows.append({by: g, "n": len(s), "leavers": len(pos), "flagged": s.flag.mean(),
                     "recall": r[0], "recall_lo": r[1], "recall_hi": r[2],
                     "fpr": f[0], "fpr_lo": f[1], "fpr_hi": f[2]})
    return pd.DataFrame(rows).set_index(by)


def evaluate_by_group(df, model="logistic"):
    _, preds = oof_predictions(df)
    return {by: group_metrics(df, preds[model], by) for by in ["gender", "age_band", "department"]}
