# workforce-attrition-analytics
Workforce attrition analytics: SQL data preparation, statistical testing, an evaluated ML model and a guarded text-to-SQL agent on public HR data.

## Setup (step 1)

```
pip install -r requirements.txt
# place WA_Fn-UseC_-HR-Employee-Attrition.csv in data/ (git-ignored)
python -m src.pipeline      # loads CSV into data/hr.duckdb and runs sql/01..03
python -m pytest
```

SQL pipeline: `01_clean.sql` (typed `employees`), `02_features.sql` (`features`), `03_kpis.sql` (`kpi_*` views).

## Evaluation by group (step 4)

Logistic regression, out-of-fold predictions, one global cutoff (top 20% of all employees flagged). Recall = share of leavers flagged; FPR = share of stayers flagged. Wilson 95% intervals. `python -c "from src.model import *; print(evaluate_by_group(load()))"`

| Group | n | Leavers | Recall (95% CI) | FPR (95% CI) |
|---|---|---|---|---|
| Female | 588 | 87 | 0.66 (0.55-0.75) | 0.11 (0.08-0.14) |
| Male | 882 | 150 | 0.63 (0.55-0.70) | 0.12 (0.10-0.15) |
| Age <30 | 326 | 91 | 0.78 (0.68-0.85) | 0.18 (0.14-0.24) |
| Age 30-39 | 622 | 89 | 0.63 (0.53-0.72) | 0.11 (0.08-0.14) |
| Age 40-49 | 349 | 34 | 0.47 (0.31-0.63) | 0.11 (0.08-0.14) |
| Age 50+ | 173 | 23 | 0.35 (0.19-0.55) | 0.07 (0.04-0.12) |
| HR | 63 | 12 | 0.67 (0.39-0.86) | 0.16 (0.08-0.28) |
| R&D | 961 | 133 | 0.58 (0.49-0.66) | 0.10 (0.08-0.12) |
| Sales | 446 | 92 | 0.72 (0.62-0.80) | 0.14 (0.11-0.18) |

- **Gender:** no detectable gap; intervals overlap on both metrics.
- **Age:** the clearest disparity. Under-30s are flagged most (35%) and have the highest FPR (18%, so stayers in this band are flagged about 2.7x as often as in the 50+ band). The 50+ band is flagged least and its leavers are mostly missed (recall 0.35, but only 23 leavers, so the interval is wide). Age is also a model input, and part of this reflects real differences in base attrition by band.
- **Department:** Sales has higher recall and FPR than R&D, and the intervals only partly overlap. HR (63 staff, 12 leavers) is too small to conclude anything.
- Group metrics at a single cutoff are not a fairness guarantee: equal recall and equal FPR cannot generally both hold when base rates differ.

## Limits and governance

- **Aggregate use only.** Output is for headcount-level planning, such as which teams or bands to investigate. It must not be used to flag, rank, rate, promote, dismiss or otherwise decide about an individual employee.
- **Never individual decisions.** Recall of about 0.6 and an FPR of about 0.1 mean that around 4 in 10 leavers are missed and the flagged list contains many stayers. Individual scores are not reliable enough to act on, and acting on them would affect people on the basis of a guess.
- **Fictional data.** The dataset (IBM HR Analytics sample) is synthetic. Rates, effect sizes and group gaps here do not describe any real workforce and must not be transferred to one. Real use would need a legal basis, a privacy impact assessment and employee notice.
- **Association, not causation.** Odds ratios for overtime, income and the rest are adjusted associations in observational data. They do not show that changing overtime or pay would change attrition.
- **Protected attributes.** Age and gender are in the feature set, and group performance differs by age. Any real deployment would need a decision on whether to exclude them, and a recurring check of group metrics.
- **Small groups and one dataset.** Several groups have fewer than 100 leavers, so group gaps are imprecise. There is no external validation, and no check of how the model behaves over time.
