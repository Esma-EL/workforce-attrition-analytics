# workforce-attrition-analytics

**Question:** which factors go with employees leaving, how well can a simple model rank who is at risk, and can an LLM answer HR questions over the data safely?

Data: [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (Kaggle), 1,470 employees, 237 leavers (16.1%). **The data is fictional**, a synthetic sample made by IBM, so no result here describes a real workforce. Built with Claude Code.

## Method

1. **SQL (DuckDB):** raw CSV, typed `employees`, a `features` table, and `kpi_*` views (`sql/01..03`).
2. **Statistics:** overtime vs attrition (chi-square, Newcombe CI), income of leavers vs stayers (Mann-Whitney, bootstrap CI), then one logit with overtime and income together, adjusted for job level and tenure (each effect is adjusted for the other).
3. **Models:** logistic regression vs gradient boosting, stratified 5-fold cross-validation; every prediction is out-of-fold.
4. **Fairness check and agent:** recall and false-positive rate by gender, age band and department; a guarded text-to-SQL agent scored on 15 questions.

## Key results

| Finding | Value |
|---|---|
| Attrition, overtime vs none | 30.5% vs 10.4% (+20.1 points, 95% CI 15.4 to 25.0) |
| Overtime odds ratio, adjusted for job level, tenure, income | 4.14 (95% CI 3.06 to 5.59) |
| Median monthly income, leavers vs stayers | 3,202 vs 5,204 (difference -2,002, 95% CI -2,454 to -1,425) |
| PR-AUC (5-fold mean): logistic / boosting / random | 0.634 / 0.569 / 0.161 |
| Recall when the top 20% are flagged: logistic / boosting / random | 0.63 / 0.57 / 0.20 |

Income and job level correlate at 0.95, so the income effect is hard to separate from seniority.

![Two bar charts of attrition rate: 30.5% with overtime vs 10.4% without, and falling from 34.9% in tenure year 0-1 to 10.4% at 10+ years, with the overall 16.1% as a dashed line.](docs/images/attrition_drivers.png)

*Attrition is about three times higher with overtime, and in the first two years compared with 10+ years.*

![Precision-recall curves: logistic regression (PR-AUC 0.63) beats gradient boosting (0.55) at almost every recall level, and both are far above the random baseline of 0.16.](docs/images/precision_recall.png)

*Logistic regression beats gradient boosting at almost every recall level. The chart pools all out-of-fold predictions, so its PR-AUC differs slightly from the fold means above.*

## Evaluation by group

One global cutoff (top 20% of all employees flagged), logistic regression, out-of-fold predictions. Recall = share of leavers flagged; FPR = share of stayers flagged; Wilson 95% intervals.

| Group | n | Leavers | Recall (95% CI) | FPR (95% CI) |
|---|---|---|---|---|
| Female | 588 | 87 | 0.66 (0.55-0.75) | 0.11 (0.08-0.14) |
| Male | 882 | 150 | 0.63 (0.55-0.70) | 0.12 (0.10-0.15) |
| Age <30 | 326 | 91 | 0.78 (0.68-0.85) | 0.18 (0.14-0.24) |
| Age 30-39 | 622 | 89 | 0.63 (0.53-0.72) | 0.11 (0.08-0.14) |
| Age 40-49 | 349 | 34 | 0.47 (0.31-0.63) | 0.10 (0.08-0.14) |
| Age 50+ | 173 | 23 | 0.35 (0.19-0.55) | 0.07 (0.04-0.12) |
| HR | 63 | 12 | 0.67 (0.39-0.86) | 0.16 (0.08-0.28) |
| R&D | 961 | 133 | 0.58 (0.49-0.66) | 0.10 (0.08-0.12) |
| Sales | 446 | 92 | 0.72 (0.62-0.80) | 0.14 (0.11-0.18) |

Gender shows no detectable gap. Age is the clearest disparity: under-30s are flagged most, and the 50+ band's leavers are mostly missed (few leavers, wide interval). HR is too small to conclude anything.

## Limits and governance

- **Aggregate use only.** Never to flag, rank or decide about an individual. Recall near 0.6 and FPR near 0.1 mean many leavers are missed and many stayers are flagged.
- **Association, not causation.** Odds ratios are adjusted associations in observational data.
- **Protected attributes.** Age and gender are model inputs and group performance differs by age; a real deployment would need to decide whether to exclude them and keep checking group metrics.
- **Small groups, one dataset.** Several groups have under 100 leavers; there is no external validation. Real use would need a legal basis, a privacy impact assessment and employee notice.

## Text-to-SQL agent

`src/agent.py` sends a question to `claude-haiku-5-5` and runs the returned SQL on the database.

**Guardrails:** DuckDB's own parser must see exactly one `SELECT`; the connection is read-only with external file access disabled; at most 1,000 rows come back; queries stop after 10 seconds; the model receives table and column names and types only, never rows; the API key is read from `ATTRITION_ANTHROPIC_API_KEY` and never stored.

**Evaluation** (`python -m src.eval_agent`, 15 questions with gold answers computed from the SQL tables and views):

| Score | Result | Meaning |
|---|---|---|
| Strict | 10/15 | Same rows and exactly the gold columns |
| Answer correct | 15/15 | Same number of rows and the gold columns present; extra columns allowed (the extra columns are not checked). Added after the first run, once the misses turned out to be extra columns |

The five strict misses are all extra columns, such as the rate next to a department name. The first run scored 9/15 strict: the gold answer to question 15 ("more than 10 years") used the `10+` tenure band, which includes exactly 10 years (366 employees), so it was corrected to `years_at_company > 10` (246). 15 questions is a small set; results may vary between runs.

**Example** (question 4 of the set; the SQL below is what the model generated in one run):

```sql
-- Which department has the highest attrition rate?
SELECT department, attrition_rate
FROM kpi_by_department
ORDER BY attrition_rate DESC
LIMIT 1;
-- result: ('Sales', 0.2063)
```

The gold answer is `Sales`, so this passes the answer-correct score and fails the strict one because of the extra `attrition_rate` column.

## Reproduce (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# put WA_Fn-UseC_-HR-Employee-Attrition.csv in data\ (git-ignored)
.\.venv\Scripts\python.exe -m src.pipeline       # builds data\hr.duckdb
.\.venv\Scripts\python.exe -m pytest             # data-dependent tests skip without the CSV
.\.venv\Scripts\python.exe -m src.model          # model comparison and adjusted effects
.\.venv\Scripts\python.exe -m src.make_charts    # docs\images\*.png
$env:ATTRITION_ANTHROPIC_API_KEY = "<your key>"
.\.venv\Scripts\python.exe -m src.eval_agent
```
