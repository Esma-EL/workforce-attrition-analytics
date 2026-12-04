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
