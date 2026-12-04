"""Step 1: load the raw IBM HR CSV into DuckDB, then run sql/01..03 in order."""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
DB = ROOT / "data" / "hr.duckdb"
SQL_FILES = ["01_clean.sql", "02_features.sql", "03_kpis.sql"]


def build(db_path=DB, csv_path=CSV):
    con = duckdb.connect(str(db_path))
    # all_varchar: keep raw exactly as in the file; 01_clean.sql does every cast explicitly.
    con.execute(
        "CREATE OR REPLACE TABLE raw_hr AS "
        "SELECT * FROM read_csv(?, header = true, all_varchar = true)",
        [str(csv_path)],
    )
    for name in SQL_FILES:
        con.execute((ROOT / "sql" / name).read_text(encoding="utf-8"))
    return con


if __name__ == "__main__":
    con = build()
    print("raw_hr rows:", con.sql("SELECT count(*) FROM raw_hr").fetchone()[0])
