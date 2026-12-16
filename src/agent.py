"""Step 5: guarded text-to-SQL agent. Question -> Claude Haiku -> one SELECT -> read-only DuckDB."""
import json
import os
import re
import sys
import threading

import anthropic
import duckdb

from src.pipeline import DB

MODEL = "claude-haiku-5-5"
KEY_VAR = "ATTRITION_ANTHROPIC_API_KEY"  # read from the environment only; never stored or logged
MAX_ROWS = 1000  # rows returned to the user
TIMEOUT_S = 10   # seconds a query may run before it is interrupted

_parser = duckdb.connect()  # in-memory, only used to parse


def check_select(sql):
    """Raise ValueError unless `sql` is exactly one SELECT statement (DuckDB's own parser decides)."""
    try:
        n = len(_parser.extract_statements(sql))
    except duckdb.Error as e:
        raise ValueError(f"blocked: {e}") from e
    if n != 1:  # json_serialize_sql alone lets "SELECT 1; SELECT 2" and "" through
        raise ValueError("blocked: need exactly one statement")
    out = json.loads(_parser.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
    if out.get("error"):
        raise ValueError(f"blocked: {out.get('error_message')}")
    return sql


def connect(db_path=DB):
    # read_only: no writes possible; no external access: SELECT read_csv('/any/file') fails too.
    return duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": False})


def schema_text(con):
    rows = con.execute(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_name = 'features' OR table_name LIKE 'kpi_%' ORDER BY table_name, ordinal_position"
    ).fetchall()
    tables = {}
    for t, c, d in rows:
        tables.setdefault(t, []).append(f"{c} {d}")
    return "\n".join(f"{t}({', '.join(cols)})" for t, cols in tables.items())


def build_prompt(question, schema):
    return (
        "You write DuckDB SQL for an HR attrition database. attrition = 1 means the employee left; "
        "attrition_rate is a fraction 0..1. Prefer the kpi_* views when they answer the question.\n"
        f"Tables and views:\n{schema}\n\n"
        "Reply with ONE SELECT statement and nothing else.\n"
        f"Question: {question}\nSQL:"
    )


def ask_model(prompt):
    # prompt holds the question and the table schema only, never any rows
    key = os.environ.get(KEY_VAR)
    if not key:
        raise RuntimeError(f"set the {KEY_VAR} environment variable")
    msg = anthropic.Anthropic(api_key=key).messages.create(
        model=MODEL, max_tokens=600, messages=[{"role": "user", "content": prompt}]
    )
    text = next(b.text for b in msg.content if b.type == "text")  # skip any thinking block
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S)  # models like to wrap SQL in fences
    return (m.group(1) if m else text).strip()


def run_limited(con, sql):
    """Run a checked SELECT with a row cap and a wall-clock timeout; return (columns, rows)."""
    timer = threading.Timer(TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        cur = con.execute(sql)  # run the checked SQL untouched; wrapping it in a subquery breaks on trailing comments
        return [d[0] for d in cur.description], cur.fetchmany(MAX_ROWS)
    except duckdb.InterruptException as e:
        raise TimeoutError(f"blocked: query exceeded {TIMEOUT_S}s") from e
    finally:
        timer.cancel()


def answer(question, con=None, generate=ask_model):
    """Return dict(question, sql, columns, rows, error). Never raises on bad SQL, so one failure can't stop an eval."""
    con = con or connect()
    res = {"question": question, "sql": None, "columns": None, "rows": None, "error": None}
    try:
        res["sql"] = check_select(generate(build_prompt(question, schema_text(con))))
        res["columns"], res["rows"] = run_limited(con, res["sql"])
    except Exception as e:  # blocked, invalid SQL, timeout, or API failure
        res["error"] = str(e)
    return res


if __name__ == "__main__":
    r = answer(" ".join(sys.argv[1:]))
    print("SQL:\n", r["sql"])
    print("ERROR:" if r["error"] else "RESULT:", r["error"] or (r["columns"], r["rows"]))
