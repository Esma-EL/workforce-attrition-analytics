"""Step 5 tests. None of these call the model."""
import duckdb
import pytest

import src.agent as agent
from src.agent import MAX_ROWS, answer, check_select
from src.eval_agent import EVAL_SET, answer_matches, run_eval
from src.pipeline import CSV, build


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "SELECT 1;",
    "select department, count(*) FROM features GROUP BY 1",
    "WITH t AS (SELECT 1 AS a) SELECT a FROM t",
    "FROM features SELECT count(*)",
])
def test_allows_single_select(sql):
    assert check_select(sql) == sql


@pytest.mark.parametrize("sql", [
    "DROP TABLE features",
    "DELETE FROM features",
    "INSERT INTO features VALUES (1)",
    "UPDATE features SET age = 0",
    "CREATE TABLE x AS SELECT 1",
    "COPY (SELECT 1) TO 'out.csv'",
    "ATTACH 'other.duckdb'",
    "PRAGMA database_list",
    "SET enable_external_access = true",
    "EXPLAIN SELECT 1",
    "SELECT 1; DROP TABLE features",
    "SELECT 1; SELECT 2",
    "-- just a comment",
    "",
    "not sql at all",
])
def test_blocks_everything_else(sql):
    with pytest.raises(ValueError):
        check_select(sql)


@pytest.fixture
def con(tmp_path):
    p = tmp_path / "t.duckdb"
    w = duckdb.connect(str(p))
    w.execute("CREATE TABLE features AS SELECT 1 AS age")
    w.close()
    from src.agent import connect
    return connect(p)


def test_connection_is_read_only(con):
    with pytest.raises(duckdb.Error):
        con.execute("DROP TABLE features")


def test_connection_cannot_read_files(con, tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("x\n1\n")
    with pytest.raises(duckdb.Error):
        con.execute(f"SELECT * FROM read_csv('{f.as_posix()}')")


def test_answer_with_fake_model(con):
    assert answer("q", con, generate=lambda p: "SELECT age FROM features")["rows"] == [(1,)]
    bad = answer("q", con, generate=lambda p: "DROP TABLE features")
    assert bad["rows"] is None and "blocked" in bad["error"]


@pytest.mark.skipif(not CSV.exists(), reason="raw CSV is gitignored")
def test_gold_queries_run_and_perfect_model_scores_15(tmp_path):
    build(tmp_path / "t.duckdb", CSV).close()
    from src.agent import connect
    gold = dict(EVAL_SET)
    results = run_eval(connect(tmp_path / "t.duckdb"), generate=lambda p: gold[p.split("Question: ")[1].split("\nSQL:")[0]])
    assert len(results) == 15 and all(r["correct"] and r["answer_correct"] for r in results)


def test_row_limit(con):
    r = answer("q", con, generate=lambda p: "SELECT * FROM range(100000)")
    assert len(r["rows"]) == MAX_ROWS


def test_row_limit_survives_semicolon_and_comment(con):
    r = answer("q", con, generate=lambda p: "SELECT * FROM range(5000); -- trailing")
    assert r["error"] is None and len(r["rows"]) == MAX_ROWS


def test_timeout(con, monkeypatch):
    monkeypatch.setattr(agent, "TIMEOUT_S", 0.5)
    slow = "SELECT sum(hash(a.range * b.range)) FROM range(1000000) a, range(1000000) b"
    r = answer("q", con, generate=lambda p: slow)
    assert r["rows"] is None and "exceeded" in r["error"]


def test_prompt_has_schema_but_no_rows(con):
    schema = agent.schema_text(con)
    assert "features(age INTEGER)" in schema
    assert "SELECT" not in schema and "1" not in schema  # column names and types only


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv(agent.KEY_VAR, raising=False)
    with pytest.raises(RuntimeError, match=agent.KEY_VAR):
        agent.ask_model("x")


GOLD = [("Sales",), ("HR",)]


@pytest.mark.parametrize("got", [
    [("Sales",), ("HR",)],
    [("HR",), ("Sales",)],                          # row order ignored
    [("Sales", 0.2), ("HR", 0.1)],                   # extra column after
    [(0.2, "Sales"), (0.1, "HR")],                   # extra column before
    [("Sales", 1, "x"), ("HR", 2, "y")],
])
def test_answer_matches_allows_extra_columns(got):
    assert answer_matches(got, GOLD)


@pytest.mark.parametrize("got", [
    [("Sales",), ("R&D",)],                          # wrong value
    [("Sales", 0.2), ("R&D", 0.1)],                  # wrong value, extra column
    [("Sales",)],                                    # missing row
    [("Sales",), ("HR",), ("R&D",)],                 # extra row
    [(0.2,), (0.1,)],                                # gold column absent
    [],
])
def test_answer_matches_rejects_wrong_values_or_row_count(got):
    assert not answer_matches(got, GOLD)


def test_answer_matches_numbers_and_empty():
    assert answer_matches([(0.16122, 5)], [(0.161,)])  # floats rounded like the strict score
    assert answer_matches([], [])
    assert not answer_matches([(0.2, 5)], [(0.161,)])
