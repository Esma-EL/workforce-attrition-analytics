import pytest

from src.pipeline import CSV, build

pytestmark = pytest.mark.skipif(not CSV.exists(), reason="raw CSV is not in the repo")


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    return build(tmp_path_factory.mktemp("db") / "t.duckdb", CSV)


def test_row_counts_match_raw(con):
    assert con.execute("SELECT count(*) FROM raw_hr").fetchone()[0] == con.execute("SELECT count(*) FROM features").fetchone()[0]


def test_id_unique_and_target_valid(con):
    assert con.execute("SELECT count(DISTINCT employee_id) = count(*) FROM employees").fetchone()[0]
    assert con.execute("SELECT count(*) FROM employees WHERE attrition IS NULL").fetchone()[0] == 0


def test_kpi_groups_sum_to_headcount(con):
    total = con.execute("SELECT headcount FROM kpi_overall").fetchone()[0]
    for v in ["kpi_by_department", "kpi_by_job_role", "kpi_by_overtime", "kpi_by_tenure_band", "kpi_by_age_band"]:
        assert con.execute(f"SELECT sum(headcount) FROM {v}").fetchone()[0] == total, v
