"""Step 5 evaluation: 15 questions, gold answers computed from the SQL views (03_kpis.sql).

Run: python -m src.eval_agent   (needs ATTRITION_ANTHROPIC_API_KEY in the environment)
"""
from itertools import permutations

from src.agent import answer, connect

# (question, gold SQL over the kpi_* views)
EVAL_SET = [
    ("How many employees are there?", "SELECT headcount FROM kpi_overall"),
    ("How many employees have left the company?", "SELECT leavers FROM kpi_overall"),
    ("What is the overall attrition rate?", "SELECT attrition_rate FROM kpi_overall"),
    ("Which department has the highest attrition rate?",
     "SELECT department FROM kpi_by_department ORDER BY attrition_rate DESC LIMIT 1"),
    ("Which department has the lowest attrition rate?",
     "SELECT department FROM kpi_by_department ORDER BY attrition_rate ASC LIMIT 1"),
    ("Which job role has the highest attrition rate?",
     "SELECT job_role FROM kpi_by_job_role ORDER BY attrition_rate DESC LIMIT 1"),
    ("What is the attrition rate of employees who work overtime?",
     "SELECT attrition_rate FROM kpi_by_overtime WHERE overtime"),
    ("How many Sales Representatives are there?",
     "SELECT headcount FROM kpi_by_job_role WHERE job_role = 'Sales Representative'"),
    ("Which tenure band has the most leavers?",
     "SELECT tenure_band FROM kpi_by_tenure_band ORDER BY leavers DESC LIMIT 1"),
    ("What is the attrition rate for employees under 30?",
     "SELECT attrition_rate FROM kpi_by_age_band WHERE age_band = '<30'"),
    ("What is the median monthly income of employees who left?",
     "SELECT median_income_leavers FROM kpi_overall"),
    ("How many departments are there?", "SELECT count(*) FROM kpi_by_department"),
    ("How many people left from the Research & Development department?",
     "SELECT leavers FROM kpi_by_department WHERE department = 'Research & Development'"),
    ("Which job roles have an attrition rate above 20%?",
     "SELECT job_role FROM kpi_by_job_role WHERE attrition_rate > 0.2"),
    ("How many employees have more than 10 years at the company?",
     "SELECT count(*) FROM features WHERE years_at_company > 10"),  # strictly more than 10; the '10+' band is >= 10 (366)
]


def _norm(rows):
    # order and column names ignored; floats rounded so 0.1612 == 0.16122
    return sorted(tuple(round(v, 3) if isinstance(v, float) else v for v in r) for r in rows)


def answer_matches(got, gold):
    """Lenient check: same number of rows, and some ordered choice of result columns equals the gold columns.
    Extra columns are allowed; a wrong value, a missing row or an extra row still fails."""
    if len(got) != len(gold):
        return False
    if not gold:
        return True
    k, n = len(gold[0]), len(got[0])
    return any(_norm([tuple(r[i] for i in cols) for r in got]) == _norm(gold) for cols in permutations(range(n), k))


def run_eval(con=None, generate=None):
    con = con or connect()
    kw = {"generate": generate} if generate else {}
    results = []
    for q, gold_sql in EVAL_SET:
        gold = _norm(con.execute(gold_sql).fetchall())
        r = answer(q, con, **kw)
        r["gold"], r["correct"] = gold, r["error"] is None and _norm(r["rows"]) == gold  # strict
        r["answer_correct"] = r["error"] is None and answer_matches(r["rows"], gold)  # extra columns allowed
        results.append(r)
    return results


if __name__ == "__main__":
    results = run_eval()
    for i, r in enumerate(results, 1):
        print(f"{i:2}. strict={'OK  ' if r['correct'] else 'FAIL'} answer={'OK  ' if r['answer_correct'] else 'FAIL'} {r['question']}")
        if not r["answer_correct"]:
            print(f"      gold={r['gold']}\n      sql={r['sql']}\n      got={r['rows']} err={r['error']}")
    print(f"\nStrict (exact columns): {sum(r['correct'] for r in results)}/{len(results)}")
    print(f"Answer correct (extra columns allowed): {sum(r['answer_correct'] for r in results)}/{len(results)}")
