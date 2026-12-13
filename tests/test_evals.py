"""The eval suite itself is under test: every case must pass."""

from agent.evals import CASES, run_evals


def test_eval_suite_has_15_to_20_cases():
    assert 15 <= len(CASES) <= 20


def test_all_eval_cases_pass():
    results = run_evals()
    failures = [r for r in results if not r["passed"]]
    assert not failures, f"Eval failures: {failures}"
