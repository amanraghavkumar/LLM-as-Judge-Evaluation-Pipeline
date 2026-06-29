
from src.judge import judge_pointwise
from src.config import PASS_THRESHOLD


def evaluate_single(test_case: dict) -> dict:
    """
    Evaluate one test case. Returns the test case augmented with the verdict.
    """
    verdict = judge_pointwise(test_case)
    result = dict(test_case)
    result["verdict"] = verdict
    result["passed"] = verdict["overall"] >= PASS_THRESHOLD
    return result


def evaluate_suite(test_cases: list) -> list:
    """
    Evaluate all test cases and return a list of result dicts.
    """
    results = []
    for case in test_cases:
        evaluated = evaluate_single(case)
        results.append(evaluated)
    return results


def compute_aggregates(results: list) -> dict:
    """
    Compute average scores, pass rate, and overall performance.
    """
    if not results:
        return {
            "avg_correctness": 0.0,
            "avg_faithfulness": 0.0,
            "avg_completeness": 0.0,
            "avg_instruction_following": 0.0,
            "avg_overall": 0.0,
            "pass_rate": 0.0,
            "total_cases": 0,
            "passed_cases": 0,
        }

    n = len(results)
    dims = ["correctness", "faithfulness", "completeness", "instruction_following", "overall"]
    sums = {d: 0.0 for d in dims}
    passed = 0

    for r in results:
        v = r["verdict"]
        for d in dims:
            sums[d] += v[d]
        if r["passed"]:
            passed += 1

    aggregates = {}
    for d in dims:
        aggregates[f"avg_{d}"] = round(sums[d] / n, 4)
    aggregates["pass_rate"] = round(passed / n, 4)
    aggregates["total_cases"] = n
    aggregates["passed_cases"] = passed
    return aggregates
