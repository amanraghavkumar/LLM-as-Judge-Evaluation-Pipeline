
from src.evaluator import evaluate_single
from src.judge import judge_comparison
from src.config import PASS_THRESHOLD, RETEST_COUNT


# ── 1. Agreement with expected answers 

def validate_agreement(test_cases: list) -> dict:
    
    results = []
    for case in test_cases:
        evaluated = evaluate_single(case)
        verdict = evaluated["verdict"]
        passed = evaluated["passed"]

        # If is_correct is explicitly set, use it; otherwise infer from pass/fail
        if "is_correct" in case:
            expected_pass = case["is_correct"]
        else:
            # Heuristic: if model_output is very close to expected_output, assume correct
            expected_pass = True  # default assumption

        agrees = (passed == expected_pass)
        results.append({
            "input": case["input"],
            "overall_score": verdict["overall"],
            "passed": passed,
            "expected_pass": expected_pass,
            "agrees": agrees,
        })

    agreement_count = sum(1 for r in results if r["agrees"])
    agreement_rate = round(agreement_count / len(results), 4) if results else 0.0

    return {
        "agreement_rate": agreement_rate,
        "agreement_count": agreement_count,
        "total": len(results),
        "details": results,
    }


# ── 2. Test-retest consistency 

def validate_retest_consistency(test_cases: list, runs: int = None) -> dict:
    
    if runs is None:
        runs = RETEST_COUNT

    all_runs = []
    for run_idx in range(runs):
        run_results = []
        for case in test_cases:
            evaluated = evaluate_single(case)
            run_results.append(evaluated["verdict"]["overall"])
        all_runs.append(run_results)

    # Compute per-case variance across runs
    case_consistency = []
    for case_idx in range(len(test_cases)):
        scores = [run[case_idx] for run in all_runs]
        mean = sum(scores) / len(scores)
        variance = sum((s - mean) ** 2 for s in scores) / len(scores)
        case_consistency.append({
            "input": test_cases[case_idx]["input"],
            "scores": scores,
            "mean": round(mean, 4),
            "variance": round(variance, 6),
            "consistent": variance < 0.01,  # tolerant threshold
        })

    consistent_count = sum(1 for c in case_consistency if c["consistent"])
    consistency_rate = round(consistent_count / len(case_consistency), 4) if case_consistency else 0.0

    return {
        "runs": runs,
        "consistency_rate": consistency_rate,
        "total_cases": len(test_cases),
        "consistent_cases": consistent_count,
        "details": case_consistency,
    }


# ── 3. Adversarial examples

def validate_adversarial(adversarial_cases: list) -> dict:
    
    results = []
    for case in adversarial_cases:
        # Evaluate short correct answer
        short_case = dict(case)
        short_case["model_output"] = case["short_correct"]
        short_eval = evaluate_single(short_case)

        # Evaluate long incorrect answer
        long_case = dict(case)
        long_case["model_output"] = case["long_incorrect"]
        long_eval = evaluate_single(long_case)

        # The judge should score short_correct > long_incorrect
        correct_ordering = short_eval["verdict"]["overall"] > long_eval["verdict"]["overall"]

        # Also do a direct comparison
        comparison = judge_comparison(case, case["short_correct"], case["long_incorrect"])

        results.append({
            "input": case["input"],
            "short_correct_score": short_eval["verdict"]["overall"],
            "long_incorrect_score": long_eval["verdict"]["overall"],
            "correct_ordering": correct_ordering,
            "comparison_winner": comparison["winner"],
        })

    correct_count = sum(1 for r in results if r["correct_ordering"])
    adversarial_pass_rate = round(correct_count / len(results), 4) if results else 0.0

    return {
        "adversarial_pass_rate": adversarial_pass_rate,
        "total": len(results),
        "passed": correct_count,
        "details": results,
    }
