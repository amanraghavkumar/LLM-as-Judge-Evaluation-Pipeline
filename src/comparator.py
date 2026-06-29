
from src.judge import judge_comparison
from src.evaluator import evaluate_single, compute_aggregates


def compare_outputs(test_case: dict, output_a: str, output_b: str,
                    label_a: str = "A", label_b: str = "B") -> dict:
    """
    Compare two outputs for the same test case.
    Returns the comparison result from the judge.
    """
    comparison = judge_comparison(test_case, output_a, output_b)
    comparison["label_a"] = label_a
    comparison["label_b"] = label_b
    return comparison


def compare_suites(suite_a: list, suite_b: list,
                   label_a: str = "Prompt A", label_b: str = "Prompt B") -> dict:
    
    if len(suite_a) != len(suite_b):
        raise ValueError("Suites must have the same number of test cases.")

    # Run pointwise evaluation on both suites independently
    results_a = [evaluate_single(c) for c in suite_a]
    results_b = [evaluate_single(c) for c in suite_b]

    aggregates_a = compute_aggregates(results_a)
    aggregates_b = compute_aggregates(results_b)

    # Pairwise comparisons
    comparisons = []
    for ca, cb in zip(suite_a, suite_b):
        comp = compare_outputs(ca, ca["model_output"], cb["model_output"],
                               label_a, label_b)
        comparisons.append(comp)

    # Determine overall winner
    avg_a = aggregates_a["avg_overall"]
    avg_b = aggregates_b["avg_overall"]

    if avg_a > avg_b:
        winner = label_a
    elif avg_b > avg_a:
        winner = label_b
    else:
        winner = "tie"

    # Count pairwise wins
    wins_a = sum(1 for c in comparisons if c["winner"] == "A")
    wins_b = sum(1 for c in comparisons if c["winner"] == "B")
    ties = len(comparisons) - wins_a - wins_b

    return {
        "label_a": label_a,
        "label_b": label_b,
        "aggregates_a": aggregates_a,
        "aggregates_b": aggregates_b,
        "pairwise_comparisons": comparisons,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "overall_winner": winner,
    }
