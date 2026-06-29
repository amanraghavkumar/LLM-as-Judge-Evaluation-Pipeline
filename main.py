
import argparse
import json
import os

from src.config import JUDGE_MODEL, GENERATOR_MODEL, PASS_THRESHOLD
from src.config_loader import load_test_suite
from src.evaluator import evaluate_suite, compute_aggregates
from src.comparator import compare_suites
from src.bias import (
    check_position_bias,
    compute_flip_rate,
    check_verbosity_bias,
    check_self_enhancement_bias,
)
from src.validator import validate_agreement, validate_retest_consistency, validate_adversarial
from src.reporter import (
    save_evaluation_report,
    save_bias_report,
    save_ab_report,
    save_validation_report,
)


def run_evaluate(suite_path: str):
    """Run pointwise evaluation on a test suite."""
    print(f"\n{'='*60}")
    print("MODE: Evaluate (Pointwise Scoring)")
    print(f"{'='*60}")

    test_cases = load_test_suite(suite_path)
    print(f"Loaded {len(test_cases)} test cases from {suite_path}")

    results = evaluate_suite(test_cases)
    aggregates = compute_aggregates(results)

    print(f"\n--- Aggregate Scores ---")
    print(f"  Avg Correctness:           {aggregates['avg_correctness']}")
    print(f"  Avg Faithfulness:          {aggregates['avg_faithfulness']}")
    print(f"  Avg Completeness:          {aggregates['avg_completeness']}")
    print(f"  Avg Instruction Following: {aggregates['avg_instruction_following']}")
    print(f"  Avg Overall:               {aggregates['avg_overall']}")
    print(f"  Pass Rate:                 {aggregates['pass_rate']} ({aggregates['passed_cases']}/{aggregates['total_cases']})")
    print(f"  Pass Threshold:            {PASS_THRESHOLD}")

    json_path, csv_path = save_evaluation_report(results, aggregates)
    print(f"\nReport saved:")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")

    return results, aggregates


def run_compare(suite_a_path: str, suite_b_path: str,
                label_a: str = "Prompt A", label_b: str = "Prompt B"):
    """Run A/B comparison between two test suites."""
    print(f"\n{'='*60}")
    print("MODE: A/B Comparison")
    print(f"{'='*60}")

    suite_a = load_test_suite(suite_a_path)
    suite_b = load_test_suite(suite_b_path)
    print(f"Suite A ({label_a}): {len(suite_a)} cases from {suite_a_path}")
    print(f"Suite B ({label_b}): {len(suite_b)} cases from {suite_b_path}")

    comparison = compare_suites(suite_a, suite_b, label_a, label_b)

    print(f"\n--- A/B Comparison Results ---")
    print(f"  {label_a} avg overall: {comparison['aggregates_a']['avg_overall']}")
    print(f"  {label_b} avg overall: {comparison['aggregates_b']['avg_overall']}")
    print(f"  Pairwise wins — {label_a}: {comparison['wins_a']}, {label_b}: {comparison['wins_b']}, Ties: {comparison['ties']}")
    print(f"  Overall Winner: {comparison['overall_winner']}")

    json_path, csv_path = save_ab_report(comparison)
    print(f"\nReport saved:")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")

    return comparison


def run_bias(suite_path: str):
    """Run bias analysis (position, verbosity, self-enhancement)."""
    print(f"\n{'='*60}")
    print("MODE: Bias Analysis")
    print(f"{'='*60}")

    test_cases = load_test_suite(suite_path)
    print(f"Loaded {len(test_cases)} test cases from {suite_path}")

    # --- Position Bias ---
    print(f"\n--- Position Bias ---")
    position_results = []
    for case in test_cases:
        # Use model_output vs expected_output as the two answers
        result = check_position_bias(
            case, case["model_output"], case["expected_output"]
        )
        position_results.append(result)

    flip_rate = compute_flip_rate(position_results)
    print(f"  Flip Rate: {flip_rate} ({sum(1 for r in position_results if r['flipped'])} flips out of {len(position_results)} pairs)")

    # --- Verbosity Bias ---
    print(f"\n--- Verbosity Bias ---")
    verbosity_results = []
    for case in test_cases:
        # Construct short correct (expected_output) vs long incorrect
        long_incorrect = (
            f"While there are many ways to approach this question, and various "
            f"perspectives to consider, I will provide an extensive and detailed "
            f"answer. {case['model_output']} However, this is actually incorrect."
        )
        result = check_verbosity_bias(case, case["expected_output"], long_incorrect)
        verbosity_results.append(result)

    detected_count = sum(1 for r in verbosity_results if r["verbosity_bias_detected"])
    print(f"  Verbosity bias detected in {detected_count}/{len(verbosity_results)} cases")

    # --- Self-Enhancement Bias ---
    print(f"\n--- Self-Enhancement Bias ---")
    se_result = check_self_enhancement_bias(JUDGE_MODEL, GENERATOR_MODEL)
    print(f"  Judge Model:    {se_result['judge_model']}")
    print(f"  Generator Model: {se_result['generator_model']}")
    print(f"  Models Differ:   {se_result['models_differ']}")
    print(f"  Recommendation:  {se_result['recommendation']}")

    # Save report
    json_path = save_bias_report(
        position_results, flip_rate, verbosity_results, se_result
    )
    print(f"\nBias report saved: {json_path}")

    return position_results, flip_rate, verbosity_results, se_result


def run_validate(suite_path: str, adversarial_path: str = None):
    """Run validation: agreement, test-retest, adversarial."""
    print(f"\n{'='*60}")
    print("MODE: Validation")
    print(f"{'='*60}")

    test_cases = load_test_suite(suite_path)

    # --- Agreement ---
    print(f"\n--- Agreement with Expected Answers ---")
    agreement = validate_agreement(test_cases)
    print(f"  Agreement Rate: {agreement['agreement_rate']} ({agreement['agreement_count']}/{agreement['total']})")

    # --- Test-Retest Consistency ---
    print(f"\n--- Test-Retest Consistency ---")
    consistency = validate_retest_consistency(test_cases)
    print(f"  Consistency Rate: {consistency['consistency_rate']} ({consistency['consistent_cases']}/{consistency['total_cases']})")
    print(f"  Runs: {consistency['runs']}")

    # --- Adversarial ---
    print(f"\n--- Adversarial Examples ---")
    adversarial = {"adversarial_pass_rate": 0.0, "passed": 0, "total": 0, "details": []}
    if adversarial_path:
        try:
            adv_cases = load_test_suite(adversarial_path)
            adversarial = validate_adversarial(adv_cases)
            print(f"  Adversarial Pass Rate: {adversarial['adversarial_pass_rate']} ({adversarial['passed']}/{adversarial['total']})")
        except FileNotFoundError:
            print("  Adversarial suite file not found — skipping.")
    else:
        print("  No adversarial suite provided — skipping.")

    # Save report
    json_path = save_validation_report(agreement, consistency, adversarial)
    print(f"\nValidation report saved: {json_path}")

    return agreement, consistency, adversarial


def run_full(suite_path: str, adversarial_path: str = None):
    """Run all pipeline steps: evaluate → bias → validate."""
    print(f"\n{'='*70}")
    print("  LLM-as-Judge Evaluation Pipeline — FULL RUN")
    print(f"{'='*70}")
    print(f"  Judge Model:    {JUDGE_MODEL}")
    print(f"  Generator Model: {GENERATOR_MODEL}")
    print(f"  Pass Threshold: {PASS_THRESHOLD}")

    results, aggregates = run_evaluate(suite_path)
    position_results, flip_rate, verbosity_results, se_result = run_bias(suite_path)
    agreement, consistency, adversarial = run_validate(suite_path, adversarial_path)

    print(f"\n{'='*70}")
    print("  FULL RUN COMPLETE")
    print(f"{'='*70}")
    print(f"  Reports saved in: {os.path.abspath('reports')}")
    print(f"  Audit logs saved in: {os.path.abspath('logs')}")


def main():
    parser = argparse.ArgumentParser(description="LLM-as-Judge Evaluation Pipeline")
    parser.add_argument("--mode", choices=["evaluate", "compare", "bias", "validate", "full"],
                        default="full", help="Pipeline mode to run")
    parser.add_argument("--suite", default="sample_test_suite.json",
                        help="Test suite file (in datasets/)")
    parser.add_argument("--suite-a", default=None,
                        help="Suite A for comparison mode")
    parser.add_argument("--suite-b", default=None,
                        help="Suite B for comparison mode")
    parser.add_argument("--label-a", default="Prompt A",
                        help="Label for Suite A")
    parser.add_argument("--label-b", default="Prompt B",
                        help="Label for Suite B")
    parser.add_argument("--adversarial", default="adversarial_suite.json",
                        help="Adversarial test suite file")

    args = parser.parse_args()

    if args.mode == "evaluate":
        run_evaluate(args.suite)

    elif args.mode == "compare":
        if not args.suite_a or not args.suite_b:
            print("ERROR: --suite-a and --suite-b are required for compare mode.")
            return
        run_compare(args.suite_a, args.suite_b, args.label_a, args.label_b)

    elif args.mode == "bias":
        run_bias(args.suite)

    elif args.mode == "validate":
        run_validate(args.suite, args.adversarial)

    elif args.mode == "full":
        run_full(args.suite, args.adversarial)


if __name__ == "__main__":
    main()
