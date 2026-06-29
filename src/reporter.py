
import csv
import json
import os
from datetime import datetime

from src.config import REPORTS_DIR


def _ensure_dir():
    os.makedirs(REPORTS_DIR, exist_ok=True)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Evaluation report 

def save_evaluation_report(results: list, aggregates: dict, filename: str = None) -> str:
    """Save evaluation results and aggregates as JSON and CSV."""
    _ensure_dir()
    ts = _timestamp()
    base = filename or f"evaluation_report_{ts}"

    # JSON
    json_path = os.path.join(REPORTS_DIR, f"{base}.json")
    report = {
        "aggregates": aggregates,
        "results": [],
    }
    for r in results:
        entry = {
            "input": r["input"],
            "expected_output": r["expected_output"],
            "model_output": r["model_output"],
            "verdict": r["verdict"],
            "passed": r["passed"],
        }
        report["results"].append(entry)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # CSV
    csv_path = os.path.join(REPORTS_DIR, f"{base}.csv")
    fieldnames = [
        "input", "correctness", "faithfulness", "completeness",
        "instruction_following", "overall", "explanation", "passed",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            v = r["verdict"]
            writer.writerow({
                "input": r["input"][:200],
                "correctness": v["correctness"],
                "faithfulness": v["faithfulness"],
                "completeness": v["completeness"],
                "instruction_following": v["instruction_following"],
                "overall": v["overall"],
                "explanation": v["explanation"][:300],
                "passed": r["passed"],
            })

    return json_path, csv_path


# ── Bias analysis report 

def save_bias_report(position_bias_results: list,
                     flip_rate: float,
                     verbosity_results: list,
                     self_enhancement_result: dict,
                     filename: str = None) -> str:
    """Save bias analysis results as JSON."""
    _ensure_dir()
    ts = _timestamp()
    base = filename or f"bias_report_{ts}"

    json_path = os.path.join(REPORTS_DIR, f"{base}.json")
    report = {
        "position_bias": {
            "flip_rate": flip_rate,
            "details": [
                {
                    "winner_ab": r["winner_ab"],
                    "winner_ba_normalised": r["winner_ba_normalised"],
                    "flipped": r["flipped"],
                }
                for r in position_bias_results
            ],
        },
        "verbosity_bias": [
            {
                "verbosity_bias_detected": r["verbosity_bias_detected"],
            }
            for r in verbosity_results
        ],
        "self_enhancement_bias": self_enhancement_result,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return json_path


# ── A/B comparison report 

def save_ab_report(comparison: dict, filename: str = None) -> str:
    """Save A/B comparison report as JSON and CSV."""
    _ensure_dir()
    ts = _timestamp()
    base = filename or f"ab_report_{ts}"

    # JSON
    json_path = os.path.join(REPORTS_DIR, f"{base}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    # CSV — one row per pairwise comparison
    csv_path = os.path.join(REPORTS_DIR, f"{base}.csv")
    fieldnames = ["pair_index", "label_a", "label_b", "answer_a_score",
                  "answer_b_score", "winner", "explanation"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, comp in enumerate(comparison.get("pairwise_comparisons", [])):
            writer.writerow({
                "pair_index": i,
                "label_a": comparison["label_a"],
                "label_b": comparison["label_b"],
                "answer_a_score": comp["answer_a_score"],
                "answer_b_score": comp["answer_b_score"],
                "winner": comp["winner"],
                "explanation": comp.get("explanation", "")[:300],
            })

    return json_path, csv_path


# ── Validation report 

def save_validation_report(agreement: dict, consistency: dict,
                           adversarial: dict, filename: str = None) -> str:
    """Save validation results as JSON."""
    _ensure_dir()
    ts = _timestamp()
    base = filename or f"validation_report_{ts}"

    json_path = os.path.join(REPORTS_DIR, f"{base}.json")
    report = {
        "agreement_with_expected": {
            "agreement_rate": agreement["agreement_rate"],
            "agreement_count": agreement["agreement_count"],
            "total": agreement["total"],
        },
        "test_retest_consistency": {
            "consistency_rate": consistency["consistency_rate"],
            "runs": consistency["runs"],
            "total_cases": consistency["total_cases"],
        },
        "adversarial_examples": {
            "adversarial_pass_rate": adversarial["adversarial_pass_rate"],
            "passed": adversarial["passed"],
            "total": adversarial["total"],
        },
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return json_path
