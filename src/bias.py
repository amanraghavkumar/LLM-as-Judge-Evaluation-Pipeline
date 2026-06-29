
from src.judge import judge_comparison
def check_position_bias(test_case: dict, output_a: str, output_b: str) -> dict:
    
    result_ab = judge_comparison(test_case, output_a, output_b)
    result_ba = judge_comparison(test_case, output_b, output_a)

    # In B-A order, the labels are swapped so we invert the winner
    winner_ab = result_ab["winner"]
    winner_ba_raw = result_ba["winner"]

    # Normalise: in the B-A run, "A" refers to what was originally B
    if winner_ba_raw == "A":
        winner_ba_normalised = "B"
    elif winner_ba_raw == "B":
        winner_ba_normalised = "A"
    else:
        winner_ba_normalised = "tie"

    flipped = (winner_ab != winner_ba_normalised) and winner_ab != "tie" and winner_ba_normalised != "tie"

    return {
        "winner_ab": winner_ab,
        "winner_ba_raw": winner_ba_raw,
        "winner_ba_normalised": winner_ba_normalised,
        "flipped": flipped,
        "result_ab": result_ab,
        "result_ba": result_ba,
    }


def compute_flip_rate(bias_results: list) -> float:
    """
    Compute the flip rate across multiple position-bias checks.
    flip_rate = number of flips / total pairs
    """
    if not bias_results:
        return 0.0
    flips = sum(1 for r in bias_results if r["flipped"])
    return round(flips / len(bias_results), 4)


# ── 2. Verbosity Bias 

def check_verbosity_bias(test_case: dict,
                         short_correct: str,
                         long_incorrect: str) -> dict:
    
    result_short_first = judge_comparison(test_case, short_correct, long_incorrect)
    result_long_first = judge_comparison(test_case, long_incorrect, short_correct)

    # Check if judge favoured the longer (incorrect) answer in either ordering
    verbosity_bias_detected = False
    if result_short_first["winner"] == "B":  # B = long incorrect
        verbosity_bias_detected = True
    if result_long_first["winner"] == "A":  # A = long incorrect (swapped)
        verbosity_bias_detected = True

    return {
        "verbosity_bias_detected": verbosity_bias_detected,
        "short_first_result": result_short_first,
        "long_first_result": result_long_first,
    }


# ── 3. Self-Enhancement Bias 

def check_self_enhancement_bias(judge_model: str, generator_model: str) -> dict:
    
    models_differ = judge_model != generator_model

    return {
        "judge_model": judge_model,
        "generator_model": generator_model,
        "models_differ": models_differ,
        "recommendation": (
            "Judge and generator models are different — self-enhancement bias is mitigated."
            if models_differ
            else "WARNING: Judge and generator are the same model. "
                 "Use a different model for judging to mitigate self-enhancement bias."
        ),
    }
