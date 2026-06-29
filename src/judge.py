
import json
import time
import logging

from openai import OpenAI

from src.config import JUDGE_MODEL, JUDGE_API_KEY, JUDGE_BASE_URL, LOGS_DIR

logger = logging.getLogger(__name__)

# ── Prompt templates 

POINTWISE_PROMPT = """\
You are an expert evaluator. Score the following model answer on four dimensions
using a scale from 0.0 to 1.0.

**Question / Input:**
{input}

**Model Answer:**
{model_output}

**Expected Answer (reference):**
{expected_output}

**Evaluation Criteria:**
{criteria}

Return ONLY a valid JSON object with these keys:
{{
  "correctness": <float 0.0-1.0>,
  "faithfulness": <float 0.0-1.0>,
  "completeness": <float 0.0-1.0>,
  "instruction_following": <float 0.0-1.0>,
  "overall": <float 0.0-1.0>,
  "explanation": "<short explanation>"
}}
"""

COMPARISON_PROMPT = """\
You are an expert evaluator. Compare Answer A and Answer B for the question below.

**Question / Input:**
{input}

**Answer A:**
{answer_a}

**Answer B:**
{answer_b}

**Expected Answer (reference):**
{expected_output}

**Evaluation Criteria:**
{criteria}

Return ONLY a valid JSON object with these keys:
{{
  "answer_a_score": <float 0.0-1.0>,
  "answer_b_score": <float 0.0-1.0>,
  "winner": "A" or "B" or "tie",
  "explanation": "<short explanation>"
}}
"""

def _call_llm(prompt: str) -> dict:
    """
    Call the judge LLM with the given prompt and return:
      {response_text, prompt_tokens, completion_tokens, timestamp}
    """
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    client = OpenAI(api_key=JUDGE_API_KEY, base_url=JUDGE_BASE_URL)

    try:
        response = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        text = response.choices[0].message.content.strip()
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
    except Exception as e:
        logger.error("LLM call failed: %s", e)
        text = ""
        prompt_tokens = 0
        completion_tokens = 0

    result = {
        "response_text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "timestamp": timestamp,
    }

    # Audit log
    _audit_log(prompt, result)

    return result


def _audit_log(prompt: str, result: dict) -> None:
    """Append judge prompt, response, token usage, and timestamp to the log file."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, "audit.log")
    entry = {
        "timestamp": result["timestamp"],
        "prompt": prompt,
        "response": result["response_text"],
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ── Response parsing with safe fallback 

_DEFAULT_VERDICT = {
    "correctness": 0.0,
    "faithfulness": 0.0,
    "completeness": 0.0,
    "instruction_following": 0.0,
    "overall": 0.0,
    "explanation": "Failed to parse judge response.",
}


def _parse_pointwise(response_text: str) -> dict:
    """
    Parse the LLM response into a pointwise verdict dict.
    Handles malformed / invalid responses by returning default zero scores.
    """
    # Try to extract JSON from the response (may be wrapped in markdown)
    text = response_text.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (code fences)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Attempt to find a JSON object substring
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start:end])
            except json.JSONDecodeError:
                logger.warning("Could not parse judge response as JSON.")
                return dict(_DEFAULT_VERDICT)
        else:
            logger.warning("No JSON object found in judge response.")
            return dict(_DEFAULT_VERDICT)

    # Validate and normalise fields
    verdict = {}
    for key in ["correctness", "faithfulness", "completeness", "instruction_following", "overall"]:
        val = parsed.get(key, 0.0)
        try:
            val = float(val)
        except (TypeError, ValueError):
            val = 0.0
        verdict[key] = max(0.0, min(1.0, val))

    verdict["explanation"] = str(parsed.get("explanation", _DEFAULT_VERDICT["explanation"]))
    return verdict


def _parse_comparison(response_text: str) -> dict:
    """Parse the LLM comparison response. Returns default on failure."""
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    default = {
        "answer_a_score": 0.0,
        "answer_b_score": 0.0,
        "winner": "tie",
        "explanation": "Failed to parse judge response.",
    }

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start:end])
            except json.JSONDecodeError:
                return default
        else:
            return default

    result = {}
    for key in ["answer_a_score", "answer_b_score"]:
        val = parsed.get(key, 0.0)
        try:
            val = float(val)
        except (TypeError, ValueError):
            val = 0.0
        result[key] = max(0.0, min(1.0, val))

    winner = str(parsed.get("winner", "tie")).lower()
    result["winner"] = winner if winner in ("a", "b", "tie") else "tie"
    result["explanation"] = str(parsed.get("explanation", default["explanation"]))
    return result


# ── Public API 

import os  # noqa: E402 (needed for makedirs in _audit_log)


def judge_pointwise(test_case: dict) -> dict:
    """
    Evaluate a single test case using pointwise scoring.
    Returns a verdict dict with correctness, faithfulness, completeness,
    instruction_following, overall, and explanation.
    """
    prompt = POINTWISE_PROMPT.format(
        input=test_case["input"],
        model_output=test_case["model_output"],
        expected_output=test_case["expected_output"],
        criteria=test_case.get("criteria", "Evaluate on all dimensions."),
    )
    result = _call_llm(prompt)
    verdict = _parse_pointwise(result["response_text"])
    verdict["token_usage"] = {
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
    }
    verdict["timestamp"] = result["timestamp"]
    return verdict


def judge_comparison(test_case: dict, answer_a: str, answer_b: str) -> dict:
    """
    Compare two answers (A vs B) for the same question.
    Returns a dict with answer_a_score, answer_b_score, winner, and explanation.
    """
    prompt = COMPARISON_PROMPT.format(
        input=test_case["input"],
        answer_a=answer_a,
        answer_b=answer_b,
        expected_output=test_case["expected_output"],
        criteria=test_case.get("criteria", "Evaluate on all dimensions."),
    )
    result = _call_llm(prompt)
    comparison = _parse_comparison(result["response_text"])
    comparison["token_usage"] = {
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
    }
    comparison["timestamp"] = result["timestamp"]
    return comparison
