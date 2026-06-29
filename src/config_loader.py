
import json
import os

import yaml

from src.config import DATASETS_DIR


def load_test_suite(filepath: str) -> list:
    
    if not os.path.isabs(filepath):
        filepath = os.path.join(DATASETS_DIR, filepath)

    with open(filepath, "r", encoding="utf-8") as f:
        if filepath.endswith((".yaml", ".yml")):
            data = yaml.safe_load(f)
        else:
            data = json.load(f)

    # Accept either a list of cases or a dict with a "test_cases" key
    if isinstance(data, dict):
        data = data.get("test_cases", [data])

    # Validate required fields
    # "model_output" is required for standard evaluation;
    # adversarial suites use "short_correct" / "long_incorrect" instead.
    for i, case in enumerate(data):
        # At minimum, input and expected_output must always be present
        if "input" not in case:
            raise ValueError(f"Test case {i} is missing required field: input")
        if "expected_output" not in case:
            raise ValueError(f"Test case {i} is missing required field: expected_output")
        # If model_output is missing and no adversarial fields, set default
        if "model_output" not in case and "short_correct" not in case:
            case["model_output"] = ""
        # Default criteria if not provided
        case.setdefault("criteria", "Evaluate correctness, faithfulness, completeness, and instruction following.")

    return data
