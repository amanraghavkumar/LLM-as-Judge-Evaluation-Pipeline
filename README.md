# LLM-as-Judge Evaluation Pipeline

A simple Python-based LLM-as-Judge pipeline that evaluates model-generated answers using another LLM. The project performs pointwise evaluation and generates structured reports.

## Features

* Pointwise answer evaluation
* JSON and YAML test suite support
* Correctness, faithfulness, completeness, and instruction-following scores
* A/B comparison of two outputs
* Bias analysis and validation tests
* JSON and CSV report generation
* Logging of judge responses and token usage
## System Architecture

![System Architecture](ss/llm_as_judge_architecture.png)


`
## Installation

```bash
uv pip install -r requirements.txt
```

## Run Evaluation

```bash
python main.py --suite datasets/sample_test_suite.json
```

## Generated Reports

* evaluation_report.json
* ab_comparison_report.json
* bias_report.json
* validation_report.json

## Technologies Used

* Python
* Google Gemini API
* JSON / YAML
* Pandas
* Logging

## Notes

* Uses pointwise scoring.
* Separate judge and generator models help reduce bias.
* Invalid responses are handled safely to avoid crashes.
* Designed to be simple, modular, and easy to understand.
