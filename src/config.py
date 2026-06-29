
import os

# ── Judge Model Settings ─────────────────────────────────────────────────────
JUDGE_API_KEY = os.environ.get("JUDGE_API_KEY", os.environ.get("GROQ_API_KEY", ""))
JUDGE_BASE_URL = os.environ.get(
    "JUDGE_BASE_URL",
    "https://api.groq.com/openai/v1",
)
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "llama-3.3-70b-versatile")

# ── Generator Model Settings 
# Different model from judge to avoid self-enhancement bias
GENERATOR_API_KEY = os.environ.get("GENERATOR_API_KEY", os.environ.get("GROQ_API_KEY", ""))
GENERATOR_BASE_URL = os.environ.get(
    "GENERATOR_BASE_URL",
    "https://api.groq.com/openai/v1",
)
GENERATOR_MODEL = os.environ.get("GENERATOR_MODEL", "llama-3.1-8b-instant")

# ── Scoring 
PASS_THRESHOLD = float(os.environ.get("PASS_THRESHOLD", "0.7"))

# ── Paths 
DATASETS_DIR = os.environ.get("DATASETS_DIR", "datasets")
REPORTS_DIR = os.environ.get("REPORTS_DIR", "reports")
LOGS_DIR = os.environ.get("LOGS_DIR", "logs")

# ── Test-retest 
RETEST_COUNT = int(os.environ.get("RETEST_COUNT", "3"))
