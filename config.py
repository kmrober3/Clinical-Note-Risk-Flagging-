"""Configuration for Clinical Note Risk Flagging pipeline."""

from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "mimic"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"

# Create dirs when used
for d in (DATA_DIR, OUTPUT_DIR, MODELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Prediction task: "readmission_30d" | "mortality" | "icu_transfer" ---
TASK = "readmission_30d"

# --- MIMIC table names (III or IV) ---
NOTEEVENTS_TABLE = "noteevents"
ADMISSIONS_TABLE = "admissions"
ICUSTAYS_TABLE = "icustays"

# --- Text ---
MAX_NOTE_LENGTH = 512  # BERT subword tokens (truncate/pad)
MAX_NOTE_CHARS = 8000  # Approx chars before truncation for baseline
NOTE_CATEGORIES = ["Discharge summary", "Nursing", "Radiology", "ECG"]  # subset to reduce noise

# --- Train / eval ---
RANDOM_SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
WARMUP_RATIO = 0.1

# --- Model ---
BERT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"  # ClinicalBERT variant
FREEZE_BERT_LAYERS = 0  # 0 = fine-tune all; set >0 to freeze bottom layers

# --- Baseline ---
BASELINE_MAX_FEATURES = 10000
BASELINE_MIN_DF = 2

# --- LLM interpretability (optional) ---
LLM_PROVIDER = "openai"  # "openai" | "anthropic" | "local"
OPENAI_MODEL = "gpt-4o-mini"
EXPLAIN_TOP_K = 5  # Number of high-risk patients to explain per run
