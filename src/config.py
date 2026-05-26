from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"

HORIZONS = {
    "1year": RAW_DATA_DIR / "1year.arff",
    "2year": RAW_DATA_DIR / "2year.arff",
    "3year": RAW_DATA_DIR / "3year.arff",
    "4year": RAW_DATA_DIR / "4year.arff",
    "5year": RAW_DATA_DIR / "5year.arff",
}

RANDOM_STATE = 42
TEST_SIZE = 0.20
FEATURE_SELECTION_TOP_N = 20
TOP_FEATURES_DISPLAY = 5

RISK_THRESHOLDS = {
    "low": 0.20,
    "medium": 0.50,
}

MODEL_SELECTION_METRIC = "f1_bankrupt"
POSITIVE_CLASS = 1

for directory in [PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
