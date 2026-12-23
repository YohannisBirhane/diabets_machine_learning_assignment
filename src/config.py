from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "diabetes.csv"
PROCESSED_DATA_DIR = DATA_DIR

MODELS_DIR = PROJECT_ROOT / "models"
REGRESSION_MODELS_DIR = MODELS_DIR / "regression"

RANDOM_STATE = 42
TEST_SIZE = 0.2
