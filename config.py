from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
TRAIN_FILE = DATA / "train-test.csv"
VALIDATION_FILE = DATA / "validation.csv"
TEMPLATE_FILE = DATA / "validation-predictions-template.csv"
CHART_INPUT_FILE = DATA / "december-chart-inputs.csv"
TARGET = "posted_rate"
ID_COLS = ["load_id"]
DATE_COLS = ["date"]
TIME_COL = "date_t"
PRED_COL = "predicted_rate"
SEED = 42
HOLDOUT_FRAC = 0.20
