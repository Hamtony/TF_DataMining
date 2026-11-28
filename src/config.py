"""ConfiguraciÃ³n central del proyecto (TF1)."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("DATA_PATH", ROOT / "data" / "raw" / "data.csv"))
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EXPERIMENTS_FILE = REPORTS_DIR / "experiments" / "runs.jsonl"

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "Target"
POSITIVE = "Dropout"

# Costo relativo asumido (SUPUESTO a validar con el Ã¡rea de tutorÃ­a):
# no detectar un desertor (FN) cuesta COST_FN veces mÃ¡s que una falsa alerta (FP).
COST_FN = 3.0
COST_FP = 1.0

NOMINAL = [
    "Marital Status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
BINARY = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder", "International",
]
ORDINAL = ["Application order"]
NUMERIC = [
    "Previous qualification (grade)", "Admission grade", "Age at enrollment",
    "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
    "Unemployment rate", "Inflation rate", "GDP",
]
# Variables derivadas (TF1): tasas del 1.er semestre, calculadas fila a fila (sin fuga).
ENGINEERED = ["approval_rate_1st", "evaluation_rate_1st", "no_eval_rate_1st"]
BASE_FEATURES = NOMINAL + BINARY + ORDINAL + NUMERIC  # 30 predictores del TP1

