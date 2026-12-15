"""
Konfigurasi terpusat untuk proyek Process Mining (BPI 2020 - Domestic Declarations).
Menyimpan path direktori, konstanta nama kolom XES, definisi SOP Ideal,
serta hyperparameter untuk eksperimen Process Discovery, Bottleneck Analysis, dan XGBoost.
"""

from pathlib import Path

# ==============================================================================
# 1. KONFIGURASI PATH & DIREKTORI
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CLEAN_CSV_PATH = DATA_DIR / "domestic_declarations_clean.csv"
RAW_XES_PATH = DATA_DIR / "DomesticDeclarations.xes"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Pastikan direktori output tersedia saat modul dijalankan
for directory in [DATA_DIR, OUTPUTS_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 2. KONSTANTA KOLOM EVENT LOG (BPI 2020 - domestic_declarations_clean.csv)
# ==============================================================================
CASE_ID_COL = "case:concept:name"
ACTIVITY_COL = "concept:name"
TIMESTAMP_COL = "time:timestamp"
ROLE_COL = "org:role"
RESOURCE_COL = "org:resource"
AMOUNT_COL = "(case)_Amount"
BUDGET_COL = "(case)_BudgetNumber"
DECLARATION_NUM_COL = "(case)_DeclarationNumber"

# ==============================================================================
# 3. DEFINISI SOP IDEAL (SESUAI FLOWCHART)
# ==============================================================================
# Urutan tahapan SOP Ideal:
# 1. Submission -> Declaration SUBMITTED by EMPLOYEE
# 2. Approval by Travel Administration -> Declaration APPROVED by ADMINISTRATION
# 3. Forward to Budget Owner -> Declaration APPROVED by BUDGET OWNER (Opsional jika Budget Owner == SPV)
# 4. Supervisor -> Declaration FINAL_APPROVED by SUPERVISOR
# 5. Director (In Some Case) -> Declaration APPROVED by PRE_APPROVER (Opsional)
# 6. Payment Requested and Made -> Request Payment -> Payment Handled

SOP_IDEAL_STEPS = [
    "Declaration SUBMITTED by EMPLOYEE",
    "Declaration APPROVED by ADMINISTRATION",
    "Declaration APPROVED by BUDGET OWNER",
    "Declaration FINAL_APPROVED by SUPERVISOR",
    "Declaration APPROVED by PRE_APPROVER",
    "Request Payment",
    "Payment Handled",
]

# Varian alur (trace) yang dinyatakan 100% patuh terhadap SOP Ideal
SOP_COMPLIANT_VARIANTS = [
    # Varian 1: Budget Owner & Supervisor adalah orang yang sama (1 langkah dilewati sesuai SOP)
    (
        "Declaration SUBMITTED by EMPLOYEE",
        "Declaration APPROVED by ADMINISTRATION",
        "Declaration FINAL_APPROVED by SUPERVISOR",
        "Request Payment",
        "Payment Handled",
    ),
    # Varian 2: Alur penuh (Travel Admin -> Budget Owner -> Supervisor -> Payment)
    (
        "Declaration SUBMITTED by EMPLOYEE",
        "Declaration APPROVED by ADMINISTRATION",
        "Declaration APPROVED by BUDGET OWNER",
        "Declaration FINAL_APPROVED by SUPERVISOR",
        "Request Payment",
        "Payment Handled",
    ),
    # Varian 3: Melibatkan Pre-Approver / Director (tanpa Budget Owner terpisah)
    (
        "Declaration SUBMITTED by EMPLOYEE",
        "Declaration APPROVED by ADMINISTRATION",
        "Declaration APPROVED by PRE_APPROVER",
        "Declaration FINAL_APPROVED by SUPERVISOR",
        "Request Payment",
        "Payment Handled",
    ),
    # Varian 4: Melibatkan Budget Owner dan Pre-Approver / Director
    (
        "Declaration SUBMITTED by EMPLOYEE",
        "Declaration APPROVED by ADMINISTRATION",
        "Declaration APPROVED by BUDGET OWNER",
        "Declaration APPROVED by PRE_APPROVER",
        "Declaration FINAL_APPROVED by SUPERVISOR",
        "Request Payment",
        "Payment Handled",
    ),
]

# Kata kunci untuk mendeteksi event penolakan (rejection)
REJECTION_KEYWORD = "REJECTED"

# ==============================================================================
# 4. KONFIGURASI PEMODELAN XGBOOST (TAHAP 3)
# ==============================================================================
RANDOM_STATE = 42

# Proporsi pembagian data sesuai flowchart: 70% Training, 20% Validation, 10% Testing
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

# Pendekatan Prefix: Prefix 1 (saat pengajuan awal untuk RPA Pre-Validation)
PREFIX_LENGTHS = [1]
DEFAULT_PREFIX_LENGTH = 1

# Fitur yang digunakan sesuai flowchart: Activity, Amount, Role, Resource
FEATURE_COLUMNS_BASE = [ACTIVITY_COL, ROLE_COL, RESOURCE_COL, AMOUNT_COL]

# Parameter default XGBoost Classifier
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
