# Config for Proper Cross-Validation Experiment

from pathlib import Path

# --------------------
# CV Fold Paths
# --------------------

# Desktop path where CV folders live
DESKTOP = Path.home() / "Desktop"
BALANCED_DIR = DESKTOP / "balanced_datasets"


# CV folder paths for each balancing method
CV_FOLDERS = {
    "unbalanced": DESKTOP / "CV_UNBALANCED",
    "smote": DESKTOP / "CV_SMOTE",
    "adasyn": DESKTOP / "CV_ADASYN",
    "mwmote": DESKTOP / "CV_MWMOTE",
}

# Fold file naming pattern
FOLD_TEMPLATE = {
    "train": "train_fold{fold}_{method}.csv",  # e.g., train_fold1_SMOTECV.csv
    "val": "val_fold{fold}_unbalanced.csv",    # e.g., val_fold1_unbalanced.csv
}

# Map method names to file prefixes
METHOD_FILE_PREFIX = {
    "unbalanced": "UNBALANCED",
    "smote": "SMOTE",
    "adasyn": "ADASYN",
    "mwmote": "MWMOTE",
}

FINAL_TRAIN_FILES = {
    "unbalanced": DESKTOP / "train_imputed_missForest.csv",
    "smote":  BALANCED_DIR / "smote_nc.csv",
    "adasyn": BALANCED_DIR / "adasyn_nc.csv",
    "mwmote": BALANCED_DIR / "mwmote_nc.csv",
}

# Merged validation + test into one final test set
FINAL_TEST_FILE = DESKTOP / "final_test_imputed_missForest.csv"

# --------------------
# Data settings
# --------------------
# Numeric and Categorical Columns
NUM_COLS = ["index_age", "time_dx_to_tx", "pathsize", "er_pct", "pr_pct"]
CAT_COLS = [
    "lat", "topo", "m_detec", "cm", "y_ptnm", "pt", "pn", "grd", "sfu",
    "her2rec", "lymph", "ven", "stg_filled", "tt1", "tt2", "mph"
]

# Name of the target
TARGET_COL = "outcome5"

# Columns to drop from the dataset
DROP_COLS = ["patid", "tumid", "birth_year", "cant", "civ"] 

# Number of folds
N_FOLDS = 5

# Names of Balancing Methods + Models
BALANCING_METHODS = ["unbalanced", "smote", "adasyn", "mwmote"]
MODEL_NAMES = ["logistic", "xgboost", "catboost", "mlp", "tabpfn"]

