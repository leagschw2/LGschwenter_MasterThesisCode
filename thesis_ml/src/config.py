# Config
# This file contains configuration settings (eg. random seed, number of CV folds, target column name, etc.)

from pathlib import Path

# --------------------
# Paths
# --------------------

# Path of the Project Root, which is /Users/lea/Desktop/thesis_ml
PROJECT_ROOT = Path(__file__).resolve().parents[1] # 

# Folder with CSV files
# Path.home() is /Users/lea
DATA_DIR = Path.home() / "Desktop" / "balanced_datasets"

# Safety Check if DATA_DIR exists
if not DATA_DIR.exists():
    raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

# --------------------
# Data settings
# --------------------

# Name of the target
TARGET_COL = "outcome5"

# Columns to drop from the dataset
DROP_COLS = ["patid", "tumid", "birth_year", "cant", "civ"] 

# --------------------
# Experiment settings
# --------------------

CV_FOLDS = 5
RANDOM_STATE = 42

BALANCING_METHODS = ["original", "smote", "adasyn", "mwmote"]
MODEL_NAMES = ["logistic", "xgboost", "catboost", "mlp", "tabpfn"]


# --------------------
# File names
# --------------------

TRAIN_FILES = {
    "original": "original.csv", # name: filename
    "smote": "smote_nc.csv",
    "adasyn": "adasyn_nc.csv",
    "mwmote": "mwmote_nc.csv",
}